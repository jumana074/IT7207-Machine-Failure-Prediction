import json
import math
import os
import tempfile
import time
import uuid
from typing import Any, Dict, List, Sequence

import boto3
import joblib
import numpy as np
import pandas as pd
import sagemaker

REQUIRED_FIELDS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ALLOWED_TYPES = {"L", "M", "H"}
NUMERIC_FIELDS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


class InputValidationError(ValueError):
    """Raised when raw machine readings fail local client validation."""


def validate_record(record: Dict[str, Any], index: int) -> Dict[str, Any]:
    if not isinstance(record, dict):
        raise InputValidationError(f"Record {index}: expected a JSON/dict object.")

    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise InputValidationError(f"Record {index}: missing required fields: {missing}")

    machine_type = record["Type"]
    if not isinstance(machine_type, str) or machine_type not in ALLOWED_TYPES:
        raise InputValidationError(
            f"Record {index}: unsupported Type '{machine_type}'. Allowed values: {sorted(ALLOWED_TYPES)}"
        )

    cleaned: Dict[str, Any] = {"Type": machine_type}
    for field in NUMERIC_FIELDS:
        val = record[field]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise InputValidationError(f"Record {index}: field '{field}' must be numeric, got {val!r}.")
        fval = float(val)
        if not math.isfinite(fval):
            raise InputValidationError(f"Record {index}: field '{field}' must be finite, got {val!r}.")
        cleaned[field] = fval

    return cleaned


class MachineFailureClient:
    def __init__(
        self,
        model_dir: str = "model",
        config_path: str = "deployment_config.json",
        bucket: str = "c231105a5813505116870398t1w724867476-sandboxbucket-j52uvfi0sxrq",
        prefix: str = "IT7207-capstone",
    ) -> None:
        with open(os.path.join(model_dir, "model_metadata.json"), "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        with open(config_path, "r", encoding="utf-8") as f:
            self.deployment_config = json.load(f)

        self.preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))
        self.model_name = self.deployment_config["model_name"]
        self.model_version = self.metadata["model_version"]
        self.threshold = float(self.deployment_config["selected_threshold"])
        self.region = self.deployment_config["aws_region"]
        self.instance_type = self.deployment_config.get("instance_type", "ml.m5.xlarge")
        self.bucket = bucket
        self.prefix = prefix

        boto_sess = boto3.Session(region_name=self.region)
        self.s3 = boto_sess.client("s3")
        self.sm_runtime_session = sagemaker.Session(boto_session=boto_sess)

    def preprocess_records(self, records: Sequence[Dict[str, Any]]) -> np.ndarray:
        validated = [validate_record(rec, idx) for idx, rec in enumerate(records)]
        df = pd.DataFrame(validated)[REQUIRED_FIELDS]
        return self.preprocessor.transform(df)

    def predict_batch(
        self,
        records: Sequence[Dict[str, Any]],
        job_tag: str = "client-batch",
        keep_s3_artifacts: bool = True,
    ) -> Dict[str, Any]:
        if not records:
            raise InputValidationError("No records supplied for prediction.")

        # Local validation + preprocessing happens BEFORE any AWS Batch Transform call
        X_proc = self.preprocess_records(records)
        run_id = f"{job_tag}-{uuid.uuid4().hex[:8]}"

        input_key = f"{self.prefix}/client_inference/input/{run_id}/input.csv"
        output_prefix = f"s3://{self.bucket}/{self.prefix}/client_inference/output/{run_id}/"
        output_key = f"{self.prefix}/client_inference/output/{run_id}/input.csv.out"

        with tempfile.TemporaryDirectory() as tmpdir:
            local_in = os.path.join(tmpdir, "input.csv")
            local_out = os.path.join(tmpdir, "input.csv.out")

            pd.DataFrame(X_proc).to_csv(local_in, index=False, header=False)
            self.s3.upload_file(local_in, self.bucket, input_key)

            start_ts = time.time()
            transformer = sagemaker.transformer.Transformer(
                model_name=self.model_name,
                instance_count=1,
                instance_type=self.instance_type,
                strategy="MultiRecord",
                assemble_with="Line",
                output_path=output_prefix,
                sagemaker_session=self.sm_runtime_session,
            )
            transformer.transform(
                data=f"s3://{self.bucket}/{input_key}",
                content_type="text/csv",
                split_type="Line",
                wait=True,
            )
            duration_sec = round(time.time() - start_ts, 2)

            self.s3.download_file(self.bucket, output_key, local_out)
            scores = pd.read_csv(local_out, header=None).iloc[:, 0].astype(float).tolist()

        if len(scores) != len(records):
            raise RuntimeError(f"Expected {len(records)} scores, received {len(scores)}.")

        results: List[Dict[str, Any]] = []
        for idx, score in enumerate(scores):
            predicted_class = int(score >= self.threshold)
            results.append(
                {
                    "index": idx,
                    "predicted_class": predicted_class,
                    "raw_model_score": round(score, 6),
                    "score_type": "uncalibrated_binary_logistic_output",
                    "threshold": self.threshold,
                    "model_version": self.model_version,
                    "model_name": self.model_name,
                }
            )

        return {
            "transform_job_name": transformer.latest_transform_job.name,
            "duration_sec": duration_sec,
            "record_count": len(records),
            "s3_input_uri": f"s3://{self.bucket}/{input_key}",
            "s3_output_uri": f"s3://{self.bucket}/{output_key}",
            "predictions": results,
        }
