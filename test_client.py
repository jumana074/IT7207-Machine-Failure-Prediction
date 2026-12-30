import math
import pytest
from inference_client import InputValidationError, MachineFailureClient

SAMPLE_VALID = {
    "Type": "M",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 0,
}


def test_valid_record_schema():
    assert set(SAMPLE_VALID.keys()) == {
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    }


@pytest.mark.parametrize(
    "bad_record",
    [
        {k: v for k, v in SAMPLE_VALID.items() if k != "Tool wear [min]"},
        {**SAMPLE_VALID, "Type": "X"},
        {**SAMPLE_VALID, "Torque [Nm]": "high"},
        {**SAMPLE_VALID, "Rotational speed [rpm]": math.inf},
    ],
)
def test_invalid_records_rejected_locally(bad_record):
    with pytest.raises(InputValidationError):
        MachineFailureClient.validate_records([bad_record])