# IT7207 Machine Failure Prediction — AWS SageMaker Capstone

A cloud-based predictive maintenance prototype built for **IT7207: Cloud ML Fundamentals** (Bahrain Polytechnic) using the **UCI AI4I 2020 Predictive Maintenance Dataset** (`ai4i2020.csv`). The project trains an XGBoost binary classifier on Amazon SageMaker, packages preprocessing metadata and threshold settings alongside the model artifact, validates raw equipment readings client-side, and executes batch inference via SageMaker Batch Transform.

> **Privacy & Security Note:** This repository is sanitized for public hosting. It omits AWS access keys, session tokens, account identifiers, IAM role ARNs/names, and student identification numbers (private assessment details belong on the Moodle cover sheet and submission ZIP).

---

## Table of Contents

- [Project Overview & Workshop Context](#project-overview--workshop-context)
- [Repository Structure](#repository-structure)
- [Environment & Setup](#environment--setup)
- [End-to-End Workflow (Steps 1–16)](#end-to-end-workflow-steps-116)
- [Key Results & Evaluation](#key-results--evaluation)
- [Consistency, Resource Usage & Cleanup](#consistency-resource-usage--cleanup)
- [Limitations & Responsible Operation](#limitations--responsible-operation)
- [References](#references)

---

## Project Overview & Workshop Context

Workshop technicians can submit six equipment readings to identify whether a machine failure (`1`) or normal operation (`0`) occurs for that record:

| Input Field | Allowed Values / Unit | Role |
| :--- | :--- | :--- |
| `Type` | `L`, `M`, `H` | Machine quality tier (one-hot encoded) |
| `Air temperature [K]` | Kelvin | Numeric feature |
| `Process temperature [K]` | Kelvin | Numeric feature |
| `Rotational speed [rpm]` | rpm | Numeric feature |
| `Torque [Nm]` | Nm | Numeric feature |
| `Tool wear [min]` | minutes | Numeric feature |

Excluded columns: identifiers (`UDI`, `Product ID`) and failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) to prevent target leakage.

---

## Repository Structure

```text
IT7207-Machine-Failure-Prediction/
├── README.md
├── requirements.txt
├── data_dictionary.md
├── .gitignore
├── ai4i2020.csv
├── machine_train.csv
├── machine_validation.csv
├── machine_validation_input.csv
├── val_predictions.csv.out
├── IT7207_Machine_Failure_Prediction.ipynb
├── inference_client.py
├── test_client.py
├── deployment_config.json
├── model_selection.json
├── test_predictions_deployed.csv
├── model/
│   ├── model.tar.gz
│   ├── preprocessor.joblib
│   ├── model_metadata.json
│   └── model_selection.json
├── examples/
│   ├── sample_valid.json
│   └── sample_invalid.json
└── screenshots/
