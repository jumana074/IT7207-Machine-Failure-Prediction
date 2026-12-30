# Data Dictionary — AI4I 2020 Predictive Maintenance Dataset

Source: UCI Machine Learning Repository (DOI: 10.24432/C5HS5C), 10,000 synthetic records.

## Input Features (6)
| Column | Type / Values | Unit | Role |
| --- | --- | --- | --- |
| `Type` | `L`, `M`, `H` | Category | One-hot encoded input |
| `Air temperature [K]` | Numeric | Kelvin | Input |
| `Process temperature [K]` | Numeric | Kelvin | Input |
| `Rotational speed [rpm]` | Numeric | rpm | Input |
| `Torque [Nm]` | Numeric | Nm | Input |
| `Tool wear [min]` | Numeric | minutes | Input |

## Target
- `Machine failure`: `0` = no failure, `1` = failure.

## Excluded Columns
- Identifiers: `UDI`, `Product ID`
- Failure-mode flags (excluded to prevent leakage): `TWF`, `HDF`, `PWF`, `OSF`, `RNF`