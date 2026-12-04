# wafer-fault-detection
Leakage-safe ML pipeline for semiconductor fault detection on SECOM sensor data. Time-based validation, imbalance handling, Optuna-tuned supervised and anomaly models, cost-based thresholding, SHAP and MLflow tracking.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\data_loader.py
```

The SECOM files are stored in `data/`. The loader reads 590 sensor features and
the label/timestamp file, maps label `-1` to `pass` and label `1` to `fail`,
parses timestamps, and sorts all rows chronologically.

## EDA Findings

The SECOM data contains 1,567 wafers and 590 numeric sensors, and 32 sensors have more than 40% missing values. Using a variance threshold of `1e-5`, 148 sensors are constant or near-zero variance and are candidates for removal. The exact class distribution is 104 failures (6.64%) and 1,463 passes (93.36%), confirming severe class imbalance. Weekly failure rates show temporal drift, falling from 23.08% in the first week to 1.06% in the final week, with a later cluster around 8.88% in the week starting 5 October. Sensors `sensor_60`, `sensor_104`, `sensor_511`, `sensor_349`, `sensor_432`, and `sensor_435` show the strongest standardized pass-versus-fail separation among sensors with no more than 40% missing values. The chronological 70/15/15 split contains 1,096 training rows (78 failures), 235 validation rows (17 failures), and 236 test rows (9 failures). The test partition remains held out until final evaluation, while training comparisons use `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`.
