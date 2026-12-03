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
