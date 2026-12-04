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

## Leakage-Safe Preprocessing

Run `python src\run_preprocessing_experiments.py` to compare preprocessing options and ablations. The pipeline is implemented in [src/preprocessing.py](src/preprocessing.py), and the runner is [src/run_preprocessing_experiments.py](src/run_preprocessing_experiments.py). Each transformer learns its sensor drop-list, variance, imputation values, scaling parameters, correlation filter, engineered-feature statistics, and feature-selection model from the current training fold only. The fixed pipeline drops sensors with more than 40% training-fold missingness, applies `VarianceThreshold(1e-5)`, imputes, scales, removes one sensor from each pair above 0.95 absolute correlation, optionally selects features, and fits a class-weighted logistic regression. The engineered features use training-fold mean and standard deviation to count out-of-range sensors and calculate each run's mean absolute z-score. All scores below are averages across the same 15 repeated stratified folds of the 1,096-row training partition; the chronological validation and test partitions are not used in this comparison. Average precision is emphasized because failures are rare; F1 and failure recall are included for context.

### Imputation and Feature-Selection Comparison

| Option (other settings held fixed) | Average precision (mean ± SD) | F1 | Failure recall |
|---|---:|---:|---:|
| Median imputation, no indicators | 0.1763 ± 0.0584 | 0.1966 | 0.2775 |
| Median imputation, indicators | 0.1723 ± 0.0576 | 0.2065 | 0.2864 |
| KNN imputation, no indicators | 0.1819 ± 0.0598 | 0.1880 | 0.2647 |
| KNN imputation, indicators | 0.1768 ± 0.0567 | 0.2070 | 0.2908 |
| Mutual information, top 50 | 0.1657 ± 0.0561 | 0.2179 | 0.5203 |
| L1 logistic, top 50 | 0.1576 ± 0.0581 | 0.1832 | 0.3169 |
| ExtraTrees importance, top 50 | 0.1680 ± 0.0568 | 0.2211 | 0.4919 |

### Preprocessing Ablation

All rows use the same class-weighted logistic-regression estimator and median imputation. Each ablation changes only the named component relative to the full pipeline.

| Configuration | Average precision (mean ± SD) | F1 | Failure recall |
|---|---:|---:|---:|
| Full preprocessing | 0.1728 ± 0.0582 | 0.2137 | 0.3075 |
| No missingness filter | 0.1717 ± 0.0613 | 0.1872 | 0.2694 |
| No variance filter | 0.1687 ± 0.0548 | 0.1844 | 0.2603 |
| No standard scaling | 0.1739 ± 0.0593 | 0.2148 | 0.3261 |
| No correlation filter | 0.1852 ± 0.0534 | 0.2112 | 0.2950 |
| With missing indicators | 0.1733 ± 0.0592 | 0.2094 | 0.2950 |
| With engineered features | 0.1763 ± 0.0584 | 0.1966 | 0.2775 |

KNN without missing indicators has the highest average precision among the imputation options, although its F1 and failure recall are lower than the indicator variants. Mutual-information selection and ExtraTrees selection substantially increase failure recall compared with the unselected baseline, while ExtraTrees has the highest F1 among the selectors. Removing the correlation filter gives higher average precision in this ablation, so its value should be weighed against reduced dimensionality and stability rather than assumed. Omitting scaling modestly increases average precision, F1, and recall in this run; the full pipeline retains scaling as the fixed preprocessing choice for the planned modeling comparisons. Adding the two engineered features slightly improves average precision over the full baseline, but not F1 or recall. Fold-to-fold standard deviations are substantial, so these training-only results are exploratory and do not replace final chronological validation or the untouched test evaluation.

## Class-Imbalance Comparison

Run `python src\run_imbalance_experiments.py` to compare imbalance strategies with the same logistic-regression estimator and the same fold-local preprocessing. The SMOTE and random-undersampling samplers are inside an `imblearn.pipeline.Pipeline`, so they resample only each outer training fold. The no-resampling strategy chooses an F1-maximizing decision threshold from out-of-fold probabilities generated within each outer training fold; its outer PR-AUC still uses continuous probabilities, since PR-AUC is threshold-independent. Results below use the 15 repeated stratified folds on the training partition only; neither chronological validation nor test data was used.

| Strategy | PR-AUC (mean ± SD) | F1 | Failure recall | Tuned threshold |
|---|---:|---:|---:|---:|
| Class weights (`balanced`) | **0.1728 ± 0.0582** | 0.2137 | 0.3075 | — |
| SMOTE | 0.1717 ± 0.0607 | 0.2063 | 0.2864 | — |
| Random undersampling | 0.1493 ± 0.0668 | 0.1740 | **0.6533** | — |
| No resampling, F1 threshold tuning | 0.1724 ± 0.0555 | 0.1895 | 0.3933 | 0.1713* |

Class weights win on the requested cross-validated PR-AUC, narrowly ahead of threshold tuning and SMOTE. Random undersampling achieves much higher failure recall at the cost of the lowest PR-AUC and F1, illustrating the precision-recall trade-off. The threshold-tuning arm's mean threshold was 0.1713 across outer folds; each fold selected its own threshold using only its training data. The threshold changes F1 and recall, not PR-AUC, so the ranking is based on the models' probability scores rather than a chosen operating point. Full-precision scores are saved in `reports/imbalance_cv_results.csv`; the untouched chronological test partition remains reserved for final evaluation.

*Mean of the per-outer-fold F1 thresholds selected using three-fold stratified out-of-fold predictions within each outer training fold.*
