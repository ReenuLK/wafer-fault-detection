from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from data_loader import load_secom
from eda_and_split import create_splits, make_repeated_stratified_cv
from imbalance import ThresholdTuningClassifier
from preprocessing import build_preprocessing_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = [f"sensor_{index}" for index in range(1, 591)]


def build_imbalance_estimator(strategy: str):
    if strategy not in {
        "class_weights",
        "smote",
        "random_undersampling",
        "threshold_tuning",
    }:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")

    class_weight = "balanced" if strategy == "class_weights" else None
    preprocessing = build_preprocessing_pipeline(
        class_weight=class_weight,
    )
    if strategy == "threshold_tuning":
        return ThresholdTuningClassifier(
            estimator=preprocessing,
        )

    steps = preprocessing.steps[:-1]
    classifier = clone(preprocessing.steps[-1][1])
    if strategy == "class_weights":
        sampler = "passthrough"
    elif strategy == "smote":
        sampler = SMOTE(random_state=42, k_neighbors=5)
    else:
        sampler = RandomUnderSampler(random_state=42)

    return ImbalancedPipeline(
        steps=[
            *steps,
            ("resampler", sampler),
            ("classifier", classifier),
        ]
    )


def run_imbalance_experiments() -> pd.DataFrame:
    data = load_secom()
    train, _, _ = create_splits(data)
    train_x = train[FEATURE_COLUMNS]
    train_y = (train["label"] == "fail").astype(int)
    cv = make_repeated_stratified_cv()

    results = []
    for strategy in (
        "class_weights",
        "smote",
        "random_undersampling",
        "threshold_tuning",
    ):
        estimator = build_imbalance_estimator(strategy)
        scores = cross_validate(
            estimator,
            train_x,
            train_y,
            cv=cv,
            scoring={
                "average_precision": "average_precision",
                "f1": "f1",
                "recall": "recall",
            },
            return_estimator=True,
            n_jobs=1,
            error_score="raise",
        )
        thresholds = [
            fitted.threshold_
            for fitted in scores["estimator"]
            if isinstance(fitted, ThresholdTuningClassifier)
        ]
        results.append(
            {
                "strategy": strategy,
                "pr_auc_mean": scores["test_average_precision"].mean(),
                "pr_auc_std": scores["test_average_precision"].std(),
                "f1_mean": scores["test_f1"].mean(),
                "failure_recall_mean": scores["test_recall"].mean(),
                "oof_f1_threshold_mean": (
                    sum(thresholds) / len(thresholds) if thresholds else None
                ),
            }
        )

    return pd.DataFrame(results)


if __name__ == "__main__":
    results = run_imbalance_experiments()
    results = results.sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
    results.insert(0, "cv_rank", range(1, len(results) + 1))

    output = PROJECT_ROOT / "reports"
    output.mkdir(exist_ok=True)
    results.to_csv(output / "imbalance_cv_results.csv", index=False)
    print("Training-only repeated stratified CV; ranked by PR-AUC:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
