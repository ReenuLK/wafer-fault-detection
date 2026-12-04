from pathlib import Path

import pandas as pd
from sklearn.model_selection import cross_validate

from data_loader import load_secom
from eda_and_split import create_splits, make_repeated_stratified_cv
from preprocessing import build_preprocessing_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = [f"sensor_{index}" for index in range(1, 591)]


def evaluate(name: str, train_x, train_y, *, cv, **pipeline_options) -> dict:
    estimator = build_preprocessing_pipeline(**pipeline_options)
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
        n_jobs=1,
        error_score="raise",
    )
    return {
        "experiment": name,
        "average_precision": scores["test_average_precision"].mean(),
        "average_precision_std": scores["test_average_precision"].std(),
        "f1": scores["test_f1"].mean(),
        "recall": scores["test_recall"].mean(),
    }


def run_experiments() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_secom()
    train, _, _ = create_splits(data)
    train_x = train[FEATURE_COLUMNS]
    train_y = (train["label"] == "fail").astype(int)
    cv = make_repeated_stratified_cv()

    option_results = []
    for imputation in ("median", "knn"):
        for indicators in (False, True):
            name = f"{imputation}, indicators={indicators}"
            option_results.append(
                evaluate(
                    name,
                    train_x,
                    train_y,
                    cv=cv,
                    imputation=imputation,
                    add_missing_indicators=indicators,
                    selector="none",
                    engineered_features=True,
                )
            )
    for selector in ("mutual_information", "l1_logistic", "tree_importance"):
        option_results.append(
            evaluate(
                selector,
                train_x,
                train_y,
                cv=cv,
                imputation="median",
                add_missing_indicators=False,
                selector=selector,
                engineered_features=True,
            )
        )

    baseline = {
        "imputation": "median",
        "add_missing_indicators": False,
        "selector": "none",
        "engineered_features": False,
        "drop_high_missing": True,
        "remove_zero_variance": True,
        "remove_correlated": True,
        "scale_features": True,
    }
    ablation_results = [
        evaluate("Full preprocessing", train_x, train_y, cv=cv, **baseline)
    ]
    ablations = [
        ("No missingness filter", {"drop_high_missing": False}),
        ("No variance filter", {"remove_zero_variance": False}),
        ("No standard scaling", {"scale_features": False}),
        ("No correlation filter", {"remove_correlated": False}),
        ("With missing indicators", {"add_missing_indicators": True}),
        ("With engineered features", {"engineered_features": True}),
    ]
    for name, changes in ablations:
        options = {**baseline, **changes}
        ablation_results.append(
            evaluate(name, train_x, train_y, cv=cv, **options)
        )

    return pd.DataFrame(option_results), pd.DataFrame(ablation_results)


if __name__ == "__main__":
    options, ablations = run_experiments()
    output = PROJECT_ROOT / "reports"
    output.mkdir(exist_ok=True)
    options.to_csv(output / "preprocessing_options_cv.csv", index=False)
    ablations.to_csv(output / "preprocessing_ablation_cv.csv", index=False)
    print("Preprocessing options (training-only repeated stratified CV):")
    print(options.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nAblation (training-only repeated stratified CV):")
    print(ablations.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
