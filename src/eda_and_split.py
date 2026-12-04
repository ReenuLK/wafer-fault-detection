from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import RepeatedStratifiedKFold

from data_loader import load_secom


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = PROJECT_ROOT / "notebooks" / "eda_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def create_splits(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create chronological 70/15/15 train, validation, and test splits."""
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(data)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train = data.iloc[:train_end].copy()
    validation = data.iloc[train_end:validation_end].copy()
    test = data.iloc[validation_end:].copy()

    return train, validation, test


def make_repeated_stratified_cv() -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=42,
    )


def run_eda(data: pd.DataFrame) -> dict:
    sns.set_theme(style="whitegrid")
    feature_columns = [column for column in data.columns if column.startswith("sensor_")]

    missing_percent = data[feature_columns].isna().mean().mul(100)
    missing_above_40 = int((missing_percent > 40).sum())

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(missing_percent, bins=30, color="#4c72b0", edgecolor="white")
    ax.axvline(40, color="#c44e52", linestyle="--", label="40% missing")
    ax.set(title="Missing Values per SECOM Sensor", xlabel="Missing (%)", ylabel="Sensor count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "missing_values_histogram.png", dpi=150)
    plt.close(fig)

    variances = data[feature_columns].var(skipna=True)
    constant_mask = variances.fillna(0).le(1e-5)
    constant_count = int(constant_mask.sum())

    weekly = (
        data.set_index("timestamp")
        .resample("W")
        .agg(failures=("label", lambda values: (values == "fail").sum()), runs=("label", "size"))
        .reset_index()
    )
    weekly["failure_rate"] = weekly["failures"] / weekly["runs"] * 100

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly["timestamp"], weekly["failure_rate"], marker="o", linewidth=1.5)
    ax.set(title="Weekly SECOM Failure Rate", xlabel="Week", ylabel="Failure rate (%)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "failure_rate_over_time.png", dpi=150)
    plt.close(fig)

    fail_percentage = (data["label"] == "fail").mean() * 100

    # Rank class separation by standardized mean difference, avoiding nearly constant sensors.
    rank_rows = []
    pass_data = data.loc[data["label"] == "pass", feature_columns]
    fail_data = data.loc[data["label"] == "fail", feature_columns]
    for sensor in feature_columns:
        pass_values = pass_data[sensor].dropna()
        fail_values = fail_data[sensor].dropna()
        pooled_std = np.sqrt(
            (
                pass_values.var(ddof=1) * (len(pass_values) - 1)
                + fail_values.var(ddof=1) * (len(fail_values) - 1)
            )
            / max(len(pass_values) + len(fail_values) - 2, 1)
        )
        effect = (
            abs(fail_values.mean() - pass_values.mean()) / pooled_std
            if pooled_std > 0
            else 0
        )
        rank_rows.append((sensor, effect))

    differing_sensors = [
        sensor
        for sensor, effect in sorted(rank_rows, key=lambda item: item[1], reverse=True)
        if missing_percent[sensor] <= 40
    ][:6]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, sensor in zip(axes.ravel(), differing_sensors):
        sns.kdeplot(
            data=data,
            x=sensor,
            hue="label",
            common_norm=False,
            fill=True,
            alpha=0.35,
            ax=ax,
        )
        ax.set(title=sensor, xlabel="Sensor value")
    fig.suptitle("Pass vs Fail Sensor Distributions", fontsize=16)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "pass_vs_fail_distributions.png", dpi=150)
    plt.close(fig)

    train, validation, test = create_splits(data)
    split_counts = {
        "train": int((train["label"] == "fail").sum()),
        "validation": int((validation["label"] == "fail").sum()),
        "test": int((test["label"] == "fail").sum()),
    }

    return {
        "feature_count": len(feature_columns),
        "missing_above_40": missing_above_40,
        "constant_count": constant_count,
        "fail_percentage": fail_percentage,
        "differing_sensors": differing_sensors,
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "split_failures": split_counts,
    }


if __name__ == "__main__":
    secom = load_secom()
    results = run_eda(secom)
    print(results)
