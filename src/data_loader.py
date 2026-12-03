from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def load_secom(
    features_path: Path | str = DATA_DIR / "secom.data",
    labels_path: Path | str = DATA_DIR / "secom_labels.data",
) -> pd.DataFrame:
    features_path = Path(features_path)
    labels_path = Path(labels_path)

    features = pd.read_csv(
        features_path,
        sep=r"\s+",
        header=None,
        na_values=["NaN"],
        dtype="float64",
    )
    features.columns = [f"sensor_{index}" for index in range(1, features.shape[1] + 1)]

    labels = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["original_label", "timestamp"],
        quotechar='"',
    )
    labels["timestamp"] = pd.to_datetime(
        labels["timestamp"],
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    )
    labels["label"] = labels["original_label"].map(
        {-1: "pass", 1: "fail"}
    )

    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Row mismatch: features has {features.shape[0]} rows, "
            f"labels has {labels.shape[0]} rows."
        )
    if labels["label"].isna().any():
        unexpected = labels.loc[labels["label"].isna(), "original_label"].unique()
        raise ValueError(f"Unexpected SECOM labels: {unexpected.tolist()}")

    data = pd.concat(
        [labels[["timestamp", "label", "original_label"]], features],
        axis=1,
    )
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)
    data.attrs["ordered_by_timestamp"] = True
    return data


if __name__ == "__main__":
    secom = load_secom()
    print(f"Shape: {secom.shape}")
    print(f"Failures: {(secom['label'] == 'fail').sum()}")
    print(f"Passes: {(secom['label'] == 'pass').sum()}")
    print(f"Timestamp range: {secom['timestamp'].min()} to {secom['timestamp'].max()}")
