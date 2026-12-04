import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    mutual_info_classif,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MissingnessFilter(BaseEstimator, TransformerMixin):
    """Drop sensors whose training-fold missing fraction exceeds the limit."""

    def __init__(self, max_missing_fraction: float = 0.40):
        self.max_missing_fraction = max_missing_fraction

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("MissingnessFilter expects a pandas DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        missing_fraction = X.isna().mean()
        self.kept_features_ = self.feature_names_in_[
            missing_fraction.to_numpy() <= self.max_missing_fraction
        ]
        if len(self.kept_features_) == 0:
            raise ValueError("MissingnessFilter removed every sensor.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.loc[:, self.kept_features_]

    def get_feature_names_out(self, input_features=None):
        return self.kept_features_


class TrainingStatisticsFeatures(BaseEstimator, TransformerMixin):
    """Append outlier-count and mean absolute z-score using training statistics."""

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TrainingStatisticsFeatures expects a pandas DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.mean_ = X.mean().fillna(0).to_numpy(dtype=float)
        self.std_ = X.std(ddof=0).replace(0, np.nan).fillna(1).to_numpy(dtype=float)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        values = X.loc[:, self.feature_names_in_].to_numpy(dtype=float)
        z_scores = np.abs((values - self.mean_) / self.std_)
        observed = np.isfinite(values)
        z_scores[~observed] = np.nan
        outlier_count = ((z_scores > 3) & observed).sum(axis=1)
        observed_count = observed.sum(axis=1)
        mean_absolute_z = np.divide(
            np.nansum(z_scores, axis=1),
            observed_count,
            out=np.zeros(len(X), dtype=float),
            where=observed_count > 0,
        )
        result = X.copy()
        result["engineered_outlier_sensor_count"] = outlier_count
        result["engineered_mean_absolute_z"] = mean_absolute_z
        return result


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Keep the first sensor from each highly correlated pair, learned on fit data."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("CorrelationFilter requires a 2D feature matrix.")
        correlation = pd.DataFrame(values).corr().abs().fillna(0).to_numpy()
        upper_triangle = np.triu(correlation, k=1)
        self.kept_features_ = np.flatnonzero(
            ~np.any(upper_triangle > self.threshold, axis=0)
        )
        if len(self.kept_features_) == 0:
            raise ValueError("CorrelationFilter removed every feature.")
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.kept_features_]

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = np.arange(
                int(self.kept_features_.max()) + 1, dtype=object
            )
        return np.asarray(input_features, dtype=object)[self.kept_features_]


def _feature_selector(name: str, top_k: int):
    if name == "none":
        return "passthrough"
    if name == "mutual_information":
        return SelectKBest(
            score_func=lambda X, y: mutual_info_classif(X, y, random_state=42),
            k=top_k,
        )
    if name == "l1_logistic":
        estimator = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            class_weight="balanced",
            C=0.1,
            max_iter=2000,
            random_state=42,
        )
        return SelectFromModel(estimator, threshold=-np.inf, max_features=top_k)
    if name == "tree_importance":
        estimator = ExtraTreesClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        return SelectFromModel(estimator, threshold=-np.inf, max_features=top_k)
    raise ValueError(f"Unknown feature selector: {name}")


def build_preprocessing_pipeline(
    *,
    imputation: str = "median",
    add_missing_indicators: bool = False,
    selector: str = "none",
    engineered_features: bool = False,
    drop_high_missing: bool = True,
    remove_zero_variance: bool = True,
    remove_correlated: bool = True,
    scale_features: bool = True,
    top_k: int = 50,
    class_weight: str | None = "balanced",
) -> Pipeline:
    if imputation == "median":
        imputer = SimpleImputer(
            strategy="median",
            add_indicator=add_missing_indicators,
            keep_empty_features=True,
        )
    elif imputation == "knn":
        imputer = KNNImputer(
            n_neighbors=5,
            add_indicator=add_missing_indicators,
            keep_empty_features=True,
        )
    else:
        raise ValueError(f"Unknown imputation method: {imputation}")

    return Pipeline(
        steps=[
            (
                "training_statistics_features",
                TrainingStatisticsFeatures() if engineered_features else "passthrough",
            ),
            (
                "missingness_filter",
                MissingnessFilter(max_missing_fraction=0.40)
                if drop_high_missing
                else "passthrough",
            ),
            (
                "variance_filter",
                VarianceThreshold(threshold=1e-5)
                if remove_zero_variance
                else "passthrough",
            ),
            ("imputer", imputer),
            ("scaler", StandardScaler() if scale_features else "passthrough"),
            (
                "correlation_filter",
                CorrelationFilter(threshold=0.95)
                if remove_correlated
                else "passthrough",
            ),
            ("feature_selection", _feature_selector(selector, top_k)),
            (
                "classifier",
                LogisticRegression(
                    solver="liblinear",
                    class_weight=class_weight,
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )
