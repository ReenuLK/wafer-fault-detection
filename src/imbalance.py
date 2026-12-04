import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class ThresholdTuningClassifier(ClassifierMixin, BaseEstimator):
    """Tune an F1 threshold from out-of-fold training probabilities."""

    def __init__(self, estimator, cv=None):
        self.estimator = estimator
        self.cv = cv

    def fit(self, X, y):
        y = np.asarray(y)
        splitter = self.cv or StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42,
        )
        out_of_fold_probabilities = cross_val_predict(
            clone(self.estimator),
            X,
            y,
            cv=splitter,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        precision, recall, thresholds = precision_recall_curve(
            y,
            out_of_fold_probabilities,
            pos_label=1,
        )
        f1_scores = np.divide(
            2 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros_like(precision[:-1]),
            where=(precision[:-1] + recall[:-1]) > 0,
        )
        self.threshold_ = float(thresholds[int(np.argmax(f1_scores))])
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        positive_class_index = int(np.flatnonzero(self.classes_ == 1)[0])
        positive_probability = self.predict_proba(X)[:, positive_class_index]
        return np.where(
            positive_probability >= self.threshold_,
            1,
            self.classes_[self.classes_ != 1][0],
        )
