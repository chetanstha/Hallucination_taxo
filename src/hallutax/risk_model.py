"""
Hallucination-probability estimation:
    P(hall = 1 | x) = sigmoid(w^T x + b)          (logistic regression)
followed by probability calibration on a held-out calibration split:
    * Platt scaling   (sigmoid fit on the LR scores)
    * Isotonic regression (monotone, non-parametric)

Split discipline (proposal #3, section 6.2): train / calibration / test are
disjoint; the test split is touched only once, for the final numbers.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hallutax.metrics import prob_metrics


class RiskModel:
    def __init__(self, C: float = 0.5, class_weight=None):
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(C=C, max_iter=5000, class_weight=class_weight)
        self.platt = LogisticRegression(C=1e6)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, X, y):
        self.cols = list(X.columns)
        self.lr.fit(self.scaler.fit_transform(X.values), y)
        return self

    def raw(self, X):
        return self.lr.predict_proba(self.scaler.transform(X[self.cols].values))[:, 1]

    def _logit(self, p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def calibrate(self, Xc, yc):
        p = self.raw(Xc)
        self.platt.fit(self._logit(p), yc)
        self.iso.fit(p, yc)
        return self

    def predict(self, X, method="platt"):
        p = self.raw(X)
        if method == "none":
            return p
        if method == "platt":
            return self.platt.predict_proba(self._logit(p))[:, 1]
        if method == "isotonic":
            return self.iso.predict(p)
        raise ValueError(method)

    def coefficients(self):
        return sorted(zip(self.cols, self.lr.coef_[0]), key=lambda t: -abs(t[1]))

    def evaluate(self, X, y):
        return {m: prob_metrics(y, self.predict(X, m)) for m in ("none", "platt", "isotonic")}
