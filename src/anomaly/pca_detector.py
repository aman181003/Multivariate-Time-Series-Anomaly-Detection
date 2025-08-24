from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple


class PCABasedDetector:
    def __init__(self, n_components: float = 0.95, random_state: int = 7, eps: float = 1e-12):
        self.n_components = n_components
        self.random_state = random_state
        self.eps = eps
        self.scaler = None
        self.pca = None
        self.train_feature_std_ = None

    def fit(self, X_train: pd.DataFrame) -> None:
        self.train_feature_std_ = X_train.std(axis=0, ddof=1).values
        self.train_feature_std_ = np.where(self.train_feature_std_ == 0.0, 1.0, self.train_feature_std_)
        self.scaler = StandardScaler(with_mean=True, with_std=True)
        Xs = self.scaler.fit_transform(X_train.values)
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        self.pca.fit(Xs)

    def _reconstruct(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        Z = self.pca.transform(Xs)
        Xs_hat = self.pca.inverse_transform(Z)
        X_hat = self.scaler.inverse_transform(Xs_hat)
        return X_hat

    def score(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        Xv = X.values.astype(float)
        X_hat = self._reconstruct(Xv)
        abs_resid = np.abs(Xv - X_hat)
        denom = (self.train_feature_std_ + self.eps)
        per_feature_r = abs_resid / denom
        S = per_feature_r.sum(axis=1)
        return S, per_feature_r

    def score_with_contributors(
        self,
        X: pd.DataFrame,
        feature_cols: List[str],
        max_top: int = 7,
        min_percent: float = 1.0,
    ) -> Tuple[np.ndarray, List[List[str]]]:
        S, r = self.score(X)
        sums = np.maximum(S, 1e-12)
        contrib_pct = (r / sums[:, None]) * 100.0
        names = np.array(feature_cols)
        top_lists: List[List[str]] = []
        for i in range(contrib_pct.shape[0]):
            row = contrib_pct[i]
            idx = np.where(row > min_percent)[0]
            if idx.size == 0:
                top_lists.append([])
                continue
            order = np.lexsort((names[idx], -row[idx]))
            chosen = names[idx][order][:max_top]
            top_lists.append(chosen.tolist())
        return S, top_lists
