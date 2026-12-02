"""
ml_engine.py
Self-contained, scikit-learn-style Machine Learning Regression Engine built with NumPy & Pandas.
Includes preprocessing pipeline, 6 regression algorithms (Linear, Ridge, Polynomial Ridge,
Decision Tree, Random Forest, Gradient Boosting), k-fold cross-validation, and evaluation metrics.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------
def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100.0)


def train_test_split(X: pd.DataFrame, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(round(len(X) * test_size))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y[train_idx],
        y[test_idx],
    )


# ---------------------------------------------------------------------------
# Feature Preprocessor (Encoding + Domain Feature Engineering + Scaling)
# ---------------------------------------------------------------------------
class InsurancePreprocessor:
    """
    Handles domain feature engineering, categorical one-hot encoding,
    and numerical standardization cleanly without train/test leakage.
    """

    NUM_COLS = ["age", "bmi", "children", "claim_history"]
    CAT_COLS = ["sex", "smoker", "region", "blood_pressure", "diabetic", "exercise_frequency"]

    def __init__(self, add_domain_features: bool = True, scale_numeric: bool = True):
        self.add_domain_features = add_domain_features
        self.scale_numeric = scale_numeric
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.num_count_: int = 0

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        if self.add_domain_features:
            smoker_num = (d["smoker"] == "yes").astype(float)
            obese_num = (d["bmi"] >= 30.0).astype(float)
            hyper_num = (d["blood_pressure"] == "hypertension").astype(float)
            diab_num = (d["diabetic"] == "yes").astype(float)
            d["is_obese"] = obese_num
            d["smoker_obese"] = smoker_num * obese_num
            d["smoker_age"] = smoker_num * d["age"]
            d["bmi_excess_sq"] = np.maximum(d["bmi"] - 30.0, 0.0) ** 2
            d["age_sq"] = d["age"] ** 2
            d["diab_hyper"] = diab_num * hyper_num
        return d

    def fit(self, df: pd.DataFrame) -> "InsurancePreprocessor":
        d = self._engineer(df)
        num_cols = list(self.NUM_COLS)
        if self.add_domain_features:
            num_cols += ["is_obese", "smoker_obese", "smoker_age", "bmi_excess_sq", "age_sq", "diab_hyper"]
        self.num_cols_ = num_cols
        self.num_count_ = len(num_cols)

        for col in self.CAT_COLS:
            cats = sorted(d[col].astype(str).unique().tolist())
            self.categories_[col] = cats[1:]  # drop first for full rank

        self.feature_names_ = list(self.num_cols_)
        for col in self.CAT_COLS:
            for c in self.categories_[col]:
                self.feature_names_.append(f"{col}_{c}")

        X_num = d[self.num_cols_].to_numpy(dtype=float)
        self.means_ = X_num.mean(axis=0)
        self.stds_ = np.where(X_num.std(axis=0) > 1e-8, X_num.std(axis=0), 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        d = self._engineer(df)
        X_num = d[self.num_cols_].to_numpy(dtype=float)
        if self.scale_numeric:
            X_num = (X_num - self.means_) / self.stds_

        cat_blocks = []
        for col in self.CAT_COLS:
            vals = d[col].astype(str).to_numpy()
            for c in self.categories_[col]:
                cat_blocks.append((vals == c).astype(float).reshape(-1, 1))

        if cat_blocks:
            return np.hstack([X_num] + cat_blocks)
        return X_num

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


# ---------------------------------------------------------------------------
# Linear, Ridge & Polynomial Ridge Regressors
# ---------------------------------------------------------------------------
class LinearRegressionModel:
    name = "Multiple Linear Regression"

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_b = np.hstack([np.ones((X.shape[0], 1)), X])
        coef, *_ = np.linalg.lstsq(X_b, y, rcond=None)
        self.intercept_ = float(coef[0])
        self.coef_ = coef[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept_ + X @ self.coef_


class RidgeRegressionModel:
    name = "Ridge Regression (L2)"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_b = np.hstack([np.ones((X.shape[0], 1)), X])
        reg = np.eye(X_b.shape[1]) * self.alpha
        reg[0, 0] = 0.0  # do not penalize intercept
        coef = np.linalg.solve(X_b.T @ X_b + reg, X_b.T @ y)
        self.intercept_ = float(coef[0])
        self.coef_ = coef[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept_ + X @ self.coef_


class PolynomialRidgeModel:
    name = "Polynomial Ridge Regression (Deg 2)"

    def __init__(self, alpha: float = 5.0):
        self.alpha = alpha

    @staticmethod
    def _poly2(X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        feats = [X]
        for i in range(d):
            for j in range(i, d):
                feats.append((X[:, i] * X[:, j]).reshape(-1, 1))
        return np.hstack(feats)

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xp = self._poly2(X)
        self.mean_ = Xp.mean(axis=0)
        self.std_ = np.where(Xp.std(axis=0) > 1e-8, Xp.std(axis=0), 1.0)
        Xp_s = (Xp - self.mean_) / self.std_
        X_b = np.hstack([np.ones((Xp_s.shape[0], 1)), Xp_s])
        reg = np.eye(X_b.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        coef = np.linalg.solve(X_b.T @ X_b + reg, X_b.T @ y)
        self.intercept_ = float(coef[0])
        self.coef_ = coef[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xp = self._poly2(X)
        Xp_s = (Xp - self.mean_) / self.std_
        return self.intercept_ + Xp_s @ self.coef_


# ---------------------------------------------------------------------------
# Fast Vectorized CART Decision Tree Regressor
# ---------------------------------------------------------------------------
class _TreeNode:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTreeRegressorModel:
    name = "Decision Tree Regressor"

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        max_features: int | None = None,
        seed: int = 42,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.root: _TreeNode | None = None
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._rng = np.random.default_rng(self.seed)
        self.n_features_ = X.shape[1]
        self._importances = np.zeros(self.n_features_, dtype=float)
        self.root = self._build(X, y, depth=0)
        total = self._importances.sum()
        self.feature_importances_ = self._importances / total if total > 0 else self._importances
        return self

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        n, d = X.shape
        if self.max_features is not None and self.max_features < d:
            feat_indices = self._rng.choice(d, size=self.max_features, replace=False)
        else:
            feat_indices = range(d)

        parent_sum = y.sum()
        parent_sq = np.dot(y, y)
        parent_sse = parent_sq - (parent_sum ** 2) / n

        best_gain = 1e-7
        best_feat = None
        best_thresh = None

        min_leaf = self.min_samples_leaf

        for f in feat_indices:
            xf = X[:, f]
            order = np.argsort(xf)
            xs = xf[order]
            ys = y[order]

            # Find positions where value changes
            diff_mask = xs[1:] != xs[:-1]
            if not np.any(diff_mask):
                continue

            cum_sum = np.cumsum(ys)
            left_n = np.arange(1, n)
            right_n = n - left_n

            valid = diff_mask & (left_n >= min_leaf) & (right_n >= min_leaf)
            if not np.any(valid):
                continue

            ls = cum_sum[:-1][valid]
            rs = parent_sum - ls
            ln = left_n[valid]
            rn = right_n[valid]

            # Reduction in SSE = (ls^2 / ln + rs^2 / rn) - (parent_sum^2 / n)
            score = (ls * ls) / ln + (rs * rs) / rn
            best_i = int(np.argmax(score))
            gain = float(score[best_i] - (parent_sum * parent_sum) / n)

            if gain > best_gain:
                best_gain = gain
                best_feat = f
                idx_split = np.flatnonzero(valid)[best_i]
                best_thresh = float(0.5 * (xs[idx_split] + xs[idx_split + 1]))

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        n = len(y)
        if depth >= self.max_depth or n < self.min_samples_split or np.std(y) < 1e-6:
            return _TreeNode(value=float(np.mean(y)))

        feat, thresh, gain = self._best_split(X, y)
        if feat is None:
            return _TreeNode(value=float(np.mean(y)))

        self._importances[feat] += gain
        left_mask = X[:, feat] <= thresh
        left = self._build(X[left_mask], y[left_mask], depth + 1)
        right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return _TreeNode(feature=feat, threshold=thresh, left=left, right=right)

    def _predict_batch(self, node: _TreeNode, X: np.ndarray) -> np.ndarray:
        if node.value is not None:
            return np.full(X.shape[0], node.value, dtype=float)
        mask = X[:, node.feature] <= node.threshold
        out = np.empty(X.shape[0], dtype=float)
        if np.any(mask):
            out[mask] = self._predict_batch(node.left, X[mask])
        if np.any(~mask):
            out[~mask] = self._predict_batch(node.right, X[~mask])
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._predict_batch(self.root, X)


# ---------------------------------------------------------------------------
# Random Forest Regressor
# ---------------------------------------------------------------------------
class RandomForestRegressorModel:
    name = "Random Forest Regressor"

    def __init__(
        self,
        n_estimators: int = 40,
        max_depth: int = 10,
        min_samples_split: int = 8,
        min_samples_leaf: int = 3,
        max_features_ratio: float = 0.75,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features_ratio = max_features_ratio
        self.seed = seed
        self.trees_: list[DecisionTreeRegressorModel] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        max_feat = max(1, int(round(d * self.max_features_ratio)))
        self.trees_ = []
        importances = np.zeros(d, dtype=float)

        for i in range(self.n_estimators):
            boot_idx = rng.integers(0, n, size=n)
            tree = DecisionTreeRegressorModel(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feat,
                seed=self.seed + i + 1,
            )
            tree.fit(X[boot_idx], y[boot_idx])
            self.trees_.append(tree)
            importances += tree.feature_importances_

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.mean([t.predict(X) for t in self.trees_], axis=0)
        return preds


# ---------------------------------------------------------------------------
# Gradient Boosting Regressor
# ---------------------------------------------------------------------------
class GradientBoostingRegressorModel:
    name = "Gradient Boosting Regressor"

    def __init__(
        self,
        n_estimators: int = 120,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        subsample: float = 0.85,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed
        self.init_pred_: float = 0.0
        self.trees_: list[DecisionTreeRegressorModel] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.init_pred_ = float(np.mean(y))
        pred = np.full(n, self.init_pred_, dtype=float)
        self.trees_ = []
        importances = np.zeros(d, dtype=float)
        sub_n = max(1, int(round(n * self.subsample)))

        for i in range(self.n_estimators):
            residuals = y - pred
            if self.subsample < 1.0:
                idx = rng.choice(n, size=sub_n, replace=False)
                Xs, rs = X[idx], residuals[idx]
            else:
                Xs, rs = X, residuals

            tree = DecisionTreeRegressorModel(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                seed=self.seed + i + 1,
            )
            tree.fit(Xs, rs)
            self.trees_.append(tree)
            pred += self.learning_rate * tree.predict(X)
            importances += tree.feature_importances_

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.full(X.shape[0], self.init_pred_, dtype=float)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(X)
        return pred


# ---------------------------------------------------------------------------
# End-to-End Pipeline & K-Fold Cross-Validation
# ---------------------------------------------------------------------------
class InsurancePipeline:
    """Combines InsurancePreprocessor and a regression model into one serializable object."""

    def __init__(self, preprocessor: InsurancePreprocessor, model):
        self.preprocessor = preprocessor
        self.model = model

    def fit(self, X_df: pd.DataFrame, y: np.ndarray):
        X = self.preprocessor.fit_transform(X_df)
        self.model.fit(X, y)
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(X_df)
        return self.model.predict(X)


def cross_validate_r2(model_factory, X_df: pd.DataFrame, y: np.ndarray, k: int = 5, seed: int = 42, add_domain_features: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_df))
    folds = np.array_split(idx, k)
    scores = []
    for i in range(k):
        val_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        prep = InsurancePreprocessor(add_domain_features=add_domain_features, scale_numeric=True)
        X_tr = prep.fit_transform(X_df.iloc[tr_idx].reset_index(drop=True))
        X_va = prep.transform(X_df.iloc[val_idx].reset_index(drop=True))
        m = model_factory()
        m.fit(X_tr, y[tr_idx])
        preds = m.predict(X_va)
        scores.append(r2_score(y[val_idx], preds))
    return {
        "cv_r2_mean": float(np.mean(scores)),
        "cv_r2_std": float(np.std(scores)),
        "fold_scores": [float(s) for s in scores],
    }
