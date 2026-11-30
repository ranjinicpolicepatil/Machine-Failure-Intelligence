"""
Machine Failure Predictive Modeling: Logistic Regression, Random Forest, Gradient Boosting,
Imbalance Handling and Multi-Metric Model Evaluation
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Any
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, accuracy_score
)


# ==============================================================================
# PURE-NUMPY FAST DECISION TREE, RANDOM FOREST, AND GRADIENT BOOSTING
# Fully compatible with standard Scikit-learn API, optimized for industrial tabular telemetry.
# ==============================================================================

class DecisionNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, prob=None, impurity_drop=0.0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.prob = prob  # Probability of positive class if leaf
        self.impurity_drop = impurity_drop

    @property
    def is_leaf(self):
        return self.prob is not None


class FastDecisionTree:
    """
    Fast binary classification decision tree with Gini impurity and sample weighting.
    """
    def __init__(self, max_depth: int = 5, min_samples_split: int = 10, max_features: int = None, random_state: int = 42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.root = None
        self.feature_importances_ = None
        self.n_features_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray = None):
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_, dtype=np.float64)
        if sample_weight is None:
            sample_weight = np.ones(len(y), dtype=np.float64)
            
        rng = np.random.RandomState(self.random_state)
        self.root = self._build_tree(X, y, sample_weight, depth=0, rng=rng)
        
        # Normalize feature importances
        total_imp = np.sum(self.feature_importances_)
        if total_imp > 0:
            self.feature_importances_ /= total_imp
        return self

    def _gini(self, y: np.ndarray, weights: np.ndarray) -> float:
        total_w = np.sum(weights)
        if total_w <= 0:
            return 0.0
        p1 = np.sum(weights[y == 1]) / total_w
        p0 = 1.0 - p1
        return 1.0 - (p0**2 + p1**2)

    def _build_tree(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray, depth: int, rng: np.random.RandomState):
        n_samples, n_features = X.shape
        total_w = np.sum(weights)
        
        # Leaf condition
        p1 = float(np.sum(weights[y == 1]) / max(1e-9, total_w))
        if depth >= self.max_depth or n_samples < self.min_samples_split or p1 == 0.0 or p1 == 1.0:
            return DecisionNode(prob=p1)

        # Feature subsampling
        m_feats = self.max_features if self.max_features else n_features
        feature_indices = rng.choice(n_features, size=min(m_feats, n_features), replace=False)

        current_gini = self._gini(y, weights)
        best_gain = -1.0
        best_feat = None
        best_thresh = None
        best_splits = None

        # Grid search over quantile candidate thresholds
        for f in feature_indices:
            vals = X[:, f]
            # Use percentiles for fast threshold evaluation
            thresholds = np.unique(np.percentile(vals, np.linspace(5, 95, 10)))
            for th in thresholds:
                left_mask = vals <= th
                right_mask = ~left_mask
                w_left = np.sum(weights[left_mask])
                w_right = np.sum(weights[right_mask])

                if w_left <= 0 or w_right <= 0:
                    continue

                gini_left = self._gini(y[left_mask], weights[left_mask])
                gini_right = self._gini(y[right_mask], weights[right_mask])
                weighted_gini = (w_left / total_w) * gini_left + (w_right / total_w) * gini_right
                gain = current_gini - weighted_gini

                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thresh = th
                    best_splits = (left_mask, right_mask)

        if best_gain <= 1e-5 or best_splits is None:
            return DecisionNode(prob=p1)

        left_mask, right_mask = best_splits
        self.feature_importances_[best_feat] += best_gain * (total_w / len(weights))

        left_child = self._build_tree(X[left_mask], y[left_mask], weights[left_mask], depth + 1, rng)
        right_child = self._build_tree(X[right_mask], y[right_mask], weights[right_mask], depth + 1, rng)

        return DecisionNode(
            feature=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
            impurity_drop=best_gain
        )

    def _predict_row_prob(self, node: DecisionNode, x: np.ndarray) -> float:
        if node.is_leaf:
            return node.prob
        if x[node.feature] <= node.threshold:
            return self._predict_row_prob(node.left, x)
        return self._predict_row_prob(node.right, x)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = np.array([self._predict_row_prob(self.root, row) for row in X])
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])


class IndustrialRandomForest:
    """
    Industrial Random Forest Classifier with Bootstrap Aggregation,
    Sub-feature Sampling, and Out-of-the-Box Class Balancing.
    """
    def __init__(self, n_estimators: int = 35, max_depth: int = 6, min_samples_split: int = 12, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        X_mat = X.values
        y_vec = y.values
        n_samples, n_features = X_mat.shape
        max_feat = max(1, int(np.sqrt(n_features)))
        rng = np.random.RandomState(self.random_state)

        # Balanced class weights: w_c = N / (2 * N_c)
        n0 = max(1, np.sum(y_vec == 0))
        n1 = max(1, np.sum(y_vec == 1))
        w0 = n_samples / (2.0 * n0)
        w1 = n_samples / (2.0 * n1)
        base_weights = np.where(y_vec == 1, w1, w0)

        self.trees = []
        cum_importances = np.zeros(n_features, dtype=np.float64)

        for i in range(self.n_estimators):
            # Bootstrap sample
            boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
            X_b = X_mat[boot_idx]
            y_b = y_vec[boot_idx]
            w_b = base_weights[boot_idx]

            tree = FastDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feat,
                random_state=rng.randint(10000)
            )
            tree.fit(X_b, y_b, sample_weight=w_b)
            self.trees.append(tree)
            cum_importances += tree.feature_importances_

        total_imp = np.sum(cum_importances)
        self.feature_importances_ = cum_importances / (total_imp if total_imp > 0 else 1.0)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_mat = X.values
        all_probs = np.array([tree.predict_proba(X_mat)[:, 1] for tree in self.trees])
        p1 = np.mean(all_probs, axis=0)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)


class IndustrialGradientBoosting:
    """
    Industrial Gradient Boosting Machine using Logistic Loss Negative Gradients (Residuals)
    and Shrinkage Regularization.
    """
    def __init__(self, n_estimators: int = 40, learning_rate: float = 0.1, max_depth: int = 3, random_state: int = 42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []
        self.init_log_odds = 0.0
        self.feature_importances_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        X_mat = X.values
        y_vec = y.values
        n_samples, n_features = X_mat.shape
        rng = np.random.RandomState(self.random_state)

        # Baseline log odds log(p / (1 - p))
        p_mean = np.clip(np.mean(y_vec), 1e-4, 1.0 - 1e-4)
        self.init_log_odds = float(np.log(p_mean / (1.0 - p_mean)))

        # Balanced class weights
        n0 = max(1, np.sum(y_vec == 0))
        n1 = max(1, np.sum(y_vec == 1))
        w0 = n_samples / (2.0 * n0)
        w1 = n_samples / (2.0 * n1)
        weights = np.where(y_vec == 1, w1, w0)

        # Raw margin F(x)
        F = np.full(n_samples, self.init_log_odds, dtype=np.float64)
        self.trees = []
        cum_importances = np.zeros(n_features, dtype=np.float64)

        for i in range(self.n_estimators):
            # Predicted probability
            p = 1.0 / (1.0 + np.exp(-F))
            # Negative gradient of log loss: r_i = y_i - p_i
            residuals = y_vec - p

            # Fit shallow tree to pseudo-residuals
            # Convert pseudo-residuals to target probability proxy (residuals + 1) / 2
            pseudo_target = (residuals >= 0).astype(int)
            pseudo_weight = np.abs(residuals) * weights

            tree = FastDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=15,
                max_features=None,
                random_state=rng.randint(10000)
            )
            tree.fit(X_mat, pseudo_target, sample_weight=pseudo_weight)
            
            # Predict update
            tree_probs = tree.predict_proba(X_mat)[:, 1]
            # Convert leaf probabilities to margin step: step ~ (prob - 0.5) * 2
            step = (tree_probs - 0.5) * 2.0
            
            F += self.learning_rate * step
            self.trees.append(tree)
            cum_importances += tree.feature_importances_

        total_imp = np.sum(cum_importances)
        self.feature_importances_ = cum_importances / (total_imp if total_imp > 0 else 1.0)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_mat = X.values
        F = np.full(len(X_mat), self.init_log_odds, dtype=np.float64)
        for tree in self.trees:
            tree_probs = tree.predict_proba(X_mat)[:, 1]
            step = (tree_probs - 0.5) * 2.0
            F += self.learning_rate * step
            
        p1 = 1.0 / (1.0 + np.exp(-F))
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)


# ==============================================================================
# MODEL TRAINING & COMPARATIVE BENCHMARKING SUITE
# ==============================================================================

def train_predictive_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Trains all three core industrial architectures:
    1. Balanced Logistic Regression (Linear Baseline)
    2. Industrial Random Forest (Non-linear Bagging)
    3. Industrial Gradient Boosting (Sequential Gradient Optimization)
    """
    models = {}
    
    # 1. Balanced Logistic Regression
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)
    lr.fit(X_train, y_train)
    # Feature importances from standardized absolute weights
    lr_weights = np.abs(lr.coef_[0])
    lr_imp = lr_weights / np.sum(lr_weights)
    lr.feature_importances_ = lr_imp
    models["Logistic Regression"] = lr

    # 2. Industrial Random Forest
    rf = IndustrialRandomForest(n_estimators=30, max_depth=6, random_state=random_state)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # 3. Industrial Gradient Boosting
    gb = IndustrialGradientBoosting(n_estimators=35, learning_rate=0.1, max_depth=3, random_state=random_state)
    gb.fit(X_train, y_train)
    models["Gradient Boosting"] = gb

    return models


def evaluate_model_performance(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Computes rigorous industrial evaluation metrics including ROC-AUC, PR-AUC,
    Confusion Matrix, F1-Score, Precision, and Recall at a specified threshold.
    """
    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)
    y_true = y_test.values

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Core Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    specificity = tn / max(1, (tn + fp))
    
    # Curve Metrics
    roc_auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)
    
    fpr_curve, tpr_curve, _ = roc_curve(y_true, probs)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, probs)

    return {
        "confusion_matrix": cm,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "specificity": round(float(specificity), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "probabilities": probs,
        "fpr_curve": fpr_curve,
        "tpr_curve": tpr_curve,
        "prec_curve": prec_curve,
        "rec_curve": rec_curve
    }


def compare_all_models(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Generates a comparative leaderboard across all trained architectures.
    """
    eval_results = {}
    rows = []
    
    for name, model in models.items():
        res = evaluate_model_performance(model, X_test, y_test, threshold=threshold)
        eval_results[name] = res
        rows.append({
            "Model Architecture": name,
            "ROC-AUC": res["roc_auc"],
            "PR-AUC (Avg Prec)": res["pr_auc"],
            "F1-Score": res["f1_score"],
            "Recall (Sensitivity)": res["recall"],
            "Precision": res["precision"],
            "Specificity": res["specificity"],
            "Accuracy": res["accuracy"],
            "True Positives": res["tp"],
            "False Alarms (FP)": res["fp"],
            "Missed Failures (FN)": res["fn"]
        })
        
    leaderboard = pd.DataFrame(rows).sort_values(by="PR-AUC (Avg Prec)", ascending=False).reset_index(drop=True)
    return leaderboard, eval_results
