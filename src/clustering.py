"""
Operating Regime Pattern Discovery via Pure Vectorized K-Means and SVD Dimensionality Reduction
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from src.config import SENSOR_COLS


class VectorKMeans:
    """
    Robust pure-NumPy implementation of K-Means Clustering with KMeans++ initialization.
    Fully immune to Windows Application Control binary policy restrictions.
    """
    def __init__(self, n_clusters: int = 4, max_iter: int = 150, tol: float = 1e-4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        rng = np.random.RandomState(self.random_state)

        # 1. K-Means++ Initialization
        centers = np.empty((self.n_clusters, n_features), dtype=np.float64)
        # First center uniformly at random
        first_idx = rng.randint(n_samples)
        centers[0] = X[first_idx]

        # Remaining centers chosen with probability proportional to D(x)^2
        for c_idx in range(1, self.n_clusters):
            # Compute distance squared to nearest existing center
            dists_sq = np.min([np.sum((X - centers[i])**2, axis=1) for i in range(c_idx)], axis=0)
            probs = dists_sq / np.sum(dists_sq)
            next_idx = rng.choice(n_samples, p=probs)
            centers[c_idx] = X[next_idx]

        # 2. Lloyd's Algorithm Iterations
        for it in range(self.max_iter):
            # Distance from all points to all centers: shape (n_samples, n_clusters)
            # (x - c)^2 = x^2 - 2xc + c^2
            dists = np.linalg.norm(X[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            new_centers = np.empty_like(centers)
            for k in range(self.n_clusters):
                cluster_pts = X[labels == k]
                if len(cluster_pts) > 0:
                    new_centers[k] = np.mean(cluster_pts, axis=0)
                else:
                    new_centers[k] = centers[k]

            shift = np.sum((centers - new_centers)**2)
            centers = new_centers
            if shift < self.tol:
                break

        self.cluster_centers_ = centers
        dists = np.linalg.norm(X[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2)
        self.labels_ = np.argmin(dists, axis=1)
        self.inertia_ = float(np.sum(np.min(dists**2, axis=1)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        dists = np.linalg.norm(X[:, np.newaxis, :] - self.cluster_centers_[np.newaxis, :, :], axis=2)
        return np.argmin(dists, axis=1)


def compute_silhouette_sample(X: np.ndarray, labels: np.ndarray, max_samples: int = 1500, random_state: int = 42) -> float:
    """
    Subsamples up to max_samples for rapid, exact silhouette calculation.
    """
    n_samples = len(X)
    if n_samples > max_samples:
        rng = np.random.RandomState(random_state)
        sample_idx = rng.choice(n_samples, size=max_samples, replace=False)
        X_sub = X[sample_idx]
        labels_sub = labels[sample_idx]
    else:
        X_sub = X
        labels_sub = labels

    unique_labels = np.unique(labels_sub)
    if len(unique_labels) <= 1:
        return 0.0

    n_sub = len(X_sub)
    s_vals = []
    
    # Precompute pairwise distances
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    dot_prod = np.dot(X_sub, X_sub.T)
    sq_norms = np.diag(dot_prod)
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2 * dot_prod
    dist_mat = np.sqrt(np.maximum(dist_sq, 0.0))

    for i in range(n_sub):
        c_i = labels_sub[i]
        same_mask = (labels_sub == c_i)
        same_mask[i] = False
        
        if np.sum(same_mask) > 0:
            a_i = np.mean(dist_mat[i, same_mask])
        else:
            a_i = 0.0

        b_i = np.inf
        for other_c in unique_labels:
            if other_c == c_i:
                continue
            other_mask = (labels_sub == other_c)
            if np.sum(other_mask) > 0:
                mean_dist = np.mean(dist_mat[i, other_mask])
                if mean_dist < b_i:
                    b_i = mean_dist

        max_ab = max(a_i, b_i)
        if max_ab > 0:
            s_vals.append((b_i - a_i) / max_ab)
        else:
            s_vals.append(0.0)

    return float(np.mean(s_vals))


def compute_elbow_and_silhouette(X_norm: np.ndarray, k_range: range = range(2, 8)) -> Tuple[List[int], List[float], List[float]]:
    """
    Computes both Inertia (Elbow) and Silhouette scores across a range of k values.
    """
    inertias = []
    silhouettes = []
    k_list = list(k_range)

    for k in k_list:
        model = VectorKMeans(n_clusters=k, random_state=42).fit(X_norm)
        inertias.append(model.inertia_)
        sil = compute_silhouette_sample(X_norm, model.labels_, max_samples=1200)
        silhouettes.append(round(sil, 4))

    return k_list, inertias, silhouettes


def fit_operating_clusters(
    df: pd.DataFrame, 
    n_clusters: int = 4
) -> Tuple[pd.DataFrame, VectorKMeans, pd.DataFrame, np.ndarray]:
    """
    Fits K-Means on normalized operational sensors, discovers regimes,
    and computes 2D & 3D PCA coordinates via SVD.
    """
    feature_cols = list(SENSOR_COLS.keys())
    X = df[feature_cols].copy().values
    
    # Z-score normalization for clustering
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    X_norm = (X - means) / stds

    # Fit K-Means
    kmeans = VectorKMeans(n_clusters=n_clusters, random_state=42).fit(X_norm)
    
    # Dimensionality Reduction via SVD (Principal Component Analysis)
    # Center X_norm
    X_centered = X_norm - np.mean(X_norm, axis=0)
    u, s, vt = np.linalg.svd(X_centered, full_matrices=False)
    # Project to top 3 PCs
    pca_3d = np.dot(X_centered, vt[:3].T)
    
    res_df = df.copy()
    res_df["Cluster"] = [f"Regime {k+1}" for k in kmeans.labels_]
    res_df["Cluster_ID"] = kmeans.labels_
    res_df["PC1"] = np.round(pca_3d[:, 0], 3)
    res_df["PC2"] = np.round(pca_3d[:, 1], 3)
    res_df["PC3"] = np.round(pca_3d[:, 2], 3)

    # Compute Cluster Archetype Profiles
    profile_rows = []
    for k in range(n_clusters):
        c_mask = (kmeans.labels_ == k)
        c_df = df[c_mask]
        
        row = {
            "Cluster": f"Regime {k+1}",
            "Machine Count": int(np.sum(c_mask)),
            "Share (%)": round(float(np.mean(c_mask) * 100), 1),
            "Failures": int(c_df["Machine failure"].sum()) if "Machine failure" in df.columns else 0,
            "Failure Rate (%)": round(float(c_df["Machine failure"].mean() * 100), 2) if "Machine failure" in df.columns else 0.0
        }
        for f in feature_cols:
            short = SENSOR_COLS[f]["short"]
            row[f"{short} Mean"] = round(float(c_df[f].mean()), 1)
            
        profile_rows.append(row)

    profile_df = pd.DataFrame(profile_rows)
    return res_df, kmeans, profile_df, vt[:3]
