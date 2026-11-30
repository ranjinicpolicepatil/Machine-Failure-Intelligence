"""
Statistical Change-Point Detection: Two-Sided CUSUM Control Charts and Rolling Divergence
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Any


def detect_cusum_change_points(
    series: np.ndarray,
    drift_k: float = 0.5,
    threshold_h: float = 4.5
) -> Dict[str, Any]:
    """
    Two-Sided Cumulative Sum (CUSUM) quality control change-point algorithm.
    
    Formulation:
    - S_i^+ = max(0, S_{i-1}^+ + (z_i - k))  [Detects positive upward shift]
    - S_i^- = max(0, S_{i-1}^- - (z_i + k))  [Detects negative downward shift]
    
    A change point is declared when S_i^+ > h or S_i^- > h.
    """
    n = len(series)
    if n < 5:
        return {"change_indices": [], "s_pos": np.zeros(n), "s_neg": np.zeros(n)}
        
    # Baseline mean and standard deviation from initial stable phase
    init_window = min(150, max(30, n // 5))
    mu0 = np.mean(series[:init_window])
    sigma0 = np.std(series[:init_window], ddof=1)
    sigma0 = max(1e-6, sigma0)
    
    # Standardize series
    z = (series - mu0) / sigma0
    
    s_pos = np.zeros(n)
    s_neg = np.zeros(n)
    change_indices = []
    
    for i in range(1, n):
        s_pos[i] = max(0.0, s_pos[i - 1] + (z[i] - drift_k))
        s_neg[i] = max(0.0, s_neg[i - 1] - (z[i] + drift_k))
        
        if s_pos[i] > threshold_h:
            change_indices.append(i)
            # Reset after detection to allow subsequent detections
            s_pos[i] = 0.0
        elif s_neg[i] > threshold_h:
            change_indices.append(i)
            s_neg[i] = 0.0
            
    return {
        "change_indices": sorted(list(set(change_indices))),
        "s_pos": s_pos,
        "s_neg": s_neg,
        "baseline_mean": round(float(mu0), 2),
        "baseline_std": round(float(sigma0), 2),
        "drift_k": drift_k,
        "threshold_h": threshold_h
    }


def detect_rolling_divergence(
    series: np.ndarray,
    window_size: int = 30,
    z_threshold: float = 2.8
) -> Dict[str, Any]:
    """
    Rolling window statistical divergence detector.
    Computes rolling mean and standard deviation to identify localized structural deviations.
    """
    s_series = pd.Series(series)
    rolling_mean = s_series.rolling(window=window_size, min_periods=5).mean().fillna(s_series.iloc[0])
    rolling_std = s_series.rolling(window=window_size, min_periods=5).std().fillna(1.0)
    rolling_std = np.where(rolling_std == 0, 1.0, rolling_std)
    
    z_scores = np.abs((series - rolling_mean) / rolling_std)
    divergence_indices = np.where(z_scores > z_threshold)[0]
    
    return {
        "divergence_indices": divergence_indices.tolist(),
        "rolling_mean": rolling_mean.values,
        "upper_bound": (rolling_mean + z_threshold * rolling_std).values,
        "lower_bound": (rolling_mean - z_threshold * rolling_std).values,
        "z_scores": z_scores.values
    }
