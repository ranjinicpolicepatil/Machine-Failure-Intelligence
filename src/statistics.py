"""
Sensor Statistical Analytics, Moments, Correlation and Outlier Detection
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
from typing import Dict, Tuple, List
from src.config import SENSOR_COLS


def compute_sensor_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes rigorous descriptive statistical moments for industrial telemetry.
    Includes Mean, Std, Median, IQR, Skewness, Kurtosis, Min, Max.
    """
    rows = []
    for col in SENSOR_COLS.keys():
        if col not in df.columns:
            continue
        vals = df[col].dropna().values
        
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        iqr = q75 - q25
        skew = float(stats.skew(vals))
        kurt = float(stats.kurtosis(vals))  # Fisher kurtosis (normal = 0)
        
        rows.append({
            "Sensor": SENSOR_COLS[col]["short"],
            "Column": col,
            "Unit": SENSOR_COLS[col]["unit"],
            "Mean": np.mean(vals),
            "Std Dev": np.std(vals, ddof=1),
            "Median": q50,
            "IQR": iqr,
            "Skewness": skew,
            "Kurtosis": kurt,
            "Min": np.min(vals),
            "Max": np.max(vals),
            "Nominal Range": f"{SENSOR_COLS[col]['nominal_range'][0]} - {SENSOR_COLS[col]['nominal_range'][1]}"
        })
        
    return pd.DataFrame(rows)


def compute_correlation_matrices(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes both Pearson (linear) and Spearman (rank-order monotonic) 
    correlation matrices for all sensor channels and failure states.
    """
    cols = list(SENSOR_COLS.keys())
    if "Machine failure" in df.columns:
        cols.append("Machine failure")
        
    sub_df = df[cols].copy()
    
    # Shorten column names for readability
    rename_dict = {col: SENSOR_COLS[col]["short"] for col in SENSOR_COLS.keys() if col in sub_df.columns}
    rename_dict["Machine failure"] = "Failure"
    sub_df = sub_df.rename(columns=rename_dict)
    
    pearson_corr = sub_df.corr(method="pearson").round(3)
    spearman_corr = sub_df.corr(method="spearman").round(3)
    
    return pearson_corr, spearman_corr


def detect_sensor_outliers(df: pd.DataFrame, method: str = "iqr", threshold: float = 1.5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Identifies anomalous sensor observations using either:
    - 'iqr': Tukey's Fences [Q1 - k*IQR, Q3 + k*IQR] (default k=1.5)
    - 'zscore': Standardized deviation |z| > threshold (default 3.0)
    
    Returns:
        (outlier_flags_df: pd.DataFrame, summary_df: pd.DataFrame)
    """
    flags = pd.DataFrame(index=df.index)
    summary_rows = []
    
    for col in SENSOR_COLS.keys():
        if col not in df.columns:
            continue
        vals = df[col].values
        
        if method == "iqr":
            q25, q75 = np.percentile(vals, [25, 75])
            iqr = q75 - q25
            lower_bound = q25 - threshold * iqr
            upper_bound = q75 + threshold * iqr
            is_outlier = (vals < lower_bound) | (vals > upper_bound)
        else:  # Z-score
            mean = np.mean(vals)
            std = np.std(vals)
            z = np.abs((vals - mean) / (std if std > 0 else 1.0))
            is_outlier = z > threshold
            lower_bound = mean - threshold * std
            upper_bound = mean + threshold * std
            
        flags[col] = is_outlier
        
        # Cross reference with failure if available
        failure_overlap = 0
        if "Machine failure" in df.columns:
            failure_overlap = int(np.sum(is_outlier & (df["Machine failure"].values == 1)))
            
        summary_rows.append({
            "Sensor": SENSOR_COLS[col]["short"],
            "Method": method.upper(),
            "Outlier Count": int(np.sum(is_outlier)),
            "Outlier Rate (%)": round(float(np.mean(is_outlier) * 100), 2),
            "Lower Bound": round(float(lower_bound), 2),
            "Upper Bound": round(float(upper_bound), 2),
            "Overlap with Failure": failure_overlap
        })
        
    flags["Any_Sensor_Outlier"] = flags.any(axis=1)
    return flags, pd.DataFrame(summary_rows)
