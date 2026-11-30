"""
Multi-Machine Fleet Comparison, Inspection Ranking and Maintenance Priority Queuing
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Any


def compute_fleet_risk_ranking(
    df: pd.DataFrame,
    predicted_probabilities: np.ndarray,
    stress_scores: np.ndarray
) -> pd.DataFrame:
    """
    Computes unified Composite Risk Score (0 - 100) combining:
    1. ML Model Failure Probability (50% weight)
    2. Cumulative Stress Index (30% weight)
    3. Tool Wear Depletion Ratio (20% weight)
    
    Generates actionable Maintenance Priority Queues.
    """
    res_df = df.copy()
    
    p_fail = np.asarray(predicted_probabilities)
    stress = np.asarray(stress_scores)
    wear_norm = np.clip(df["Tool wear [min]"].values / 240.0, 0.0, 1.0) * 100.0
    
    composite_risk = (
        0.50 * (p_fail * 100.0) +
        0.30 * stress +
        0.20 * wear_norm
    )
    
    res_df["Failure_Probability"] = np.round(p_fail, 4)
    res_df["Failure_Probability_Pct"] = np.round(p_fail * 100.0, 1)
    res_df["Composite_Risk_Score"] = np.round(composite_risk, 1)
    
    # Priority Queue Classification
    conditions = [
        (res_df["Composite_Risk_Score"] >= 75.0) | (res_df["Failure_Probability"] >= 0.70),
        (res_df["Composite_Risk_Score"] >= 50.0) | (res_df["Failure_Probability"] >= 0.40),
        (res_df["Composite_Risk_Score"] >= 30.0)
    ]
    priorities = [
        "Priority 1: Immediate Halt / Inspection",
        "Priority 2: Schedule Maintenance (Next Shift)",
        "Priority 3: Guarded / Continuous Monitoring"
    ]
    res_df["Inspection_Priority"] = np.select(conditions, priorities, default="Priority 4: Nominal Operation")
    
    # Rank descending by composite risk
    res_df = res_df.sort_values(by="Composite_Risk_Score", ascending=False).reset_index(drop=True)
    res_df["Risk_Rank"] = np.arange(1, len(res_df) + 1)
    
    return res_df


def extract_machine_comparison_profiles(
    ranked_df: pd.DataFrame,
    machine_indices: List[int]
) -> pd.DataFrame:
    """
    Extracts normalized multi-sensor comparative metrics for selected machines
    for radar/spider and parallel coordinates visualization.
    """
    sub_df = ranked_df.iloc[machine_indices].copy()
    return sub_df
