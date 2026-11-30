"""
Pre-Failure Behaviour Timeline and Observational Event Window Analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from src.config import SENSOR_COLS


def extract_pre_failure_windows(
    df: pd.DataFrame,
    window_size: int = 10,
    failure_mode: str = "ALL"
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Extracts telemetry trajectories in a temporal / index window [-k, +k]
    centered at recorded machine failure events.
    
    Parameters:
        df: Telemetry dataframe
        window_size: Number of steps before and after failure (k)
        failure_mode: 'ALL', 'TWF', 'HDF', 'PWF', or 'OSF'
        
    Returns:
        (window_data_df: pd.DataFrame, sensor_drifts: Dict[str, pd.DataFrame])
    """
    if "Machine failure" not in df.columns:
        raise ValueError("Dataframe must contain 'Machine failure' column.")
        
    # Identify failure event indices
    if failure_mode != "ALL" and failure_mode in df.columns:
        failure_indices = df[df[failure_mode] == 1].index.values
    else:
        failure_indices = df[df["Machine failure"] == 1].index.values
        
    if len(failure_indices) == 0:
        return pd.DataFrame(), {}
        
    n_rows = len(df)
    window_records = []
    
    # Process each failure event
    for event_id, f_idx in enumerate(failure_indices):
        start_idx = max(0, f_idx - window_size)
        end_idx = min(n_rows - 1, f_idx + window_size)
        
        slice_df = df.iloc[start_idx:end_idx + 1].copy()
        slice_df["Event_ID"] = event_id + 1
        slice_df["Center_Index"] = f_idx
        slice_df["Relative_Step"] = slice_df.index - f_idx
        
        window_records.append(slice_df)
        
    if not window_records:
        return pd.DataFrame(), {}
        
    all_windows_df = pd.concat(window_records, ignore_index=True)
    
    # Calculate average trajectory and standard error per relative step
    sensor_drifts = {}
    for col in SENSOR_COLS.keys():
        if col in all_windows_df.columns:
            grouped = all_windows_df.groupby("Relative_Step")[col].agg(
                mean="mean",
                std="std",
                median="median",
                count="count"
            ).reset_index()
            # Standard error of the mean
            grouped["sem"] = grouped["std"] / np.sqrt(np.maximum(1, grouped["count"]))
            sensor_drifts[col] = grouped
            
    return all_windows_df, sensor_drifts


CAUSATION_METHODOLOGY_NOTE = """
**INDUSTRIAL CAUSALITY vs STATISTICAL ASSOCIATION AUDIT:**
The sensor drifts and trajectory changes identified in this window analysis represent **historical observational associations**, not proven laboratory causal mechanisms. 
In complex industrial machinery:
1. **Unobserved Confounders**: Variations in cutting fluid viscosity, workpiece metallurgical hardness, and ambient humidity simultaneously affect both motor drive torque and tool wear rate.
2. **Reverse / Bidirectional Dynamics**: A degrading bearing can cause micro-vibrations that heat the spindle, while thermal expansion simultaneously alters mechanical clearances and amplifies torque.
3. **Observational Censoring**: In operational logs, machine operators may intervene, adjust feed rates, or halt the machine upon hearing chatter, truncating the natural physical trajectory.
*Conclusion*: These timeline deviations are powerful early-warning statistical features for predictive maintenance, but prescriptive engineering redesigns require physics-based finite element analysis (FEA) and controlled split-testing.
"""
