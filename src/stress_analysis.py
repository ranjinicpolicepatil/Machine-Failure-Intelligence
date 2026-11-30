"""
Cumulative Industrial Stress Index and Multi-Factor Stress Vector Analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def calculate_cumulative_stress(
    df: pd.DataFrame,
    weight_thermal: float = 0.25,
    weight_torque: float = 0.35,
    weight_speed: float = 0.15,
    weight_wear: float = 0.25
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Computes an engineering-grounded Cumulative Stress Index (0 - 100)
    for each machine observation.
    
    Sub-Stress Indices (Normalized [0, 1]):
    1. Thermal Stress: Function of reduced heat dissipation capacity (Delta T < 8.6 K)
       and absolute process temperature elevation.
    2. Mechanical Torque Stress: Ratio of applied torque to rated continuous threshold (75 Nm).
    3. Kinematic Speed Stress: Deviation from optimal harmonic speed range (1500 rpm).
    4. Tool Wear Stress: Proportion of cutting tool life consumed towards the 240-min wear limit.
    """
    # Normalize weights so they strictly sum to 1.0
    total_w = weight_thermal + weight_torque + weight_speed + weight_wear
    if total_w <= 0:
        total_w = 1.0
        w_th, w_tq, w_sp, w_wr = 0.25, 0.35, 0.15, 0.25
    else:
        w_th = weight_thermal / total_w
        w_tq = weight_torque / total_w
        w_sp = weight_speed / total_w
        w_wr = weight_wear / total_w
        
    weights_norm = {
        "Thermal": round(w_th, 3),
        "Torque": round(w_tq, 3),
        "Speed": round(w_sp, 3),
        "Wear": round(w_wr, 3)
    }
    
    # 1. Thermal Stress [0, 1]
    # AI4I Heat Dissipation Failure occurs when Delta T < 8.6 K.
    delta_t = df["Process temperature [K]"] - df["Air temperature [K]"]
    # Inverted: lower Delta T means worse dissipation -> higher stress
    # Normal Delta T is ~10-12 K. Stress rises as Delta T drops below 10 K.
    thermal_stress = np.clip((12.5 - delta_t) / 5.0, 0.0, 1.0)
    
    # 2. Torque Stress [0, 1]
    # AI4I torque spans ~4 to 76.6 Nm. Extreme stress above 60 Nm.
    torque_stress = np.clip((df["Torque [Nm]"] - 15.0) / (70.0 - 15.0), 0.0, 1.0)
    
    # 3. Kinematic Speed Stress [0, 1]
    # AI4I speed spans 1168 to 2886 rpm. Low speed + high torque = stall; very high speed = thermal runaway.
    speed_dev = np.abs(df["Rotational speed [rpm]"] - 1500.0)
    speed_stress = np.clip(speed_dev / 800.0, 0.0, 1.0)
    
    # 4. Tool Wear Stress [0, 1]
    # Tool wear ranges 0 to 253 min. Wear failure threshold is 200 - 240 min.
    wear_stress = np.clip(df["Tool wear [min]"] / 240.0, 0.0, 1.0)
    
    # Combined Composite Stress Index (Scaled 0 - 100)
    composite_stress = (
        w_th * thermal_stress +
        w_tq * torque_stress +
        w_sp * speed_stress +
        w_wr * wear_stress
    ) * 100.0
    
    res_df = df.copy()
    res_df["Thermal_Stress_Sub"] = np.round(thermal_stress * 100, 1)
    res_df["Torque_Stress_Sub"] = np.round(torque_stress * 100, 1)
    res_df["Speed_Stress_Sub"] = np.round(speed_stress * 100, 1)
    res_df["Wear_Stress_Sub"] = np.round(wear_stress * 100, 1)
    res_df["Cumulative_Stress_Index"] = np.round(composite_stress, 1)
    
    # Industrial Condition Status
    conditions = [
        (res_df["Cumulative_Stress_Index"] >= 70.0),
        (res_df["Cumulative_Stress_Index"] >= 45.0)
    ]
    labels = ["Critical Stress", "Elevated Stress"]
    res_df["Stress_Category"] = np.select(conditions, labels, default="Nominal")
    
    return res_df, weights_norm
