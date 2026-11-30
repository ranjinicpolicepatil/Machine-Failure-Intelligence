"""
Machine Stress-Test Simulator and Digital Twin Scenario Modeling
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List
from src.preprocessing import engineer_features


# Canonical Industrial Operating Scenarios
PRESET_SCENARIOS = {
    "Nominal Baseline (Healthy Operation)": {
        "Type": "M",
        "Air temperature [K]": 298.5,
        "Process temperature [K]": 309.2,
        "Rotational speed [rpm]": 1520,
        "Torque [Nm]": 38.0,
        "Tool wear [min]": 45,
        "description": "Standard machining operation with balanced torque, nominal cooling, and fresh cutting tool."
    },
    "Heat Wave / Inadequate Coolant (HDF Risk)": {
        "Type": "L",
        "Air temperature [K]": 304.5,
        "Process temperature [K]": 312.0,
        "Rotational speed [rpm]": 1320,
        "Torque [Nm]": 48.0,
        "Tool wear [min]": 110,
        "description": "Elevated ambient air temperature combined with restricted coolant flow (Delta T = 7.5 K < 8.6 K) at sub-1380 rpm."
    },
    "High-Torque Heavy Overstrain (OSF Risk)": {
        "Type": "L",
        "Air temperature [K]": 299.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1240,
        "Torque [Nm]": 68.5,
        "Tool wear [min]": 215,
        "description": "Excessive workpiece resistance and motor torque combined with severe tool degradation (Torque * Wear > 11,000)."
    },
    "Power Fluctuation Anomaly (PWF Risk)": {
        "Type": "H",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.5,
        "Rotational speed [rpm]": 2650,
        "Torque [Nm]": 39.0,
        "Tool wear [min]": 75,
        "description": "High spindle RPM combined with moderate torque driving mechanical power above rated limit (Power > 9.0 kW)."
    },
    "Worn Tool Fatigue (TWF Risk)": {
        "Type": "M",
        "Air temperature [K]": 298.2,
        "Process temperature [K]": 308.8,
        "Rotational speed [rpm]": 1600,
        "Torque [Nm]": 34.0,
        "Tool wear [min]": 235,
        "description": "Tool wear exceeding 230 minutes approaching end-of-life catastrophic fracture limit."
    }
}


def simulate_machine_operating_point(
    sensor_inputs: Dict[str, Any],
    trained_model: Any,
    feature_columns: List[str]
) -> Dict[str, Any]:
    """
    Simulates machine response, physical failure thresholds, and ML failure probability.
    
    STRICT COMPLIANCE: Clearly marks all generated responses as SIMULATED.
    """
    input_df = pd.DataFrame([sensor_inputs])
    
    # Feature engineering for ML model
    df_eng = engineer_features(input_df)
    
    # Align features exactly with trained model schema
    X_sim = df_eng[feature_columns].copy()
    
    # ML Estimated Failure Probability
    probs = trained_model.predict_proba(X_sim)[0]
    p_fail = float(probs[1])
    
    # Physics-Based Failure Mechanism Audit (Exact UCI AI4I Criterion)
    air_t = float(sensor_inputs["Air temperature [K]"])
    proc_t = float(sensor_inputs["Process temperature [K]"])
    rpm = float(sensor_inputs["Rotational speed [rpm]"])
    torque = float(sensor_inputs["Torque [Nm]"])
    wear = float(sensor_inputs["Tool wear [min]"])
    m_type = str(sensor_inputs["Type"])
    
    delta_t = round(proc_t - air_t, 2)
    power_w = round(torque * (rpm * 2.0 * np.pi / 60.0), 1)
    power_kw = round(power_w / 1000.0, 2)
    wear_torque_prod = round(wear * torque, 1)
    
    # Check physical criteria
    hdf_triggered = bool((delta_t < 8.6) and (rpm < 1380))
    pwf_triggered = bool((power_w < 3500) or (power_w > 9000))
    
    osf_limit = 11000 if m_type == "L" else (12000 if m_type == "M" else 13000)
    osf_triggered = bool(wear_torque_prod > osf_limit)
    twf_triggered = bool(wear >= 200)
    
    triggered_modes = []
    if hdf_triggered:
        triggered_modes.append(f"Heat Dissipation Failure (ΔT={delta_t}K < 8.6K & RPM={rpm}<1380)")
    if pwf_triggered:
        triggered_modes.append(f"Power Anomaly Failure (Power={power_w}W outside [3500, 9000]W)")
    if osf_triggered:
        triggered_modes.append(f"Overstrain Failure (Torque×Wear={wear_torque_prod} > {osf_limit})")
    if twf_triggered:
        triggered_modes.append(f"Tool Wear Danger (Accumulated wear={wear} min >= 200 min)")
        
    # Stress rating
    if p_fail >= 0.65 or len(triggered_modes) > 0:
        risk_rating = "CRITICAL RISK (IMMINENT FAILURE)"
        risk_color = "#EF4444"
    elif p_fail >= 0.30:
        risk_rating = "ELEVATED RISK (MAINTENANCE REQUIRED)"
        risk_color = "#F59E0B"
    else:
        risk_rating = "NOMINAL OPERATIONAL CONDITION"
        risk_color = "#10B981"
        
    return {
        "is_simulated": True,
        "simulation_disclaimer": "SYNTHETIC STRESS-TEST SCENARIO (NOT EMPIRICAL FACTORY TELEMETRY)",
        "failure_probability": round(p_fail, 4),
        "failure_probability_pct": round(p_fail * 100, 1),
        "risk_rating": risk_rating,
        "risk_color": risk_color,
        "delta_t": delta_t,
        "power_kw": power_kw,
        "wear_torque_product": wear_torque_prod,
        "osf_limit": osf_limit,
        "triggered_physics_modes": triggered_modes,
        "engineered_row": df_eng.iloc[0].to_dict()
    }
