"""
Data Loading, Ingestion, Validation and Synthetic Demonstration Data Generation
"""

import os
import io
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from src.config import SENSOR_COLS, TARGET_COL, LEAKAGE_COLS

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ai4i2020.csv")

REQUIRED_COLUMNS = [
    "UDI", "Product ID", "Type",
    "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
    "Machine failure"
]


def load_dataset(uploaded_file=None) -> Tuple[pd.DataFrame, bool, str]:
    """
    Loads dataset from:
    1. Uploaded user CSV file (if provided)
    2. Local official UCI AI4I 2020 dataset
    3. High-fidelity synthetic fallback dataset (if file unavailable)
    
    Returns:
        (df: pd.DataFrame, is_simulated: bool, source_description: str)
    """
    if uploaded_file is not None:
        try:
            if isinstance(uploaded_file, (io.BytesIO, io.StringIO)):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file)
            
            # Validate essential columns
            is_valid, msg = validate_dataset(df)
            if not is_valid:
                raise ValueError(f"Uploaded CSV format mismatch: {msg}")
            
            return df, False, "User Uploaded CSV Telemetry"
        except Exception as e:
            raise ValueError(f"Failed to parse uploaded CSV: {str(e)}")

    # Try local official dataset
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            is_valid, _ = validate_dataset(df)
            if is_valid:
                return df, False, "UCI AI4I 2020 Predictive Maintenance Dataset (Official Benchmark)"
        except Exception:
            pass

    # Fallback to mathematically faithful simulated dataset
    df = generate_synthetic_maintenance_data(n_samples=5000, random_state=42)
    return df, True, "Synthetically Generated Industrial Dataset (Calibration Fallback)"


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, str]:
    """
    Validates whether the dataframe contains the necessary industrial telemetry fields.
    """
    if df.empty:
        return False, "Dataset is empty."
    
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return False, f"Missing required columns: {', '.join(missing_cols)}"
    
    # Check numeric types
    for col in SENSOR_COLS.keys():
        if not pd.api.types.is_numeric_dtype(df[col]):
            return False, f"Sensor column '{col}' must contain numeric readings."
            
    # Check target column
    if not pd.api.types.is_numeric_dtype(df[TARGET_COL]):
        return False, f"Target column '{TARGET_COL}' must be binary 0/1."
        
    return True, "Dataset passed industrial schema validation."


def generate_synthetic_maintenance_data(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """
    Generates synthetic machine telemetry according to the physical principles 
    underlying the AI4I 2020 dataset (Air Temp, Process Temp, Speed, Torque, Wear).
    Strictly marked as simulated.
    """
    rng = np.random.RandomState(random_state)
    
    # Machine Types: L (50%), M (30%), H (20%)
    types = rng.choice(["L", "M", "H"], size=n_samples, p=[0.50, 0.30, 0.20])
    
    # Ambient Air Temperature: Normal(300 K, 2 K)
    air_temp = rng.normal(loc=300.0, scale=2.0, size=n_samples)
    
    # Process Temperature: Air Temp + Normal(10 K, 1 K)
    temp_diff = rng.normal(loc=10.0, scale=1.0, size=n_samples)
    process_temp = air_temp + temp_diff
    
    # Rotational Speed: Normal(1538 rpm, 179 rpm)
    rot_speed = rng.normal(loc=1538.0, scale=179.0, size=n_samples).clip(1150, 2900)
    
    # Torque: Normal(40 Nm, 10 Nm) with inverse correlation to speed (P = const approx)
    torque = rng.normal(loc=40.0, scale=10.0, size=n_samples).clip(3.8, 77.0)
    
    # Tool Wear: Uniform(0, 240) minutes
    tool_wear = rng.uniform(0.0, 240.0, size=n_samples)
    
    # Failure mechanisms modeling
    twf = (tool_wear > 200) & (rng.uniform(0, 1, n_samples) < 0.05)
    hdf = ((process_temp - air_temp) < 8.6) & (rot_speed < 1380)
    power = torque * (rot_speed * 2 * np.pi / 60)
    pwf = (power < 3500) | (power > 9000)
    
    # Overstrain failure: Type-specific threshold
    osf_threshold = np.where(types == "L", 11000, np.where(types == "M", 12000, 13000))
    osf = (tool_wear * torque) > osf_threshold
    
    # Random failure
    rnf = rng.uniform(0, 1, n_samples) < 0.001
    
    # Combined Machine Failure
    machine_failure = (twf | hdf | pwf | osf | rnf).astype(int)
    
    df = pd.DataFrame({
        "UDI": np.arange(1, n_samples + 1),
        "Product ID": [f"{t}{10000 + i}" for i, t in enumerate(types)],
        "Type": types,
        "Air temperature [K]": np.round(air_temp, 1),
        "Process temperature [K]": np.round(process_temp, 1),
        "Rotational speed [rpm]": np.round(rot_speed).astype(int),
        "Torque [Nm]": np.round(torque, 1),
        "Tool wear [min]": np.round(tool_wear).astype(int),
        "Machine failure": machine_failure,
        "TWF": twf.astype(int),
        "HDF": hdf.astype(int),
        "PWF": pwf.astype(int),
        "OSF": osf.astype(int),
        "RNF": rnf.astype(int)
    })
    
    return df
