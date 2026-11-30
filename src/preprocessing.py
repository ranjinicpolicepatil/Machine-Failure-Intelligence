"""
Industrial Telemetry Preprocessing and Leakage-Free Feature Engineering
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from src.config import TARGET_COL, LEAKAGE_COLS, METADATA_COLS, BASE_NUMERIC_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies domain-specific physics feature transformations while strictly
    avoiding any future or label leakage.
    """
    df_feat = df.copy()
    
    # 1. Thermal Dissipation Differential (Process Temp - Air Temp)
    # Physically governing heat dissipation capacity
    df_feat["Temp_Diff_K"] = np.round(
        df_feat["Process temperature [K]"] - df_feat["Air temperature [K]"], 2
    )
    
    # 2. Electrical Mechanical Power in Kilowatts
    # Power = Torque (Nm) * Angular Velocity (rad/s)
    # Angular Velocity = rpm * (2 * pi / 60)
    angular_velocity = df_feat["Rotational speed [rpm]"] * (2 * np.pi / 60.0)
    df_feat["Power_kW"] = np.round((df_feat["Torque [Nm]"] * angular_velocity) / 1000.0, 3)
    
    # 3. Tool Overstrain Index (Torque * Tool Wear interaction)
    # Reflects the cumulative mechanical shear force on a worn cutting edge
    df_feat["Torque_Wear_Interaction"] = np.round(
        (df_feat["Torque [Nm]"] * df_feat["Tool wear [min]"]) / 100.0, 2
    )
    
    # 4. Type Ordinal Encoding (L: 0, M: 1, H: 2)
    type_map = {"L": 0, "M": 1, "H": 2}
    if "Type" in df_feat.columns:
        df_feat["Type_Encoded"] = df_feat["Type"].map(type_map).fillna(0).astype(int)
    else:
        df_feat["Type_Encoded"] = 0
        
    return df_feat


def get_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Extracts the feature matrix X and target y.
    STRICT COMPLIANCE: Eliminates all failure mode flags (TWF, HDF, PWF, OSF, RNF)
    and non-predictive identifiers to guarantee ZERO target leakage.
    """
    df_eng = engineer_features(df)
    
    # Identify non-feature columns
    forbidden_cols = set(LEAKAGE_COLS + METADATA_COLS + [TARGET_COL, "Type"])
    
    feature_cols = [c for c in df_eng.columns if c not in forbidden_cols]
    
    X = df_eng[feature_cols].copy()
    y = df_eng[TARGET_COL].copy().astype(int)
    
    return X, y, feature_cols


def stratified_train_test_split(
    X: pd.DataFrame, 
    y: pd.Series, 
    test_size: float = 0.20, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Performs stratified split ensuring minority failure class proportions
    are identically preserved in train and test splits.
    """
    rng = np.random.RandomState(random_state)
    
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]
    
    rng.shuffle(idx_0)
    rng.shuffle(idx_1)
    
    n_test_0 = int(len(idx_0) * test_size)
    n_test_1 = int(len(idx_1) * test_size)
    
    test_idx = np.concatenate([idx_0[:n_test_0], idx_1[:n_test_1]])
    train_idx = np.concatenate([idx_0[n_test_0:], idx_1[n_test_1:]])
    
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    
    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    
    return X_train, X_test, y_train, y_test


class RobustScaler:
    """
    Pure-vectorized feature standardizer: z = (x - mu) / sigma
    Supports fit, transform, inverse_transform without external C-extensions.
    """
    def __init__(self):
        self.mean_ = None
        self.scale_ = None
        self.feature_names_ = None

    def fit(self, X: pd.DataFrame):
        self.feature_names_ = list(X.columns)
        self.mean_ = np.mean(X.values, axis=0)
        std = np.std(X.values, axis=0)
        # Avoid division by zero
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        vals = (X.values - self.mean_) / self.scale_
        return pd.DataFrame(vals, columns=self.feature_names_)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)
