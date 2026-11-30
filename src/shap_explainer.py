"""
Industrial SHAP Explainability Engine: Analytical Linear SHAP and Sampling Marginal Attribution
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Any


class IndustrialShapExplainer:
    """
    Model-Agnostic and Exact Analytical SHAP Attribution Engine.
    Provides local waterfall decompositions and global summary rankings
    without external binary dependencies.
    """
    def __init__(self, model: Any, background_data: pd.DataFrame):
        self.model = model
        self.background_df = background_data
        self.background_mat = background_data.values
        self.feature_names = list(background_data.columns)
        self.background_mean = np.mean(self.background_mat, axis=0)
        
        # Base expected value E[f(x)]
        bg_probs = self.model.predict_proba(background_data)[:, 1]
        self.expected_value = float(np.mean(bg_probs))

    def explain_instance(self, instance: pd.Series, n_samples: int = 50) -> Dict[str, Any]:
        """
        Computes local SHAP values for a single machine instance x*.
        Decomposes the predicted probability into additive feature attributions:
        f(x*) = expected_value + sum(phi_i)
        """
        x_vec = instance.values
        n_features = len(x_vec)
        
        # Check if linear model with coef_
        if hasattr(self.model, "coef_"):
            coef = self.model.coef_[0]
            # Exact linear log-odds attribution: phi_j = w_j * (x_j - E[X_j])
            raw_contribs = coef * (x_vec - self.background_mean)
            # Probability scaling
            pred_prob = float(self.model.predict_proba(pd.DataFrame([x_vec], columns=self.feature_names))[0, 1])
            prob_diff = pred_prob - self.expected_value
            sum_contrib = np.sum(raw_contribs)
            if abs(sum_contrib) > 1e-6:
                shap_values = raw_contribs * (prob_diff / sum_contrib)
            else:
                shap_values = raw_contribs
        else:
            # Model-agnostic marginal attribution
            # Subsample background
            rng = np.random.RandomState(42)
            bg_sub = self.background_mat[rng.choice(len(self.background_mat), size=min(n_samples, len(self.background_mat)), replace=False)]
            
            shap_values = np.zeros(n_features)
            pred_prob = float(self.model.predict_proba(pd.DataFrame([x_vec], columns=self.feature_names))[0, 1])
            
            for j in range(n_features):
                # Replace feature j in background with instance value x*[j]
                bg_modified = bg_sub.copy()
                bg_modified[:, j] = x_vec[j]
                
                df_mod = pd.DataFrame(bg_modified, columns=self.feature_names)
                mod_probs = self.model.predict_proba(df_mod)[:, 1]
                
                # Marginal effect of setting feature j to x*[j]
                df_bg = pd.DataFrame(bg_sub, columns=self.feature_names)
                base_probs = self.model.predict_proba(df_bg)[:, 1]
                
                shap_values[j] = np.mean(mod_probs - base_probs)
                
            # Normalize to sum exactly to (pred_prob - expected_value)
            total_shap = np.sum(shap_values)
            delta = pred_prob - self.expected_value
            if abs(total_shap) > 1e-6:
                shap_values = shap_values * (delta / total_shap)

        attribution_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Feature Value": x_vec,
            "SHAP Attribution": np.round(shap_values, 4),
            "Absolute Impact": np.round(np.abs(shap_values), 4)
        }).sort_values(by="Absolute Impact", ascending=False).reset_index(drop=True)

        return {
            "predicted_probability": round(pred_prob, 4),
            "expected_value": round(self.expected_value, 4),
            "attributions": attribution_df,
            "shap_array": shap_values
        }

    def explain_global(self, sample_size: int = 200) -> pd.DataFrame:
        """
        Computes fleet-wide Mean Absolute SHAP values to rank global feature importance.
        """
        n_rows = len(self.background_mat)
        rng = np.random.RandomState(42)
        sample_indices = rng.choice(n_rows, size=min(sample_size, n_rows), replace=False)
        
        all_shaps = []
        for idx in sample_indices:
            row = self.background_df.iloc[idx]
            res = self.explain_instance(row, n_samples=30)
            all_shaps.append(res["shap_array"])
            
        all_shaps = np.array(all_shaps)
        mean_abs_shap = np.mean(np.abs(all_shaps), axis=0)
        
        global_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Mean |SHAP Value| (Impact on Probability)": np.round(mean_abs_shap, 4)
        }).sort_values(by="Mean |SHAP Value| (Impact on Probability)", ascending=False).reset_index(drop=True)
        
        return global_df
