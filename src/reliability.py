"""
Industrial Reliability Engineering: Weibull Survival Modeling, Hazard Rate, and Lifetime Analysis
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.special as special
from typing import Dict, Tuple, Any


def fit_weibull_reliability(
    tool_wear_data: np.ndarray,
    failure_mask: np.ndarray = None
) -> Dict[str, Any]:
    """
    Fits 2-Parameter Weibull Reliability model W(beta, eta) to operational wear or cycle data.
    
    Mathematical Formulation:
    - Reliability Function: R(t) = exp(-(t / eta)^beta)
    - Cumulative Failure Probability: F(t) = 1 - R(t)
    - Instantaneous Hazard Rate: lambda(t) = (beta / eta) * (t / eta)^(beta - 1)
    - Mean Time to Failure (MTTF): eta * Gamma(1 + 1 / beta)
    - B10 Life: eta * (-ln(0.90))^(1 / beta)
    - B50 Life (Median): eta * (ln(2))^(1 / beta)
    """
    # Use observations with positive wear
    valid = tool_wear_data > 0
    t_data = tool_wear_data[valid].astype(float)
    
    if failure_mask is not None:
        f_mask = failure_mask[valid]
        # If failure instances are isolated, use failed items for wear-out analysis
        if np.sum(f_mask) > 10:
            t_data = t_data[f_mask == 1]
            
    # MLE estimation of shape (beta) and scale (eta)
    beta, loc, eta = stats.weibull_min.fit(t_data, floc=0)
    beta = float(beta)
    eta = float(eta)
    
    # MTTF calculation via Gamma function
    mttf = eta * special.gamma(1.0 + (1.0 / beta))
    
    # B10 and B50 metrics
    b10_life = eta * ((-np.log(0.90)) ** (1.0 / beta))
    b50_life = eta * ((np.log(2.0)) ** (1.0 / beta))
    
    # Interpretation of shape parameter beta
    if beta < 0.95:
        phase = "Infant Mortality Phase (Decreasing Hazard Rate)"
        phase_desc = "Failures are dominated by manufacturing defects, material flaws, or initial assembly tolerances."
    elif 0.95 <= beta <= 1.05:
        phase = "Useful Life Phase (Constant Hazard Rate / Exponential)"
        phase_desc = "Failures occur randomly due to stochastic external operating shocks, independent of component age."
    else:
        phase = "Wear-Out Phase (Increasing Hazard Rate)"
        phase_desc = "Failures are driven by progressive metallurgical wear, friction, fatigue degradation, and aging."
        
    return {
        "beta": round(beta, 3),
        "eta": round(eta, 2),
        "mttf": round(mttf, 2),
        "b10_life": round(b10_life, 2),
        "b50_life": round(b50_life, 2),
        "phase": phase,
        "phase_desc": phase_desc,
        "sample_count": len(t_data)
    }


def compute_reliability_curves(
    beta: float,
    eta: float,
    t_max: float = 300.0,
    n_points: int = 200
) -> pd.DataFrame:
    """
    Evaluates R(t), F(t), and Hazard Rate lambda(t) over an operational timeline [0, t_max].
    """
    t = np.linspace(1e-3, t_max, n_points)
    
    # Reliability R(t)
    r_t = np.exp(-((t / eta) ** beta))
    
    # Failure Probability F(t)
    f_t = 1.0 - r_t
    
    # Hazard Rate lambda(t) in failures per unit time
    # Avoid numerical overflow at t=0 if beta < 1
    hazard = (beta / eta) * ((t / eta) ** (beta - 1.0))
    hazard_capped = np.clip(hazard, 0.0, 1.0)
    
    return pd.DataFrame({
        "Operating Time [min]": np.round(t, 2),
        "Reliability R(t)": np.round(r_t, 4),
        "Failure Probability F(t)": np.round(f_t, 4),
        "Hazard Rate λ(t) [min⁻¹]": np.round(hazard, 6),
        "Hazard Rate Scaled": np.round(hazard_capped, 4)
    })


RELIABILITY_VS_CLASSIFICATION_ADVISORY = """
**CRITICAL RELIABILITY ARCHITECTURE NOTE:**
*Separation of Lifetime Survival Analysis from AI4I Machine Classification:*

1. **Nature of the AI4I 2020 Dataset**: 
   The UCI AI4I 2020 dataset represents a synthetic cross-sectional snapshot of 10,000 independent cutting tool operations. It does **not** trace individual machines sequentially from installation ($t=0$) through continuous run-to-failure degradation.
2. **Censoring & Cohort Tracking**:
   Rigorous reliability estimation assumes right-censored or interval-censored longitudinal cohorts. Applying Weibull modeling directly to operational wear minutes across distinct batches serves as an **operational proxy** for tool life rather than an exhaustive machine chassis endurance test.
3. **Engineering Distinction**:
   - **Machine Classification (Module 7)**: Solves the instantaneous problem *"Is this machine in a failure state right now based on its current multivariable telemetry vector?"*
   - **Reliability Survival Analysis (Module 8)**: Solves the probabilistic lifetime problem *"What is the probability that a cutting tool survives beyond $t$ minutes of accumulated wear, and what is the expected replacement interval $B_{10}$?"*
"""
