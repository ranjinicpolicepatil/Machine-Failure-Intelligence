"""
Statistical Distribution Laboratory: MLE Estimation, PDF/CDF Curves, Goodness-of-Fit and Information Criteria
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
from typing import Dict, Tuple, Any, List


def fit_normal_distribution(data: np.ndarray) -> Dict[str, Any]:
    """
    Fits Normal distribution via Maximum Likelihood Estimation:
    mu = sample mean, sigma = sample standard deviation
    """
    n = len(data)
    mu, sigma = float(np.mean(data)), float(np.std(data, ddof=1))
    sigma = max(1e-6, sigma)
    
    # Log-Likelihood
    log_lik = float(np.sum(stats.norm.logpdf(data, loc=mu, scale=sigma)))
    k = 2  # parameters: mu, sigma
    aic = 2 * k - 2 * log_lik
    bic = k * np.log(n) - 2 * log_lik
    
    # Kolmogorov-Smirnov test via callable CDF
    ks_res = stats.kstest(data, lambda x: stats.norm.cdf(x, loc=mu, scale=sigma))
    
    return {
        "distribution": "Normal",
        "parameters": {"Mean (μ)": round(mu, 3), "Std Dev (σ)": round(sigma, 3)},
        "param_str": f"μ = {mu:.2f}, σ = {sigma:.2f}",
        "k_params": k,
        "log_likelihood": round(log_lik, 2),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "ks_stat": round(float(ks_res.statistic), 4),
        "ks_pvalue": round(float(ks_res.pvalue), 4),
        "pdf_func": lambda x: stats.norm.pdf(x, loc=mu, scale=sigma),
        "cdf_func": lambda x: stats.norm.cdf(x, loc=mu, scale=sigma)
    }


def fit_weibull_distribution(data: np.ndarray) -> Dict[str, Any]:
    """
    Fits 2-Parameter Weibull distribution W(beta, eta) via MLE.
    Data shifted if non-positive to ensure support x > 0.
    """
    shift = 0.0
    min_val = np.min(data)
    if min_val <= 0:
        shift = abs(min_val) + 0.01
    
    data_pos = data + shift
    n = len(data_pos)
    
    # Scipy weibull_min: c is shape (beta), scale is scale (eta), floc=0 fixes location
    shape_beta, loc, scale_eta = stats.weibull_min.fit(data_pos, floc=0)
    
    log_lik = float(np.sum(stats.weibull_min.logpdf(data_pos, shape_beta, loc=0, scale=scale_eta)))
    k = 2
    aic = 2 * k - 2 * log_lik
    bic = k * np.log(n) - 2 * log_lik
    
    ks_res = stats.kstest(data_pos, lambda x: stats.weibull_min.cdf(x, shape_beta, loc=0, scale=scale_eta))
    
    return {
        "distribution": "2-Parameter Weibull",
        "parameters": {"Shape (β)": round(shape_beta, 3), "Scale (η)": round(scale_eta, 3), "Shift": round(shift, 2)},
        "param_str": f"β (Shape) = {shape_beta:.3f}, η (Scale) = {scale_eta:.2f}" + (f" (shifted +{shift:.1f})" if shift > 0 else ""),
        "k_params": k,
        "log_likelihood": round(log_lik, 2),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "ks_stat": round(float(ks_res.statistic), 4),
        "ks_pvalue": round(float(ks_res.pvalue), 4),
        "pdf_func": lambda x: stats.weibull_min.pdf(x + shift, shape_beta, loc=0, scale=scale_eta),
        "cdf_func": lambda x: stats.weibull_min.cdf(x + shift, shape_beta, loc=0, scale=scale_eta)
    }


def fit_exponential_distribution(data: np.ndarray) -> Dict[str, Any]:
    """
    Fits 1-Parameter Exponential distribution via MLE:
    rate lambda = 1 / mean, scale = mean.
    """
    shift = 0.0
    min_val = np.min(data)
    if min_val <= 0:
        shift = abs(min_val) + 0.01
        
    data_pos = data + shift
    n = len(data_pos)
    
    # Fix loc=0 for standard 1-parameter exponential
    _, scale_theta = stats.expon.fit(data_pos, floc=0)
    rate_lambda = 1.0 / max(1e-6, scale_theta)
    
    log_lik = float(np.sum(stats.expon.logpdf(data_pos, loc=0, scale=scale_theta)))
    k = 1
    aic = 2 * k - 2 * log_lik
    bic = k * np.log(n) - 2 * log_lik
    
    ks_res = stats.kstest(data_pos, lambda x: stats.expon.cdf(x, loc=0, scale=scale_theta))
    
    return {
        "distribution": "Exponential",
        "parameters": {"Rate (λ)": round(rate_lambda, 5), "Mean (θ)": round(scale_theta, 3), "Shift": round(shift, 2)},
        "param_str": f"λ = {rate_lambda:.4f}, Mean (1/λ) = {scale_theta:.2f}" + (f" (shifted +{shift:.1f})" if shift > 0 else ""),
        "k_params": k,
        "log_likelihood": round(log_lik, 2),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "ks_stat": round(float(ks_res.statistic), 4),
        "ks_pvalue": round(float(ks_res.pvalue), 4),
        "pdf_func": lambda x: stats.expon.pdf(x + shift, loc=0, scale=scale_theta),
        "cdf_func": lambda x: stats.expon.cdf(x + shift, loc=0, scale=scale_theta)
    }


def fit_poisson_distribution(data: np.ndarray) -> Dict[str, Any]:
    """
    Fits discrete Poisson distribution on discretized count data (e.g., rounded tool wear).
    lambda = sample mean of count observations.
    """
    # Round to non-negative integers for Poisson support
    data_int = np.maximum(0, np.round(data)).astype(int)
    n = len(data_int)
    lam = float(np.mean(data_int))
    lam = max(1e-4, lam)
    
    log_lik = float(np.sum(stats.poisson.logpmf(data_int, mu=lam)))
    k = 1
    aic = 2 * k - 2 * log_lik
    bic = k * np.log(n) - 2 * log_lik
    
    # Goodness of fit via Chi-Square test against Poisson
    val_counts = pd.Series(data_int).value_counts()
    observed = val_counts.values
    expected = stats.poisson.pmf(val_counts.index.values, mu=lam) * n
    # Normalize expected to avoid sum mismatch
    expected = expected * (np.sum(observed) / max(1e-6, np.sum(expected)))
    
    # Mask very small expected cells and normalize sum exactly
    valid = (expected >= 1.0) & (observed >= 1)
    if np.sum(valid) > 2:
        f_obs = observed[valid].astype(float)
        f_exp = expected[valid].astype(float)
        # Rescale f_exp so its sum exactly matches f_obs
        f_exp = f_exp * (np.sum(f_obs) / np.sum(f_exp))
        try:
            chi_stat, chi_p = stats.chisquare(f_obs, f_exp)
        except Exception:
            chi_stat, chi_p = 0.0, 0.0
    else:
        chi_stat, chi_p = 0.0, 0.0
        
    return {
        "distribution": "Poisson (Discrete)",
        "parameters": {"Rate (λ)": round(lam, 3)},
        "param_str": f"λ (Mean Events) = {lam:.2f}",
        "k_params": k,
        "log_likelihood": round(log_lik, 2),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "ks_stat": round(float(chi_stat), 2) if not np.isnan(chi_stat) else 0.0,
        "ks_pvalue": round(float(chi_p), 4) if not np.isnan(chi_p) else 0.0,
        "pdf_func": lambda x: stats.poisson.pmf(np.round(np.maximum(0, x)).astype(int), mu=lam),
        "cdf_func": lambda x: stats.poisson.cdf(np.round(np.maximum(0, x)).astype(int), mu=lam)
    }


def compare_all_distributions(data: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Fits Normal, Weibull, Exponential, and Poisson distributions to the data series.
    Produces a comparative model selection table ranked by AIC / BIC.
    """
    fits = {
        "Normal": fit_normal_distribution(data),
        "2-Parameter Weibull": fit_weibull_distribution(data),
        "Exponential": fit_exponential_distribution(data),
        "Poisson": fit_poisson_distribution(data)
    }
    
    rows = []
    for name, f in fits.items():
        rows.append({
            "Distribution": name,
            "Parameters": f["param_str"],
            "Log-Likelihood": f["log_likelihood"],
            "AIC": f["aic"],
            "BIC": f["bic"],
            "Goodness-of-Fit Stat": f["ks_stat"],
            "p-value": f["ks_pvalue"],
            "Fit Quality": "Superior" if f["ks_pvalue"] > 0.05 else ("Moderate" if f["ks_pvalue"] > 0.01 else "Rejected at α=0.01")
        })
        
    comp_df = pd.DataFrame(rows).sort_values(by="AIC").reset_index(drop=True)
    return comp_df, fits
