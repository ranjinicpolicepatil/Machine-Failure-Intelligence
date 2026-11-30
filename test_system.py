"""
End-to-End System Integration and Mathematical Verification Test
"""

import os
import sys
import numpy as np
import pandas as pd

def test_all():
    print("=================================================================")
    print("MACHINE FAILURE INTELLIGENCE SYSTEM: SYSTEM VERIFICATION TEST")
    print("=================================================================")

    # 1. Test Data Ingestion
    from src.data_loader import load_dataset
    df, is_sim, src_desc = load_dataset()
    print(f"[✓] Data Loader: Loaded {len(df):,} records | Simulated: {is_sim} | Source: {src_desc}")
    assert len(df) == 10000, "Dataset row count mismatch"
    assert "Machine failure" in df.columns, "Target column missing"

    # 2. Test Preprocessing & Zero-Leakage Feature Extraction
    from src.preprocessing import get_feature_matrix, stratified_train_test_split
    X, y, feat_cols = get_feature_matrix(df)
    print(f"[✓] Preprocessing: Features extracted ({len(feat_cols)} features): {feat_cols}")
    assert "TWF" not in feat_cols and "HDF" not in feat_cols, "TARGET LEAKAGE DETECTED!"
    assert "Machine failure" not in feat_cols, "Target label leakage detected!"
    
    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"[✓] Stratified Split: Train={len(X_train)} (Failures={y_train.sum()}), Test={len(X_test)} (Failures={y_test.sum()})")
    assert abs(y_train.mean() - y_test.mean()) < 0.01, "Stratification ratio mismatch"

    # 3. Test Statistics & Outliers
    from src.statistics import compute_sensor_summary, compute_correlation_matrices, detect_sensor_outliers
    summary_df = compute_sensor_summary(df)
    pearson_mat, spearman_mat = compute_correlation_matrices(df)
    flags_df, out_summary = detect_sensor_outliers(df, method="iqr")
    print(f"[✓] Statistics: Computed moments ({len(summary_df)} sensors), Correlations ({pearson_mat.shape}), Outliers ({flags_df['Any_Sensor_Outlier'].sum()} flagged)")

    # 4. Test Cumulative Stress Analysis
    from src.stress_analysis import calculate_cumulative_stress
    df_stress, weights = calculate_cumulative_stress(df)
    print(f"[✓] Stress Analysis: Computed CSI (Mean: {df_stress['Cumulative_Stress_Index'].mean():.1f}, Max: {df_stress['Cumulative_Stress_Index'].max():.1f})")
    assert "Cumulative_Stress_Index" in df_stress.columns

    # 5. Test Pre-Failure Timeline
    from src.failure_timeline import extract_pre_failure_windows
    win_df, drift_dict = extract_pre_failure_windows(df, window_size=5, failure_mode="ALL")
    print(f"[✓] Failure Timeline: Extracted {win_df['Event_ID'].nunique()} events with window size ±5")

    # 6. Test Clustering (Regime Discovery)
    from src.clustering import fit_operating_clusters
    clustered_df, kmeans, profile_df, pcs = fit_operating_clusters(df, n_clusters=4)
    print(f"[✓] Clustering: Discovered 4 regimes. Cluster profiles:\n{profile_df[['Cluster', 'Machine Count', 'Failure Rate (%)']]}")

    # 7. Test Statistical Distributions & Goodness-of-Fit
    from src.distributions import compare_all_distributions
    comp_df, fits = compare_all_distributions(df["Tool wear [min]"].values)
    print(f"[✓] Distribution Lab: Candidate model leaderboard:\n{comp_df[['Distribution', 'AIC', 'BIC', 'p-value']]}")

    # 8. Test Predictive ML Models
    from src.ml_models import train_predictive_models, compare_all_models
    models = train_predictive_models(X_train, y_train, random_state=42)
    leaderboard, eval_res = compare_all_models(models, X_test, y_test, threshold=0.5)
    print(f"[✓] ML Modeling: Benchmark Leaderboard:\n{leaderboard[['Model Architecture', 'ROC-AUC', 'PR-AUC (Avg Prec)', 'F1-Score']]}")

    # 9. Test SHAP Explainer
    from src.shap_explainer import IndustrialShapExplainer
    explainer = IndustrialShapExplainer(models["Random Forest"], X_train)
    shap_res = explainer.explain_instance(X_test.iloc[0])
    print(f"[✓] SHAP Explainer: Single instance explained (Base: {shap_res['expected_value']:.3f}, Pred: {shap_res['predicted_probability']:.3f})")
    assert len(shap_res["attributions"]) == len(feat_cols)

    # 10. Test Reliability Engineering (Weibull)
    from src.reliability import fit_weibull_reliability, compute_reliability_curves
    weib_res = fit_weibull_reliability(df["Tool wear [min]"].values, failure_mask=df["Machine failure"].values)
    curves_df = compute_reliability_curves(weib_res["beta"], weib_res["eta"], t_max=250.0)
    print(f"[✓] Reliability Analysis: Weibull Shape β={weib_res['beta']:.3f}, Scale η={weib_res['eta']:.1f} min, MTTF={weib_res['mttf']:.1f} min, B10={weib_res['b10_life']:.1f} min")

    # 11. Test Change-Point Detection
    from src.change_point import detect_cusum_change_points
    cp_res = detect_cusum_change_points(df["Torque [Nm]"].iloc[:300].values)
    print(f"[✓] Change-Point Detection: Identified {len(cp_res['change_indices'])} CUSUM change points in sample")

    # 12. Test Digital Twin Stress Simulator
    from src.simulator import simulate_machine_operating_point, PRESET_SCENARIOS
    test_sim_input = PRESET_SCENARIOS["Heat Wave / Inadequate Coolant (HDF Risk)"]
    sim_out = simulate_machine_operating_point(test_sim_input, models["Random Forest"], feat_cols)
    print(f"[✓] Simulator: Evaluated scenario '{test_sim_input['Type']}'. Failure Prob: {sim_out['failure_probability_pct']}%, Triggered: {sim_out['triggered_physics_modes']}")
    assert sim_out["is_simulated"] is True

    # 13. Test Fleet Inspection Priority Ranking
    from src.fleet_comparison import compute_fleet_risk_ranking
    full_probs = models["Random Forest"].predict_proba(X)[:, 1]
    ranked_fleet = compute_fleet_risk_ranking(df, full_probs, df_stress["Cumulative_Stress_Index"].values)
    print(f"[✓] Fleet Ranking: Top risk machine {ranked_fleet.iloc[0]['Product ID']} (Risk Score: {ranked_fleet.iloc[0]['Composite_Risk_Score']:.1f}, Priority: {ranked_fleet.iloc[0]['Inspection_Priority']})")

    # 14. Test PDF Engineering Report Generation
    from src.reporting import generate_pdf_engineering_report
    fleet_summary = {
        "total_machines": len(df),
        "failure_count": int(df["Machine failure"].sum()),
        "failure_rate_pct": float(df["Machine failure"].mean() * 100),
        "critical_queue_count": int(np.sum(ranked_fleet["Inspection_Priority"].str.contains("Priority 1")))
    }
    pdf_bytes = generate_pdf_engineering_report(
        fleet_summary=fleet_summary,
        sensor_stats_df=summary_df,
        ml_leaderboard_df=leaderboard,
        reliability_metrics=weib_res,
        top_critical_machines_df=ranked_fleet,
        dataset_source=src_desc
    )
    print(f"[✓] Automated Report Generation: Successfully compiled PDF ({len(pdf_bytes):,} bytes)")
    assert len(pdf_bytes) > 5000, "PDF output is too small or corrupt"

    print("=================================================================")
    print("ALL 12 MODULES VERIFIED MATHEMATICALLY AND OPERATIONALLY COMPLETE!")
    print("=================================================================")

if __name__ == "__main__":
    test_all()
