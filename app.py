
"""
MACHINE FAILURE INTELLIGENCE SYSTEM
Probability-Based Industrial Failure Prediction and Statistical Reliability Analysis
Main Streamlit Application
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Local Modular Imports
from src.config import (
    APP_TITLE, APP_SUBTITLE, APP_VERSION, COLORS, SENSOR_COLS,
    FAILURE_MODES, TARGET_COL
)
from src.data_loader import load_dataset
from src.preprocessing import (
    get_feature_matrix, stratified_train_test_split
)
from src.statistics import (
    compute_sensor_summary, compute_correlation_matrices,
    detect_sensor_outliers
)
from src.stress_analysis import calculate_cumulative_stress
from src.failure_timeline import (
    extract_pre_failure_windows, CAUSATION_METHODOLOGY_NOTE
)
from src.clustering import (
    fit_operating_clusters, compute_elbow_and_silhouette
)
from src.distributions import compare_all_distributions
from src.ml_models import (
    train_predictive_models, compare_all_models,
    evaluate_model_performance
)
from src.shap_explainer import IndustrialShapExplainer
from src.reliability import (
    fit_weibull_reliability, compute_reliability_curves,
    RELIABILITY_VS_CLASSIFICATION_ADVISORY
)
from src.change_point import (
    detect_cusum_change_points, detect_rolling_divergence
)
from src.simulator import (
    simulate_machine_operating_point, PRESET_SCENARIOS
)
from src.fleet_comparison import (
    compute_fleet_risk_ranking, extract_machine_comparison_profiles
)
from src.reporting import generate_pdf_engineering_report
from src.visualizer import (
    apply_dark_theme, plot_confusion_matrix, plot_roc_pr_curves,
    plot_feature_importance, plot_shap_waterfall,
    plot_correlation_heatmap, plot_pre_failure_drift,
    plot_clusters_2d, plot_clusters_3d, plot_cluster_radar,
    plot_distribution_pdf, plot_distribution_cdf,
    plot_weibull_curves, plot_change_points, plot_stress_gauge
)


# ------------------------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{APP_TITLE} | Predictive Analytics",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
:root {
    --bg-main: #0B1120;
    --bg-card: #1E293B;
    --border-color: #334155;
    --primary-blue: #3B82F6;
    --accent-cyan: #06B6D4;
}

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
    font-family: 'Inter', sans-serif;
}

div[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 12px 18px;
    border-radius: 8px;
}

div[data-testid="stMetricLabel"] {
    color: #94A3B8;
    font-size: 0.82rem;
    font-weight: 500;
}

div[data-testid="stMetricValue"] {
    color: #F1F5F9;
    font-size: 1.6rem;
    font-weight: 700;
}

.metric-badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
}

.badge-simulated {
    background-color: rgba(245, 158, 11, 0.2);
    color: #F59E0B;
    border: 1px solid rgba(245, 158, 11, 0.4);
}

.badge-empirical {
    background-color: rgba(16, 185, 129, 0.2);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.4);
}

h1, h2, h3, h4 {
    color: #F1F5F9;
    font-weight: 600;
}

.sidebar-header {
    padding: 10px 0 16px 0;
    border-bottom: 1px solid #334155;
    margin-bottom: 15px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# CACHED DATA PIPELINE
# ------------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data_pipeline(uploaded_bytes=None):
    if uploaded_bytes is not None:
        import io
        return load_dataset(io.BytesIO(uploaded_bytes))
    return load_dataset()


@st.cache_resource(show_spinner=False)
def train_models_pipeline(df):
    X, y, feat_cols = get_feature_matrix(df)

    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = train_predictive_models(
        X_train, y_train, random_state=42
    )

    leaderboard, eval_results = compare_all_models(
        models, X_test, y_test, threshold=0.5
    )

    return (
        models, leaderboard, eval_results,
        X_train, X_test, y_train, y_test, feat_cols
    )


# ------------------------------------------------------------------------------
# SIDEBAR AND DATA INGESTION
# ------------------------------------------------------------------------------

with st.sidebar:

    st.markdown(
        f"""
        <div class="sidebar-header">
            <h3 style="margin:0;color:#3B82F6;">⚙️ {APP_TITLE}</h3>
            <p style="font-size:0.75rem;color:#94A3B8;">{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### 📂 Telemetry Ingestion")

    uploaded_file = st.file_uploader(
        "Upload Industrial CSV Telemetry",
        type=["csv"]
    )

    uploaded_bytes = (
        uploaded_file.getvalue()
        if uploaded_file is not None else None
    )

    try:
        df_raw, is_simulated, source_desc = load_data_pipeline(
            uploaded_bytes
        )
    except Exception as e:
        st.error(f"Error loading telemetry: {e}")
        st.stop()

    if df_raw is None or df_raw.empty:
        st.error("The dataset is empty. Please check your CSV file.")
        st.stop()

    if is_simulated:
        st.markdown(
            '<span class="metric-badge badge-simulated">⚠️ SYNTHETIC TELEMETRY</span>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<span class="metric-badge badge-empirical">✓ VERIFIED BENCHMARK DATA</span>',
            unsafe_allow_html=True
        )

    st.caption(f"**Source:** {source_desc}")
    st.caption(f"**Records:** {len(df_raw):,} machines")

    st.markdown("---")
    st.markdown("#### 🧭 Intelligence Modules")

    MODULES = [
        "1. Executive Dashboard",
        "2. Sensor Intelligence",
        "3. Cumulative Stress Analysis",
        "4. Pre-Failure Timeline",
        "5. Failure Pattern Discovery",
        "6. Statistical Distribution Lab",
        "7. Machine Failure Prediction",
        "8. Reliability & Survival Analysis",
        "9. Change-Point Detection",
        "10. Machine Stress-Test Simulator",
        "11. Multi-Machine Comparison",
        "12. Automated Engineering Report"
    ]

    selected_module = st.radio(
        "Select Analytical Module",
        MODULES,
        index=0
    )

    st.markdown("---")
    st.caption(f"System Version: `{APP_VERSION}`")


# ------------------------------------------------------------------------------
# MODEL PIPELINE
# ------------------------------------------------------------------------------

try:
    (
        models_dict, leaderboard_df, eval_results,
        X_train, X_test, y_train, y_test, feat_cols
    ) = train_models_pipeline(df_raw)

except Exception as e:
    st.error(f"Model training failed: {e}")
    st.stop()

if not models_dict:
    st.error("No trained models are available.")
    st.stop()


# ------------------------------------------------------------------------------
# SHARED FLEET ANALYSIS FUNCTION
# ------------------------------------------------------------------------------

def prepare_fleet_analysis(data, models):
    """
    Prepare full-fleet failure probabilities and cumulative stress scores.

    Cumulative_Stress_Index comes from calculate_cumulative_stress().
    Composite_Risk_Score is created by compute_fleet_risk_ranking().
    These are different columns and must not be interchanged.
    """

    reference_model = models.get(
        "Random Forest",
        next(iter(models.values()))
    )

    X_full, _, _ = get_feature_matrix(data)

    probabilities = reference_model.predict_proba(X_full)[:, 1]

    stress_df, normalized_weights = calculate_cumulative_stress(data)

    if "Cumulative_Stress_Index" not in stress_df.columns:
        raise KeyError(
            "Cumulative_Stress_Index was not created by "
            "calculate_cumulative_stress()."
        )

    stress_scores = stress_df[
        "Cumulative_Stress_Index"
    ].to_numpy()

    ranked_df = compute_fleet_risk_ranking(
        data,
        probabilities,
        stress_scores
    )

    return ranked_df, stress_df


# ==============================================================================
# MODULE 1: EXECUTIVE DASHBOARD
# ==============================================================================

if selected_module == "1. Executive Dashboard":

    st.title("🏭 Executive Reliability & Fleet Health Dashboard")

    st.markdown(
        "High-level operational overview, breakdown frequency, "
        "and machine condition status across the monitored asset fleet."
    )

    total_machines = len(df_raw)

    failure_count = (
        int(df_raw[TARGET_COL].sum())
        if TARGET_COL in df_raw.columns else 0
    )

    failure_rate = (
        failure_count / total_machines * 100
        if total_machines > 0 else 0
    )

    operational_count = total_machines - failure_count

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Total Asset Fleet", f"{total_machines:,} units")
    k2.metric("Recorded Failure Events", f"{failure_count:,} units")
    k3.metric("Fleet Failure Rate", f"{failure_rate:.2f}%")
    k4.metric("Operational Availability", f"{100-failure_rate:.2f}%")

    c1, c2 = st.columns(2)

    with c1:

        mode_counts = {}

        for mode in FAILURE_MODES:
            if mode in df_raw.columns:
                mode_counts[
                    FAILURE_MODES[mode]["name"]
                ] = int(df_raw[mode].sum())

        mode_df = pd.DataFrame(
            list(mode_counts.items()),
            columns=["Failure Mode", "Occurrences"]
        )

        fig_pie = px.pie(
            mode_df,
            names="Failure Mode",
            values="Occurrences",
            color_discrete_sequence=[
                "#EF4444", "#F59E0B", "#3B82F6",
                "#06B6D4", "#8B5CF6"
            ],
            hole=0.45
        )

        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        apply_dark_theme(
            fig_pie,
            "Failure Cause Distribution",
            height=380
        )

        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:

        type_summary = df_raw.groupby("Type").agg(
            Total=("UDI", "count"),
            Failures=(TARGET_COL, "sum")
        ).reset_index()

        type_summary["Failure_Rate_Pct"] = (
            type_summary["Failures"] /
            type_summary["Total"] * 100
        )

        type_labels = {
            "L": "Low Variant",
            "M": "Medium Variant",
            "H": "High Variant"
        }

        type_summary["Type_Label"] = (
            type_summary["Type"].map(type_labels)
        )

        fig_type = go.Figure(
            data=[
                go.Bar(
                    name="Operational",
                    x=type_summary["Type_Label"],
                    y=type_summary["Total"] -
                      type_summary["Failures"],
                    marker_color="#10B981"
                ),
                go.Bar(
                    name="Failures",
                    x=type_summary["Type_Label"],
                    y=type_summary["Failures"],
                    marker_color="#EF4444"
                )
            ]
        )

        fig_type.update_layout(
            barmode="stack",
            xaxis_title="Machine Variant",
            yaxis_title="Machine Units"
        )

        apply_dark_theme(
            fig_type,
            "Fleet Volume & Breakdown Frequency",
            height=380
        )

        st.plotly_chart(fig_type, use_container_width=True)

    st.subheader("Sensor Telemetry Distribution")

    sensor_sample_col = st.selectbox(
        "Select Sensor Parameter",
        list(SENSOR_COLS.keys()),
        index=3
    )

    fig_hist = px.histogram(
        df_raw,
        x=sensor_sample_col,
        color="Type",
        marginal="box",
        nbins=50,
        opacity=0.75
    )

    apply_dark_theme(
        fig_hist,
        f"Distribution: {sensor_sample_col}",
        height=380
    )

    st.plotly_chart(fig_hist, use_container_width=True)


# ==============================================================================
# MODULE 2: SENSOR INTELLIGENCE
# ==============================================================================

elif selected_module == "2. Sensor Intelligence":

    st.title("📡 Sensor Intelligence & Statistical Diagnostics")

    tab_sum, tab_corr, tab_outlier = st.tabs([
        "Descriptive Statistics",
        "Correlation Structures",
        "Outlier Detection"
    ])

    with tab_sum:

        summary_table = compute_sensor_summary(df_raw)

        st.dataframe(
            summary_table.style.format({
                "Mean": "{:.2f}",
                "Std Dev": "{:.2f}",
                "Median": "{:.2f}",
                "IQR": "{:.2f}",
                "Skewness": "{:.3f}",
                "Kurtosis": "{:.3f}",
                "Min": "{:.1f}",
                "Max": "{:.1f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        with st.expander("Mathematical Definitions"):

            st.latex(
                r"\mu=\frac{1}{N}\sum_{i=1}^{N}x_i"
            )

            st.latex(
                r"s=\sqrt{\frac{1}{N-1}\sum_{i=1}^{N}"
                r"(x_i-\bar{x})^2}"
            )

            st.latex(
                r"\gamma_1=\frac{E[(X-\mu)^3]}{\sigma^3}"
            )

    with tab_corr:

        corr_type = st.radio(
            "Correlation Method",
            ["Pearson (Linear)", "Spearman (Rank-Monotonic)"],
            horizontal=True
        )

        pearson_mat, spearman_mat = (
            compute_correlation_matrices(df_raw)
        )

        chosen_mat = (
            pearson_mat
            if "Pearson" in corr_type
            else spearman_mat
        )

        fig_corr = plot_correlation_heatmap(
            chosen_mat,
            f"{corr_type} Correlation Structure"
        )

        st.plotly_chart(fig_corr, use_container_width=True)

    with tab_outlier:

        outlier_method = st.selectbox(
            "Outlier Detection Algorithm",
            ["iqr", "zscore"]
        )

        if outlier_method == "iqr":
            outlier_k = st.slider(
                "IQR Multiplier",
                1.0, 3.0, 1.5, 0.1
            )
        else:
            outlier_k = st.slider(
                "Z-Score Threshold",
                2.0, 4.5, 3.0, 0.1
            )

        flags_df, outlier_summary_df = detect_sensor_outliers(
            df_raw,
            method=outlier_method,
            threshold=outlier_k
        )

        st.dataframe(
            outlier_summary_df,
            use_container_width=True,
            hide_index=True
        )

        scatter_x = st.selectbox(
            "X-Axis Sensor",
            list(SENSOR_COLS.keys()),
            index=2
        )

        scatter_y = st.selectbox(
            "Y-Axis Sensor",
            list(SENSOR_COLS.keys()),
            index=3
        )

        plot_df = df_raw.copy()

        plot_df["Outlier_Status"] = np.where(
            flags_df["Any_Sensor_Outlier"],
            "Outlier Detected",
            "Nominal"
        )

        fig_out = px.scatter(
            plot_df,
            x=scatter_x,
            y=scatter_y,
            color="Outlier_Status",
            opacity=0.75
        )

        apply_dark_theme(
            fig_out,
            "Sensor Outlier Distribution",
            height=420
        )

        st.plotly_chart(fig_out, use_container_width=True)


# ==============================================================================
# MODULE 3: CUMULATIVE STRESS ANALYSIS
# ==============================================================================

elif selected_module == "3. Cumulative Stress Analysis":

    st.title("⚡ Cumulative Stress Index Analytics")

    w_therm = st.sidebar.slider(
        "Thermal Stress Weight", 0.0, 1.0, 0.25, 0.05
    )

    w_torq = st.sidebar.slider(
        "Torque Stress Weight", 0.0, 1.0, 0.35, 0.05
    )

    w_spd = st.sidebar.slider(
        "Speed Stress Weight", 0.0, 1.0, 0.15, 0.05
    )

    w_wear = st.sidebar.slider(
        "Tool Wear Weight", 0.0, 1.0, 0.25, 0.05
    )

    df_stress, norm_weights = calculate_cumulative_stress(
        df_raw,
        weight_thermal=w_therm,
        weight_torque=w_torq,
        weight_speed=w_spd,
        weight_wear=w_wear
    )

    required_cols = [
        "Cumulative_Stress_Index",
        "Stress_Category",
        "Thermal_Stress_Sub",
        "Torque_Stress_Sub",
        "Speed_Stress_Sub",
        "Wear_Stress_Sub"
    ]

    missing = [
        col for col in required_cols
        if col not in df_stress.columns
    ]

    if missing:
        st.error(f"Missing stress columns: {missing}")
        st.stop()

    st.markdown(
        f"**Normalized Weights:** {norm_weights}"
    )

    c1, c2, c3 = st.columns(3)

    critical = int(
        (df_stress["Cumulative_Stress_Index"] >= 70).sum()
    )

    elevated = int(
        (
            (df_stress["Cumulative_Stress_Index"] >= 45) &
            (df_stress["Cumulative_Stress_Index"] < 70)
        ).sum()
    )

    nominal = int(
        (df_stress["Cumulative_Stress_Index"] < 45).sum()
    )

    c1.metric("Critical Stress", critical)
    c2.metric("Elevated Stress", elevated)
    c3.metric("Nominal Stress", nominal)

    c1, c2 = st.columns(2)

    with c1:

        fig_dist = px.histogram(
            df_stress,
            x="Cumulative_Stress_Index",
            color="Stress_Category",
            nbins=40
        )

        apply_dark_theme(
            fig_dist,
            "Cumulative Stress Distribution",
            height=380
        )

        st.plotly_chart(fig_dist, use_container_width=True)

    with c2:

        fig_box = go.Figure()

        sub_indices = [
            "Thermal_Stress_Sub",
            "Torque_Stress_Sub",
            "Speed_Stress_Sub",
            "Wear_Stress_Sub"
        ]

        for col in sub_indices:
            fig_box.add_trace(
                go.Box(y=df_stress[col], name=col)
            )

        apply_dark_theme(
            fig_box,
            "Stress Component Comparison",
            height=380
        )

        st.plotly_chart(fig_box, use_container_width=True)

    fig_seq = px.line(
        df_stress.iloc[:500],
        x="UDI",
        y="Cumulative_Stress_Index",
        color="Stress_Category"
    )

    fig_seq.add_hline(y=70, line_dash="dash")
    fig_seq.add_hline(y=45, line_dash="dash")

    apply_dark_theme(
        fig_seq,
        "Sequential Stress Trajectory",
        height=350
    )

    st.plotly_chart(fig_seq, use_container_width=True)


# ==============================================================================
# MODULE 4: PRE-FAILURE TIMELINE
# ==============================================================================

elif selected_module == "4. Pre-Failure Timeline":

    st.title("⏱️ Pre-Failure Behaviour Timeline")

    st.markdown(CAUSATION_METHODOLOGY_NOTE)

    f_mode_select = st.selectbox(
        "Failure Mode",
        ["ALL", "TWF", "HDF", "PWF", "OSF"]
    )

    k_window = st.slider(
        "Observation Window",
        3, 20, 10
    )

    window_df, drift_dict = extract_pre_failure_windows(
        df_raw,
        window_size=k_window,
        failure_mode=f_mode_select
    )

    if window_df.empty:

        st.warning("No matching failure events found.")

    else:

        st.write(
            "Failure events analyzed:",
            window_df["Event_ID"].nunique()
        )

        sensor_to_plot = st.selectbox(
            "Sensor Channel",
            list(SENSOR_COLS.keys()),
            index=3
        )

        drift_data = drift_dict.get(sensor_to_plot)

        if drift_data is not None:

            fig_drift = plot_pre_failure_drift(
                drift_data,
                SENSOR_COLS[sensor_to_plot]["short"],
                SENSOR_COLS[sensor_to_plot]["unit"]
            )

            st.plotly_chart(
                fig_drift,
                use_container_width=True
            )

        drift_metrics = []

        for sensor in SENSOR_COLS:

            s_data = drift_dict.get(sensor)

            if s_data is not None:

                start = s_data[
                    s_data["Relative_Step"] == -k_window
                ]["mean"].values

                end = s_data[
                    s_data["Relative_Step"] == 0
                ]["mean"].values

                if len(start) and len(end):

                    pct = (
                        (end[0] - start[0]) /
                        max(1e-6, abs(start[0]))
                    ) * 100

                    drift_metrics.append({
                        "Sensor": SENSOR_COLS[sensor]["short"],
                        "Baseline": round(start[0], 2),
                        "At Failure": round(end[0], 2),
                        "Drift (%)": round(pct, 2)
                    })

        st.dataframe(
            pd.DataFrame(drift_metrics),
            use_container_width=True,
            hide_index=True
        )


# ==============================================================================
# MODULE 5: FAILURE PATTERN DISCOVERY
# ==============================================================================

elif selected_module == "5. Failure Pattern Discovery":

    st.title("🔍 Operating Regime Pattern Discovery")

    n_clusters = st.slider(
        "Number of Clusters",
        2, 6, 4
    )

    clustered_df, kmeans_model, profile_df, pcs = (
        fit_operating_clusters(
            df_raw,
            n_clusters=n_clusters
        )
    )

    st.subheader("Operating Regime Profiles")

    st.dataframe(
        profile_df,
        use_container_width=True,
        hide_index=True
    )

    tab1, tab2, tab3 = st.tabs([
        "2D PCA",
        "3D PCA",
        "Radar"
    ])

    with tab1:

        fig = plot_clusters_2d(clustered_df)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:

        fig = plot_clusters_3d(clustered_df)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:

        fig = plot_cluster_radar(profile_df)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Cluster Optimization"):

        feature_vals = df_raw[
            list(SENSOR_COLS.keys())
        ].values

        std = np.std(feature_vals, axis=0)
        std = np.where(std == 0, 1, std)

        norm_vals = (
            feature_vals - np.mean(feature_vals, axis=0)
        ) / std

        k_range, inertias, sils = (
            compute_elbow_and_silhouette(
                norm_vals,
                k_range=range(2, 7)
            )
        )

        fig_diag = go.Figure()

        fig_diag.add_trace(
            go.Scatter(
                x=k_range,
                y=inertias,
                mode="lines+markers",
                name="Inertia"
            )
        )

        apply_dark_theme(
            fig_diag,
            "K-Means Elbow Curve",
            height=320
        )

        st.plotly_chart(fig_diag, use_container_width=True)


# ==============================================================================
# MODULE 6: STATISTICAL DISTRIBUTION LAB
# ==============================================================================

elif selected_module == "6. Statistical Distribution Lab":

    st.title("🧪 Statistical Distribution Laboratory")

    sensor_choice = st.selectbox(
        "Select Sensor",
        list(SENSOR_COLS.keys()),
        index=4
    )

    data_series = df_raw[
        sensor_choice
    ].dropna().values

    comp_df, fits_dict = compare_all_distributions(
        data_series
    )

    st.dataframe(
        comp_df,
        use_container_width=True,
        hide_index=True
    )

    if not fits_dict:
        st.warning("No distribution fits are available.")
        st.stop()

    selected_dist = st.selectbox(
        "Select Distribution",
        list(fits_dict.keys()),
        index=min(1, len(fits_dict) - 1)
    )

    chosen_fit = fits_dict[selected_dist]

    c1, c2 = st.columns(2)

    with c1:

        fig = plot_distribution_pdf(
            data_series,
            chosen_fit,
            SENSOR_COLS[sensor_choice]["short"],
            SENSOR_COLS[sensor_choice]["unit"]
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        fig = plot_distribution_cdf(
            data_series,
            chosen_fit,
            SENSOR_COLS[sensor_choice]["short"],
            SENSOR_COLS[sensor_choice]["unit"]
        )

        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# MODULE 7: MACHINE FAILURE PREDICTION
# ==============================================================================

elif selected_module == "7. Machine Failure Prediction":

    st.title("🎯 Machine Failure Prediction")

    st.subheader("Model Performance Leaderboard")

    st.dataframe(
        leaderboard_df,
        use_container_width=True,
        hide_index=True
    )

    c1, c2 = st.columns(2)

    with c1:

        chosen_model_name = st.selectbox(
            "Select Model",
            list(models_dict.keys()),
            index=min(1, len(models_dict) - 1)
        )

    with c2:

        decision_threshold = st.slider(
            "Probability Threshold",
            0.10, 0.90, 0.50, 0.05
        )

    active_model = models_dict[chosen_model_name]

    active_eval = evaluate_model_performance(
        active_model,
        X_test,
        y_test,
        threshold=decision_threshold
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("ROC-AUC", f"{active_eval['roc_auc']:.3f}")
    c2.metric("PR-AUC", f"{active_eval['pr_auc']:.3f}")
    c3.metric("F1-Score", f"{active_eval['f1_score']:.3f}")
    c4.metric("Recall", f"{active_eval['recall']:.3f}")
    c5.metric("Precision", f"{active_eval['precision']:.3f}")

    c1, c2 = st.columns(2)

    with c1:

        fig_cm = plot_confusion_matrix(
            active_eval["confusion_matrix"],
            f"{chosen_model_name} Confusion Matrix"
        )

        st.plotly_chart(fig_cm, use_container_width=True)

    with c2:

        fig_roc, fig_pr = plot_roc_pr_curves(
            active_eval["fpr_curve"],
            active_eval["tpr_curve"],
            active_eval["roc_auc"],
            active_eval["prec_curve"],
            active_eval["rec_curve"],
            active_eval["pr_auc"]
        )

        st.plotly_chart(fig_pr, use_container_width=True)

    if hasattr(active_model, "feature_importances_"):

        fig_feat = plot_feature_importance(
            feat_cols,
            active_model.feature_importances_,
            f"{chosen_model_name} Feature Importance"
        )

        st.plotly_chart(fig_feat, use_container_width=True)

    with st.expander("SHAP Explainability"):

        test_instance_idx = st.number_input(
            "Test Machine Index",
            min_value=0,
            max_value=len(X_test) - 1,
            value=min(12, len(X_test) - 1)
        )

        sample_row = X_test.iloc[int(test_instance_idx)]
        true_label = y_test.iloc[int(test_instance_idx)]

        explainer = IndustrialShapExplainer(
            active_model,
            X_train
        )

        shap_res = explainer.explain_instance(sample_row)

        st.write(
            "Actual result:",
            "Failure" if true_label == 1 else "Healthy"
        )

        st.write(
            "Predicted probability:",
            shap_res["predicted_probability"]
        )

        fig_shap = plot_shap_waterfall(
            shap_res["attributions"],
            shap_res["expected_value"],
            shap_res["predicted_probability"]
        )

        st.plotly_chart(fig_shap, use_container_width=True)


# ==============================================================================
# MODULE 8: RELIABILITY & SURVIVAL ANALYSIS
# ==============================================================================

elif selected_module == "8. Reliability & Survival Analysis":

    st.title("🛡️ Weibull Reliability Analysis")

    st.markdown(RELIABILITY_VS_CLASSIFICATION_ADVISORY)

    tool_wear_vals = df_raw[
        "Tool wear [min]"
    ].values

    failure_mask = df_raw[TARGET_COL].values

    weib_res = fit_weibull_reliability(
        tool_wear_vals,
        failure_mask=failure_mask
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Weibull Shape", f"{weib_res['beta']:.3f}")
    c2.metric("Characteristic Life", f"{weib_res['eta']:.1f}")
    c3.metric("MTTF", f"{weib_res['mttf']:.1f}")
    c4.metric("B10 Life", f"{weib_res['b10_life']:.1f}")

    st.info(
        f"Lifecycle Phase: {weib_res['phase']} — "
        f"{weib_res['phase_desc']}"
    )

    curves_df = compute_reliability_curves(
        weib_res["beta"],
        weib_res["eta"],
        t_max=280.0
    )

    fig_weib = plot_weibull_curves(
        curves_df,
        weib_res["beta"],
        weib_res["eta"],
        weib_res["b10_life"]
    )

    st.plotly_chart(fig_weib, use_container_width=True)


# ==============================================================================
# MODULE 9: CHANGE-POINT DETECTION
# ==============================================================================

elif selected_module == "9. Change-Point Detection":

    st.title("📈 Statistical Change-Point Detection")

    c1, c2, c3 = st.columns(3)

    with c1:

        sensor_to_detect = st.selectbox(
            "Sensor",
            list(SENSOR_COLS.keys()),
            index=3
        )

    with c2:

        detection_algo = st.selectbox(
            "Algorithm",
            [
                "Two-Sided CUSUM Control Chart",
                "Rolling-Window Statistical Divergence"
            ]
        )

    with c3:

        sample_slice_len = st.slider(
            "Observations",
            100, min(2000, len(df_raw)),
            min(600, len(df_raw)),
            50
        )

    subset_data = df_raw[
        sensor_to_detect
    ].iloc[:sample_slice_len].values

    if "CUSUM" in detection_algo:

        c1, c2 = st.columns(2)

        with c1:

            drift_k = st.slider(
                "CUSUM Reference Allowance",
                0.1, 1.5, 0.5, 0.1
            )

        with c2:

            threshold_h = st.slider(
                "Decision Threshold",
                2.0, 8.0, 4.5, 0.5
            )

        cusum_res = detect_cusum_change_points(
            subset_data,
            drift_k=drift_k,
            threshold_h=threshold_h
        )

        detected_pts = cusum_res["change_indices"]

    else:

        roll_window = st.slider(
            "Rolling Window",
            10, 60, 30, 5
        )

        z_thresh = st.slider(
            "Z Threshold",
            2.0, 4.5, 2.8, 0.1
        )

        roll_res = detect_rolling_divergence(
            subset_data,
            window_size=roll_window,
            z_threshold=z_thresh
        )

        detected_pts = roll_res["divergence_indices"]

    st.write(
        f"Detected change points: {len(detected_pts)}"
    )

    fig_cp = plot_change_points(
        subset_data,
        detected_pts,
        SENSOR_COLS[sensor_to_detect]["short"],
        SENSOR_COLS[sensor_to_detect]["unit"]
    )

    st.plotly_chart(fig_cp, use_container_width=True)


# ==============================================================================
# MODULE 10: MACHINE STRESS-TEST SIMULATOR
# ==============================================================================

elif selected_module == "10. Machine Stress-Test Simulator":

    st.title("🎛️ Machine Stress-Test Simulator")

    st.warning(
        "Simulation mode: results are synthetic and do not represent "
        "live industrial machine telemetry."
    )

    scenario_choice = st.selectbox(
        "Operating Scenario",
        list(PRESET_SCENARIOS.keys()) + ["Custom User Sandbox"]
    )

    if scenario_choice != "Custom User Sandbox":

        sc_data = PRESET_SCENARIOS[scenario_choice]

        def_type = sc_data["Type"]
        def_air = sc_data["Air temperature [K]"]
        def_proc = sc_data["Process temperature [K]"]
        def_spd = sc_data["Rotational speed [rpm]"]
        def_torq = sc_data["Torque [Nm]"]
        def_wear = sc_data["Tool wear [min]"]

    else:

        def_type = "M"
        def_air = 300.0
        def_proc = 310.0
        def_spd = 1500
        def_torq = 40.0
        def_wear = 80

    c1, c2, c3 = st.columns(3)

    with c1:

        sim_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"],
            index=["L", "M", "H"].index(def_type)
        )

        sim_air = st.number_input(
            "Air Temperature",
            290.0, 310.0, float(def_air)
        )

    with c2:

        sim_proc = st.number_input(
            "Process Temperature",
            300.0, 320.0, float(def_proc)
        )

        sim_spd = st.number_input(
            "Rotational Speed",
            1000, 3200, int(def_spd)
        )

    with c3:

        sim_torq = st.number_input(
            "Torque",
            3.0, 85.0, float(def_torq)
        )

        sim_wear = st.number_input(
            "Tool Wear",
            0, 260, int(def_wear)
        )

    sim_inputs = {
        "Type": sim_type,
        "Air temperature [K]": sim_air,
        "Process temperature [K]": sim_proc,
        "Rotational speed [rpm]": sim_spd,
        "Torque [Nm]": sim_torq,
        "Tool wear [min]": sim_wear
    }

    best_model = models_dict.get(
        "Random Forest",
        next(iter(models_dict.values()))
    )

    sim_result = simulate_machine_operating_point(
        sim_inputs,
        best_model,
        feat_cols
    )

    c1, c2 = st.columns(2)

    with c1:

        fig_gauge = plot_stress_gauge(
            sim_result["failure_probability"],
            sim_result["risk_rating"],
            sim_result["risk_color"]
        )

        st.plotly_chart(fig_gauge, use_container_width=True)

    with c2:

        st.metric(
            "Predicted Failure Probability",
            f"{sim_result['failure_probability_pct']}%"
        )

        st.write(
            "Thermal Gradient:",
            sim_result["delta_t"]
        )

        st.write(
            "Mechanical Power:",
            sim_result["power_kw"]
        )

        if sim_result["triggered_physics_modes"]:

            st.error("Physical Failure Mechanisms Triggered")

            for msg in sim_result["triggered_physics_modes"]:
                st.write(f"- {msg}")

        else:

            st.success("No deterministic physical limits triggered.")


# ==============================================================================
# MODULE 11: MULTI-MACHINE COMPARISON
# ==============================================================================

elif selected_module == "11. Multi-Machine Comparison":

    st.title("🏢 Multi-Machine Fleet Risk Comparison")

    st.markdown(
        "Prioritize machine maintenance queues and compare "
        "machine sensor profiles."
    )

    try:

        ranked_fleet_df, df_stress = prepare_fleet_analysis(
            df_raw,
            models_dict
        )

    except Exception as e:

        st.error(f"Fleet analysis failed: {e}")
        st.stop()

    if ranked_fleet_df.empty:

        st.warning("No machine ranking data is available.")
        st.stop()

    # Priority counts

    priority_col = ranked_fleet_df[
        "Inspection_Priority"
    ].fillna("").astype(str)

    p1_count = int(priority_col.str.contains("Priority 1").sum())
    p2_count = int(priority_col.str.contains("Priority 2").sum())
    p3_count = int(priority_col.str.contains("Priority 3").sum())
    p4_count = int(priority_col.str.contains("Priority 4").sum())

    q1, q2, q3, q4 = st.columns(4)

    q1.metric("Priority 1", p1_count)
    q2.metric("Priority 2", p2_count)
    q3.metric("Priority 3", p3_count)
    q4.metric("Priority 4", p4_count)

    st.markdown("---")

    # Inspection queue

    st.subheader("Top Priority Inspection Queue")

    display_cols = [
        "Risk_Rank",
        "Product ID",
        "Type",
        "Composite_Risk_Score",
        "Failure_Probability_Pct",
        "Tool wear [min]",
        "Inspection_Priority"
    ]

    missing_cols = [
        col for col in display_cols
        if col not in ranked_fleet_df.columns
    ]

    if missing_cols:

        st.error(
            f"Fleet ranking is missing columns: {missing_cols}"
        )
        st.stop()

    st.dataframe(
        ranked_fleet_df[display_cols].head(15).style.format({
            "Composite_Risk_Score": "{:.1f}",
            "Failure_Probability_Pct": "{:.1f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Machine comparison

    st.subheader("Comparative Machine Inspection")

    max_rank = min(20, len(ranked_fleet_df))

    default_ranks = list(
        range(1, min(4, max_rank) + 1)
    )

    selected_asset_ranks = st.multiselect(
        "Select Machine Ranks",
        options=list(range(1, max_rank + 1)),
        default=default_ranks
    )

    if selected_asset_ranks:

        selected_positions = [
            rank - 1 for rank in selected_asset_ranks
        ]

        sub_assets = ranked_fleet_df.iloc[
            selected_positions
        ]

        radar_cols = list(SENSOR_COLS.keys())

        fig_comp = go.Figure()

        mat = df_raw[radar_cols].values

        mins = np.nanmin(mat, axis=0)
        maxs = np.nanmax(mat, axis=0)

        denom = np.where(
            maxs == mins,
            1.0,
            maxs - mins
        )

        radar_palette = [
            "#EF4444", "#F59E0B", "#3B82F6",
            "#06B6D4", "#10B981"
        ]

        for idx, (_, m_row) in enumerate(
            sub_assets.iterrows()
        ):

            vals = (
                m_row[radar_cols].to_numpy(dtype=float) -
                mins
            ) / denom

            vals = list(vals) + [vals[0]]

            labels = [
                SENSOR_COLS[c]["short"]
                for c in radar_cols
            ]

            labels.append(labels[0])

            fig_comp.add_trace(
                go.Scatterpolar(
                    r=vals,
                    theta=labels,
                    name=(
                        f"Rank {m_row['Risk_Rank']}: "
                        f"{m_row['Product ID']}"
                    ),
                    line=dict(
                        color=radar_palette[
                            idx % len(radar_palette)
                        ],
                        width=2
                    ),
                    fill="toself",
                    opacity=0.3
                )
            )

        fig_comp.update_layout(
            template="plotly_dark",
            paper_bgcolor=COLORS["bg_card_secondary"],
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    gridcolor=COLORS["grid"]
                )
            ),
            legend=dict(
                orientation="h",
                y=-0.15
            ),
            height=450
        )

        st.plotly_chart(
            fig_comp,
            use_container_width=True
        )


# ==============================================================================
# MODULE 12: AUTOMATED ENGINEERING REPORT
# ==============================================================================

elif selected_module == "12. Automated Engineering Report":

    st.title("📄 Automated Industrial Reliability Engineering Report")

    st.markdown(
        "Compile and export a PDF report summarizing fleet telemetry, "
        "machine-learning benchmarks, and maintenance priorities."
    )

    total_m = len(df_raw)

    fail_m = (
        int(df_raw[TARGET_COL].sum())
        if TARGET_COL in df_raw.columns else 0
    )

    fail_pct = (
        fail_m / total_m * 100
        if total_m > 0 else 0
    )

    try:

        # Uses the same corrected fleet-analysis pipeline as Module 11.
        ranked_fleet, df_stress = prepare_fleet_analysis(
            df_raw,
            models_dict
        )

    except Exception as e:

        st.error(f"Report preparation failed: {e}")
        st.stop()

    priority_col = ranked_fleet[
        "Inspection_Priority"
    ].fillna("").astype(str)

    p1_units = int(
        priority_col.str.contains("Priority 1").sum()
    )

    fleet_summary = {
        "total_machines": total_m,
        "failure_count": fail_m,
        "failure_rate_pct": fail_pct,
        "critical_queue_count": p1_units
    }

    sensor_stats = compute_sensor_summary(df_raw)

    weib_params = fit_weibull_reliability(
        df_raw["Tool wear [min]"].values,
        failure_mask=df_raw[TARGET_COL].values
    )

    st.subheader("Document Content Preview")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown(
            f"""
            **Document Header**

            - Title: MACHINE FAILURE INTELLIGENCE SYSTEM
            - Scope: Reliability Engineering Audit
            - Dataset: {source_desc}
            - Monitored Assets: {total_m:,}
            - Recorded Failures: {fail_m:,}
            - Failure Rate: {fail_pct:.2f}%
            """
        )

    with c2:

        st.markdown(
            f"""
            **Reliability Findings**

            - Weibull Shape: {weib_params['beta']:.3f}
            - Characteristic Life: {weib_params['eta']:.1f}
            - B10 Life: {weib_params['b10_life']:.1f}
            - Priority 1 Queue: {p1_units}
            """
        )

    st.markdown("---")

    st.subheader("Generate Engineering PDF")

    if st.button(
        "Generate Official Engineering PDF Report",
        type="primary"
    ):

        try:

            with st.spinner("Generating PDF report..."):

                pdf_bytes = generate_pdf_engineering_report(
                    fleet_summary=fleet_summary,
                    sensor_stats_df=sensor_stats,
                    ml_leaderboard_df=leaderboard_df,
                    reliability_metrics=weib_params,
                    top_critical_machines_df=ranked_fleet,
                    dataset_source=source_desc
                )

            if not pdf_bytes:

                st.error("PDF generation returned empty content.")

            else:

                st.success("PDF report generated successfully.")

                st.download_button(
                    label="⬇️ Download Reliability Inspection Report",
                    data=pdf_bytes,
                    file_name="Machine_Failure_Intelligence_Report.pdf",
                    mime="application/pdf"
                )

        except Exception as e:

            st.error(f"PDF generation failed: {e}")
