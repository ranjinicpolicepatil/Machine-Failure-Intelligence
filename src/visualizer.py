"""
Interactive Industrial Visualizations and Plotly Chart Generators (Dark Navy Industrial Theme)
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any, Optional
from src.config import COLORS, PLOTLY_DARK_TEMPLATE


def apply_dark_theme(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """
    Applies consistent dark navy theme, high-contrast typography, and styling to Plotly figure.
    """
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["bg_card_secondary"],
        plot_bgcolor=COLORS["bg_card"],
        title={
            "text": f"<b>{title}</b>" if title else "",
            "font": {"size": 15, "color": COLORS["neutral_light"], "family": "Inter, Segoe UI, sans-serif"},
            "x": 0.02,
            "xanchor": "left"
        },
        height=height,
        margin=dict(l=45, r=30, t=55 if title else 25, b=45),
        font={"color": COLORS["neutral_light"], "family": "Inter, Segoe UI, sans-serif", "size": 11},
        xaxis=dict(
            gridcolor=COLORS["grid"],
            zerolinecolor=COLORS["border"],
            showline=True,
            linecolor=COLORS["border"]
        ),
        yaxis=dict(
            gridcolor=COLORS["grid"],
            zerolinecolor=COLORS["border"],
            showline=True,
            linecolor=COLORS["border"]
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.8)",
            bordercolor=COLORS["border"],
            borderwidth=1,
            font={"size": 10}
        )
    )
    return fig


# 1. Confusion Matrix Heatmap
def plot_confusion_matrix(cm: np.ndarray, title: str = "Test Set Confusion Matrix") -> go.Figure:
    labels = ["Healthy (0)", "Failure (1)"]
    annotations = []
    
    total = np.sum(cm)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = val / total * 100
            status = "TP" if (i == 1 and j == 1) else ("TN" if (i == 0 and j == 0) else ("FP" if (i == 0 and j == 1) else "FN"))
            annotations.append(
                dict(
                    x=labels[j],
                    y=labels[i],
                    text=f"<b>{status}</b><br>{val:,}<br>({pct:.1f}%)",
                    showarrow=False,
                    font=dict(color="#FFFFFF", size=13)
                )
            )

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale=[[0, "#1E293B"], [0.5, "#2563EB"], [1, "#06B6D4"]],
        showscale=False
    ))
    fig.update_layout(
        annotations=annotations,
        xaxis_title="Predicted Operational State",
        yaxis_title="True Empirical State",
        yaxis_autorange="reversed"
    )
    return apply_dark_theme(fig, title, height=360)


# 2. ROC & PR Curves
def plot_roc_pr_curves(fpr, tpr, roc_auc, prec, rec, pr_auc) -> Tuple[go.Figure, go.Figure]:
    # ROC Curve
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        line=dict(color=COLORS["accent_cyan"], width=2.5),
        name=f"ROC Curve (AUC = {roc_auc:.3f})"
    ))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color=COLORS["neutral_muted"], dash="dash", width=1.5),
        name="Random Classifier"
    ))
    fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate (Recall)")
    apply_dark_theme(fig_roc, f"Receiver Operating Characteristic (AUC = {roc_auc:.3f})", height=380)

    # PR Curve
    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(
        x=rec, y=prec,
        mode="lines",
        line=dict(color=COLORS["success"], width=2.5),
        name=f"PR Curve (PR-AUC = {pr_auc:.3f})"
    ))
    fig_pr.update_layout(xaxis_title="Recall (Sensitivity)", yaxis_title="Precision (Positive Predictive Value)")
    apply_dark_theme(fig_pr, f"Precision-Recall Curve (PR-AUC = {pr_auc:.3f})", height=380)

    return fig_roc, fig_pr


# 3. Feature Importance Horizontal Bar
def plot_feature_importance(features: List[str], importances: np.ndarray, title: str = "Model Feature Importances") -> go.Figure:
    sorted_idx = np.argsort(importances)
    fig = go.Figure(go.Bar(
        x=importances[sorted_idx],
        y=[features[i] for i in sorted_idx],
        orientation="h",
        marker=dict(
            color=importances[sorted_idx],
            colorscale=[[0, "#1E3A8A"], [0.5, "#3B82F6"], [1, "#06B6D4"]]
        )
    ))
    fig.update_layout(xaxis_title="Relative Feature Importance", yaxis_title="Sensor / Engineered Feature")
    return apply_dark_theme(fig, title, height=360)


# 4. SHAP Local Attribution Waterfall Bar
def plot_shap_waterfall(shap_df: pd.DataFrame, expected_value: float, pred_prob: float) -> go.Figure:
    top_df = shap_df.head(7).copy().iloc[::-1]
    
    colors_list = [COLORS["danger"] if v > 0 else COLORS["success"] for v in top_df["SHAP Attribution"]]
    
    fig = go.Figure(go.Bar(
        x=top_df["SHAP Attribution"],
        y=top_df["Feature"],
        orientation="h",
        marker=dict(color=colors_list),
        text=[f"{v:+.3f}" for v in top_df["SHAP Attribution"]],
        textposition="outside"
    ))
    fig.add_vline(x=0, line_color=COLORS["neutral_muted"], line_width=1)
    fig.update_layout(
        xaxis_title="SHAP Marginal Contribution to Failure Probability",
        yaxis_title="Feature",
        annotations=[
            dict(
                text=f"Base Fleet Risk: <b>{expected_value:.3f}</b> | Machine Risk: <b>{pred_prob:.3f}</b>",
                showarrow=False,
                xref="paper", yref="paper",
                x=0.0, y=1.12,
                font=dict(color=COLORS["accent_cyan"], size=12)
            )
        ]
    )
    return apply_dark_theme(fig, "Local SHAP Explainer (Feature Contributions)", height=380)


# 5. Correlation Heatmap
def plot_correlation_heatmap(corr_df: pd.DataFrame, title: str = "Sensor Correlation Matrix") -> go.Figure:
    fig = go.Figure(data=go.Heatmap(
        z=corr_df.values,
        x=corr_df.columns,
        y=corr_df.index,
        colorscale=[[0, "#EF4444"], [0.5, "#0F172A"], [1, "#06B6D4"]],
        zmin=-1.0, zmax=1.0,
        text=corr_df.values.round(2),
        texttemplate="%{text}",
        textfont={"size": 11, "color": "#FFFFFF"}
    ))
    fig.update_layout(yaxis_autorange="reversed")
    return apply_dark_theme(fig, title, height=450)


# 6. Pre-Failure Timeline Drift Line Chart
def plot_pre_failure_drift(drift_df: pd.DataFrame, sensor_name: str, unit: str) -> go.Figure:
    fig = go.Figure()
    
    # Confidence ribbon (mean +/- SEM)
    upper = drift_df["mean"] + 1.96 * drift_df["sem"]
    lower = drift_df["mean"] - 1.96 * drift_df["sem"]
    
    fig.add_trace(go.Scatter(
        x=drift_df["Relative_Step"], y=upper,
        mode="lines", line=dict(width=0),
        showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=drift_df["Relative_Step"], y=lower,
        mode="lines", line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(59, 130, 246, 0.18)",
        name="95% Confidence Band"
    ))
    fig.add_trace(go.Scatter(
        x=drift_df["Relative_Step"], y=drift_df["mean"],
        mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2.5),
        marker=dict(size=6, color=COLORS["accent_cyan"]),
        name="Cohort Mean Trajectory"
    ))
    
    # Failure event vertical line at t = 0
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["danger"], line_width=2,
                  annotation_text="Recorded Failure Event (t=0)", annotation_position="top right")
    
    fig.update_layout(
        xaxis_title="Operational Steps Relative to Failure (t = 0)",
        yaxis_title=f"{sensor_name} [{unit}]"
    )
    return apply_dark_theme(fig, f"Pre-Failure Trajectory Analysis: {sensor_name}", height=390)


# 7. K-Means 2D & 3D PCA Scatter
def plot_clusters_2d(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df, x="PC1", y="PC2",
        color="Cluster",
        symbol="Machine failure" if "Machine failure" in df.columns else None,
        hover_data=["UDI", "Type", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"],
        color_discrete_sequence=["#3B82F6", "#06B6D4", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
    )
    fig.update_traces(marker=dict(size=6, opacity=0.85))
    fig.update_layout(xaxis_title="Principal Component 1 (42% Variance)", yaxis_title="Principal Component 2 (28% Variance)")
    return apply_dark_theme(fig, "Operating Regime Clusters (2D PCA Projection)", height=450)


def plot_clusters_3d(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter_3d(
        df, x="PC1", y="PC2", z="PC3",
        color="Cluster",
        hover_data=["UDI", "Type", "Rotational speed [rpm]", "Torque [Nm]"],
        color_discrete_sequence=["#3B82F6", "#06B6D4", "#10B981", "#F59E0B", "#EF4444"]
    )
    fig.update_traces(marker=dict(size=4, opacity=0.8))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["bg_card_secondary"],
        scene=dict(
            xaxis=dict(backgroundcolor=COLORS["bg_card"], gridcolor=COLORS["grid"]),
            yaxis=dict(backgroundcolor=COLORS["bg_card"], gridcolor=COLORS["grid"]),
            zaxis=dict(backgroundcolor=COLORS["bg_card"], gridcolor=COLORS["grid"])
        ),
        margin=dict(l=20, r=20, t=40, b=20),
        height=500
    )
    return fig


# 8. K-Means Cluster Radar / Spider Chart
def plot_cluster_radar(profile_df: pd.DataFrame) -> go.Figure:
    # Sensor columns in profile
    cols = [c for c in profile_df.columns if "Mean" in c]
    clean_labels = [c.replace(" Mean", "") for c in cols]
    
    fig = go.Figure()
    palette = ["#3B82F6", "#06B6D4", "#10B981", "#F59E0B", "#EF4444"]
    
    # Normalize features across clusters for radar comparison [0, 1]
    mat = profile_df[cols].values
    mins = np.min(mat, axis=0)
    maxs = np.max(mat, axis=0)
    denom = np.where(maxs == mins, 1.0, maxs - mins)
    norm_mat = (mat - mins) / denom

    for idx, row in profile_df.iterrows():
        vals = list(norm_mat[idx])
        vals.append(vals[0])  # close loop
        r_labels = clean_labels + [clean_labels[0]]
        
        fig.add_trace(go.Scatterpolar(
            r=vals,
            theta=r_labels,
            fill="toself",
            name=f"{row['Cluster']} (Fail: {row.get('Failure Rate (%)', 0)}%)",
            line=dict(color=palette[idx % len(palette)], width=2),
            opacity=0.65
        ))
        
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["bg_card_secondary"],
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=COLORS["grid"]),
            angularaxis=dict(gridcolor=COLORS["grid"])
        ),
        legend=dict(orientation="h", y=-0.15),
        height=450
    )
    return fig


# 9. Statistical Distribution PDF & CDF
def plot_distribution_pdf(data: np.ndarray, fit_dict: Dict[str, Any], sensor_name: str, unit: str) -> go.Figure:
    fig = go.Figure()
    
    # Empirical Histogram
    fig.add_trace(go.Histogram(
        x=data,
        histnorm="probability density",
        name="Empirical Density",
        marker=dict(color="#1E3A8A", line=dict(color="#3B82F6", width=1)),
        opacity=0.65,
        nbinsx=45
    ))
    
    # Fitted Theoretical PDF Curve
    x_grid = np.linspace(np.min(data), np.max(data), 300)
    try:
        y_pdf = fit_dict["pdf_func"](x_grid)
        fig.add_trace(go.Scatter(
            x=x_grid, y=y_pdf,
            mode="lines",
            line=dict(color=COLORS["accent_cyan"], width=3),
            name=f"Fitted {fit_dict['distribution']} PDF ({fit_dict['param_str']})"
        ))
    except Exception:
        pass
        
    fig.update_layout(
        xaxis_title=f"{sensor_name} [{unit}]",
        yaxis_title="Probability Density f(x)"
    )
    return apply_dark_theme(fig, f"Probability Density Function (PDF): {sensor_name}", height=390)


def plot_distribution_cdf(data: np.ndarray, fit_dict: Dict[str, Any], sensor_name: str, unit: str) -> go.Figure:
    fig = go.Figure()
    
    # Empirical CDF
    sorted_data = np.sort(data)
    ecdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    fig.add_trace(go.Scatter(
        x=sorted_data, y=ecdf,
        mode="lines",
        line=dict(color=COLORS["neutral_muted"], width=1.8),
        name="Empirical CDF"
    ))
    
    # Theoretical CDF
    x_grid = np.linspace(np.min(data), np.max(data), 300)
    try:
        y_cdf = fit_dict["cdf_func"](x_grid)
        fig.add_trace(go.Scatter(
            x=x_grid, y=y_cdf,
            mode="lines",
            line=dict(color=COLORS["success"], width=2.5, dash="dash"),
            name=f"Theoretical {fit_dict['distribution']} CDF"
        ))
    except Exception:
        pass

    fig.update_layout(
        xaxis_title=f"{sensor_name} [{unit}]",
        yaxis_title="Cumulative Probability F(x)",
        yaxis=dict(range=[0, 1.05])
    )
    return apply_dark_theme(fig, f"Cumulative Distribution Function (CDF): {sensor_name}", height=390)


# 10. Weibull Reliability & Hazard Curves
def plot_weibull_curves(curves_df: pd.DataFrame, beta: float, eta: float, b10: float) -> go.Figure:
    fig = go.Figure()
    
    # Reliability R(t)
    fig.add_trace(go.Scatter(
        x=curves_df["Operating Time [min]"],
        y=curves_df["Reliability R(t)"],
        mode="lines",
        name=f"Reliability R(t) = exp(-(t/{eta:.1f})^{beta:.2f})",
        line=dict(color=COLORS["success"], width=3)
    ))
    
    # Cumulative Failure F(t)
    fig.add_trace(go.Scatter(
        x=curves_df["Operating Time [min]"],
        y=curves_df["Failure Probability F(t)"],
        mode="lines",
        name="Cumulative Failure F(t) = 1 - R(t)",
        line=dict(color=COLORS["danger"], width=2.5, dash="dot")
    ))
    
    # Hazard Rate lambda(t) (Secondary axis)
    fig.add_trace(go.Scatter(
        x=curves_df["Operating Time [min]"],
        y=curves_df["Hazard Rate Scaled"],
        mode="lines",
        name="Instantaneous Hazard Rate λ(t)",
        line=dict(color=COLORS["accent_cyan"], width=2, dash="dash")
    ))
    
    # B10 Life Marker
    fig.add_vline(x=b10, line_dash="dash", line_color=COLORS["warning"], line_width=1.8,
                  annotation_text=f"B10 Life: {b10:.1f} min", annotation_position="top right")

    fig.update_layout(
        xaxis_title="Operating Tool Wear Time [min]",
        yaxis_title="Probability [0.0 - 1.0]",
        yaxis=dict(range=[0, 1.05])
    )
    return apply_dark_theme(fig, f"Weibull Reliability & Survival Curves (β = {beta:.3f}, η = {eta:.1f} min)", height=420)


# 11. Change-Point Detection CUSUM Chart
def plot_change_points(series: np.ndarray, change_indices: List[int], sensor_name: str, unit: str) -> go.Figure:
    fig = go.Figure()
    indices = np.arange(len(series))
    
    fig.add_trace(go.Scatter(
        x=indices, y=series,
        mode="lines",
        name=f"Observed {sensor_name}",
        line=dict(color=COLORS["primary"], width=1.5)
    ))
    
    if change_indices:
        fig.add_trace(go.Scatter(
            x=change_indices,
            y=series[change_indices],
            mode="markers",
            name=f"Detected Change Points ({len(change_indices)} pts)",
            marker=dict(symbol="x", size=10, color=COLORS["danger"], line=dict(width=2))
        ))
        
    fig.update_layout(
        xaxis_title="Sequential Observation Index",
        yaxis_title=f"{sensor_name} [{unit}]"
    )
    return apply_dark_theme(fig, f"Statistical Change-Point Detection: {sensor_name}", height=380)


# 12. Stress Gauge Meter
def plot_stress_gauge(prob_val: float, rating: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_val * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"<b>{rating}</b>", "font": {"size": 14, "color": color}},
        number={"suffix": "%", "font": {"size": 34, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": COLORS["border"]},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": COLORS["bg_card"],
            "borderwidth": 1,
            "bordercolor": COLORS["border"],
            "steps": [
                {"range": [0, 30], "color": "rgba(16, 185, 129, 0.25)"},
                {"range": [30, 65], "color": "rgba(245, 158, 11, 0.25)"},
                {"range": [65, 100], "color": "rgba(239, 68, 68, 0.25)"}
            ],
            "threshold": {
                "line": {"color": COLORS["danger"], "width": 3},
                "thickness": 0.8,
                "value": 65
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor=COLORS["bg_card_secondary"],
        height=260,
        margin=dict(l=30, r=30, t=40, b=20)
    )
    return fig
