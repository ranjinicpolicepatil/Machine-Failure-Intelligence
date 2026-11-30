"""
Automated Industrial Engineering Report Generation (PDF Export via ReportLab)
"""

import io
import datetime
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)


def generate_pdf_engineering_report(
    fleet_summary: Dict[str, Any],
    sensor_stats_df: pd.DataFrame,
    ml_leaderboard_df: pd.DataFrame,
    reliability_metrics: Dict[str, Any],
    top_critical_machines_df: pd.DataFrame,
    dataset_source: str = "UCI AI4I 2020 Predictive Maintenance Dataset"
) -> bytes:
    """
    Compiles a comprehensive, professional engineering reliability inspection report in PDF format.
    Returns raw PDF bytes for immediate browser download.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    
    # Custom Industrial Styling
    primary_color = colors.HexColor("#0F2942")
    secondary_color = colors.HexColor("#1E3A8A")
    accent_blue = colors.HexColor("#2563EB")
    danger_color = colors.HexColor("#B91C1C")
    dark_gray = colors.HexColor("#334155")
    light_bg = colors.HexColor("#F8FAFC")
    border_color = colors.HexColor("#CBD5E1")

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=primary_color,
        alignment=0
    )
    
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=secondary_color,
        alignment=0
    )

    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=primary_color,
        spaceBefore=10,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=dark_gray
    )

    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#64748B")
    )

    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=1
    )

    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=dark_gray,
        alignment=1
    )

    elements = []

    # 1. Document Header & Metadata Banner
    elements.append(Paragraph("MACHINE FAILURE INTELLIGENCE SYSTEM", title_style))
    elements.append(Paragraph("PROBABILITY-BASED INDUSTRIAL FAILURE PREDICTION & RELIABILITY AUDIT", subtitle_style))
    elements.append(Spacer(1, 6))
    
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    meta_text = f"<b>Generated:</b> {now_str} &nbsp;|&nbsp; <b>Data Source:</b> {dataset_source} &nbsp;|&nbsp; <b>Classification:</b> Operational Reliability Directive"
    elements.append(Paragraph(meta_text, meta_style))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=accent_blue, spaceBefore=4, spaceAfter=10))

    # 2. Executive Fleet Overview Cards (Table format)
    elements.append(Paragraph("1. EXECUTIVE FLEET HEALTH OVERVIEW", h1_style))
    
    kpi_data = [
        [
            Paragraph("<b>Total Monitored Machines</b>", table_header_style),
            Paragraph("<b>Recorded Failure Count</b>", table_header_style),
            Paragraph("<b>Fleet Failure Rate</b>", table_header_style),
            Paragraph("<b>Urgent Action Queue (P1)</b>", table_header_style)
        ],
        [
            Paragraph(f"<font size=11><b>{fleet_summary.get('total_machines', 0):,}</b></font>", table_cell_style),
            Paragraph(f"<font size=11 color='#B91C1C'><b>{fleet_summary.get('failure_count', 0):,}</b></font>", table_cell_style),
            Paragraph(f"<font size=11><b>{fleet_summary.get('failure_rate_pct', 0.0):.2f}%</b></font>", table_cell_style),
            Paragraph(f"<font size=11 color='#B91C1C'><b>{fleet_summary.get('critical_queue_count', 0)} Units</b></font>", table_cell_style)
        ]
    ]
    kpi_table = Table(kpi_data, colWidths=[135, 135, 135, 135])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), secondary_color),
        ("BACKGROUND", (0, 1), (-1, 1), light_bg),
        ("BOX", (0, 0), (-1, -1), 1, border_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(kpi_table)
    elements.append(Spacer(1, 10))

    # 3. Sensor Statistical Baseline Table
    elements.append(Paragraph("2. SENSOR TELEMETRY STATISTICAL BASELINE", h1_style))
    if not sensor_stats_df.empty:
        stat_headers = ["Sensor", "Unit", "Mean", "Std Dev", "Median", "IQR", "Min", "Max"]
        stat_rows = [[Paragraph(f"<b>{h}</b>", table_header_style) for h in stat_headers]]
        for _, r in sensor_stats_df.iterrows():
            stat_rows.append([
                Paragraph(str(r.get("Sensor", "")), table_cell_style),
                Paragraph(str(r.get("Unit", "")), table_cell_style),
                Paragraph(f"{r.get('Mean', 0):.1f}", table_cell_style),
                Paragraph(f"{r.get('Std Dev', 0):.1f}", table_cell_style),
                Paragraph(f"{r.get('Median', 0):.1f}", table_cell_style),
                Paragraph(f"{r.get('IQR', 0):.1f}", table_cell_style),
                Paragraph(f"{r.get('Min', 0):.1f}", table_cell_style),
                Paragraph(f"{r.get('Max', 0):.1f}", table_cell_style)
            ])
        stat_table = Table(stat_rows, colWidths=[120, 40, 60, 60, 60, 60, 70, 70])
        stat_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), primary_color),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
            ("BOX", (0, 0), (-1, -1), 0.5, border_color),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        elements.append(stat_table)
    elements.append(Spacer(1, 10))

    # 4. Machine Learning Predictive Benchmark
    elements.append(Paragraph("3. PREDICTIVE MACHINE LEARNING PERFORMANCE BENCHMARK", h1_style))
    if not ml_leaderboard_df.empty:
        ml_headers = ["Model Architecture", "PR-AUC", "ROC-AUC", "F1-Score", "Recall", "Precision", "False Alarms"]
        ml_rows = [[Paragraph(f"<b>{h}</b>", table_header_style) for h in ml_headers]]
        for _, r in ml_leaderboard_df.iterrows():
            ml_rows.append([
                Paragraph(f"<b>{r.get('Model Architecture', '')}</b>", table_cell_style),
                Paragraph(f"{r.get('PR-AUC (Avg Prec)', 0):.3f}", table_cell_style),
                Paragraph(f"{r.get('ROC-AUC', 0):.3f}", table_cell_style),
                Paragraph(f"{r.get('F1-Score', 0):.3f}", table_cell_style),
                Paragraph(f"{r.get('Recall (Sensitivity)', 0):.3f}", table_cell_style),
                Paragraph(f"{r.get('Precision', 0):.3f}", table_cell_style),
                Paragraph(str(r.get("False Alarms (FP)", 0)), table_cell_style)
            ])
        ml_table = Table(ml_rows, colWidths=[140, 65, 65, 65, 65, 65, 75])
        ml_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), secondary_color),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
            ("BOX", (0, 0), (-1, -1), 0.5, border_color),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        elements.append(ml_table)
    elements.append(Spacer(1, 10))

    # 5. Reliability Engineering Analysis (Weibull)
    elements.append(Paragraph("4. WEIBULL SURVIVAL & LIFETIME RELIABILITY PARAMETERS", h1_style))
    weib_data = [
        [
            Paragraph("<b>Parameter / Metric</b>", table_header_style),
            Paragraph("<b>Estimated Value</b>", table_header_style),
            Paragraph("<b>Industrial Reliability Interpretation</b>", table_header_style)
        ],
        [
            Paragraph("Weibull Shape Parameter (β)", table_cell_style),
            Paragraph(f"<b>{reliability_metrics.get('beta', 0):.3f}</b>", table_cell_style),
            Paragraph(f"{reliability_metrics.get('phase', 'Wear-Out')}: {reliability_metrics.get('phase_desc', '')}", table_cell_style)
        ],
        [
            Paragraph("Characteristic Life (η)", table_cell_style),
            Paragraph(f"<b>{reliability_metrics.get('eta', 0):.1f} min</b>", table_cell_style),
            Paragraph("Operating life by which 63.2% of tool population is projected to fail.", table_cell_style)
        ],
        [
            Paragraph("Mean Time to Failure (MTTF)", table_cell_style),
            Paragraph(f"<b>{reliability_metrics.get('mttf', 0):.1f} min</b>", table_cell_style),
            Paragraph("Expected statistical mean operational lifetime across active cutting tools.", table_cell_style)
        ],
        [
            Paragraph("B10 Replacement Threshold", table_cell_style),
            Paragraph(f"<font color='#B91C1C'><b>{reliability_metrics.get('b10_life', 0):.1f} min</b></font>", table_cell_style),
            Paragraph("Recommended preventive replacement time: 10% fleet cumulative failure threshold.", table_cell_style)
        ]
    ]
    weib_table = Table(weib_data, colWidths=[150, 100, 290])
    weib_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary_color),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
        ("BOX", (0, 0), (-1, -1), 0.5, border_color),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    elements.append(weib_table)
    elements.append(Spacer(1, 10))

    # 6. Priority Inspection Queue (Top Critical Machines)
    elements.append(Paragraph("5. PRIORITIZED FLEET MAINTENANCE QUEUE (TOP 8 CRITICAL UNITS)", h1_style))
    if not top_critical_machines_df.empty:
        q_headers = ["Rank", "Product ID", "Type", "Risk Score", "P(Failure)", "Stress", "Priority Status"]
        q_rows = [[Paragraph(f"<b>{h}</b>", table_header_style) for h in q_headers]]
        for idx, (_, r) in enumerate(top_critical_machines_df.head(8).iterrows()):
            q_rows.append([
                Paragraph(str(r.get("Risk_Rank", idx + 1)), table_cell_style),
                Paragraph(f"<b>{r.get('Product ID', '')}</b>", table_cell_style),
                Paragraph(str(r.get("Type", "")), table_cell_style),
                Paragraph(f"<b>{r.get('Composite_Risk_Score', 0):.1f}</b>", table_cell_style),
                Paragraph(f"{r.get('Failure_Probability_Pct', 0):.1f}%", table_cell_style),
                Paragraph(f"{r.get('Cumulative_Stress_Index', 0):.1f}", table_cell_style),
                Paragraph(f"<font color='#B91C1C'><b>{r.get('Inspection_Priority', 'P1')}</b></font>", table_cell_style)
            ])
        q_table = Table(q_rows, colWidths=[35, 75, 40, 65, 65, 55, 205])
        q_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), danger_color),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
            ("BOX", (0, 0), (-1, -1), 0.5, border_color),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, border_color),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        elements.append(q_table)
    elements.append(Spacer(1, 12))

    # 7. Prescriptive Engineering Action Directives
    elements.append(Paragraph("6. PRESCRIPTIVE ENGINEERING RECOMMENDATIONS & SIGN-OFF", h1_style))
    rec_text = """
    <b>1. Immediate Interventions:</b> All machines categorized under Priority 1 require immediate operational shutdown and spindle examination to mitigate catastrophic overstrain or bearing seizure.<br/>
    <b>2. Tool Wear Management:</b> Enforce tool replacement at or before the <b>B10 limit</b> to eliminate tool breakage failures (TWF).<br/>
    <b>3. Coolant Maintenance:</b> Inspect factory heat exchangers on units exhibiting thermal differentials below <b>8.6 K</b> to eliminate heat dissipation failure (HDF) risks.
    """
    elements.append(Paragraph(rec_text, body_style))
    elements.append(Spacer(1, 15))

    # Sign-off block
    sig_data = [
        [
            Paragraph("<b>Chief Reliability Engineer:</b> ___________________________", body_style),
            Paragraph("<b>Plant Maintenance Director:</b> ___________________________", body_style)
        ],
        [
            Paragraph("<b>Signature:</b> ____________________ &nbsp; <b>Date:</b> _________", body_style),
            Paragraph("<b>Signature:</b> ____________________ &nbsp; <b>Date:</b> _________", body_style)
        ]
    ]
    sig_table = Table(sig_data, colWidths=[270, 270])
    sig_table.setStyle(TableStyle([
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(sig_table)

    # Build PDF document
    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()
