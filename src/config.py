"""
MACHINE FAILURE INTELLIGENCE SYSTEM
Configuration, Theme Constants, and Engineering Definitions
"""

APP_TITLE = "MACHINE FAILURE INTELLIGENCE SYSTEM"
APP_SUBTITLE = "Probability-Based Industrial Failure Prediction and Statistical Reliability Analysis"
APP_VERSION = "2.4.0-Enterprise"

# Color Palette: Modern Industrial Dark Navy & Cyber Blue
COLORS = {
    "bg_main": "#0B1120",        # Deep Navy / Dark Slate
    "bg_card": "#1E293B",        # Card / Container Navy
    "bg_card_secondary": "#0F172A",
    "primary": "#3B82F6",        # Royal Industrial Blue
    "accent_cyan": "#06B6D4",    # Electric Cyan
    "accent_purple": "#8B5CF6",  # Indigo Accent
    "success": "#10B981",        # Emerald Operational / Safe
    "warning": "#F59E0B",        # Amber Caution / Degraded
    "danger": "#EF4444",         # Crimson Critical Failure
    "neutral_light": "#F1F5F9",  # Crisp White-Slate
    "neutral_muted": "#94A3B8",  # Slate Gray
    "border": "#334155",         # Border Gray
    "grid": "#1E293B"
}

# Sensor Column Mappings & Engineering Units
SENSOR_COLS = {
    "Air temperature [K]": {
        "short": "Air Temp",
        "unit": "K",
        "desc": "Ambient ambient air temperature measured by factory HVAC telemetry",
        "nominal_range": (295.0, 305.0)
    },
    "Process temperature [K]": {
        "short": "Process Temp",
        "unit": "K",
        "desc": "Operating temperature generated during metal cutting process",
        "nominal_range": (305.0, 315.0)
    },
    "Rotational speed [rpm]": {
        "short": "Rotational Speed",
        "unit": "rpm",
        "desc": "Spindle rotational velocity measured by magnetic optical encoder",
        "nominal_range": (1200.0, 2000.0)
    },
    "Torque [Nm]": {
        "short": "Torque",
        "unit": "Nm",
        "desc": "Mechanical torque exerted by drive motor on workpiece",
        "nominal_range": (15.0, 65.0)
    },
    "Tool wear [min]": {
        "short": "Tool Wear",
        "unit": "min",
        "desc": "Accumulated cutting tool operational wear duration",
        "nominal_range": (0.0, 240.0)
    }
}

# Failure Mode Descriptions (UCI AI4I 2020 Definitions)
FAILURE_MODES = {
    "TWF": {
        "name": "Tool Wear Failure",
        "mechanism": "Occurs when tool wear exceeds wear limit (typically between 200 and 240 minutes) causing surface roughness and tool breakage."
    },
    "HDF": {
        "name": "Heat Dissipation Failure",
        "mechanism": "Occurs when temperature difference (Process Temp - Air Temp) is below 8.6 K and rotational speed is below 1380 rpm."
    },
    "PWF": {
        "name": "Power Failure",
        "mechanism": "Occurs when electrical mechanical power (Torque * Speed) falls outside safe boundaries (< 3500 W or > 9000 W)."
    },
    "OSF": {
        "name": "Overstrain Failure",
        "mechanism": "Occurs when product of Tool Wear and Torque exceeds product threshold (L-type: 11000 min-Nm, M-type: 12000, H-type: 13000)."
    },
    "RNF": {
        "name": "Random Failure",
        "mechanism": "Indicates unmodeled stochastic failure occurring with ~0.1% independent probability during operation."
    }
}

# Target and Leakage Columns
TARGET_COL = "Machine failure"
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
METADATA_COLS = ["UDI", "Product ID"]
CATEGORICAL_COLS = ["Type"]

# Base Feature Columns for Machine Learning
BASE_NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

ENGINEERED_FEATURES = [
    "Temp_Diff_K",       # Process - Air temp
    "Power_kW",          # Mechanical Power
    "Torque_Wear_Ratio"  # Interaction index
]

# Plotly Default Theme Template
PLOTLY_DARK_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "#0B1120",
        "plot_bgcolor": "#0F172A",
        "font": {"color": "#F1F5F9", "family": "Inter, Segoe UI, sans-serif"},
        "colorway": ["#3B82F6", "#06B6D4", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899"],
        "xaxis": {
            "gridcolor": "#1E293B",
            "zerolinecolor": "#334155",
            "linecolor": "#334155"
        },
        "yaxis": {
            "gridcolor": "#1E293B",
            "zerolinecolor": "#334155",
            "linecolor": "#334155"
        },
        "legend": {
            "bgcolor": "rgba(30, 41, 59, 0.7)",
            "bordercolor": "#334155",
            "borderwidth": 1
        }
    }
}
