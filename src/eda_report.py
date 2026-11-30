
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("MACHINE FAILURE INTELLIGENCE - EDA")
print("=" * 50)

# 1. Dataset information
print("\n1. DATASET INFORMATION")
print("Shape:", df.shape)
print("Total records:", len(df))
print("Total features:", len(df.columns))

# 2. Statistical summary
print("\n2. STATISTICAL SUMMARY")
print(df.describe().round(2))

# 3. Machine failure analysis
print("\n3. FAILURE ANALYSIS")
failure_counts = df["Machine failure"].value_counts()
print(failure_counts)

failure_rate = df["Machine failure"].mean() * 100
print(f"Failure rate: {failure_rate:.2f}%")

# 4. Machine type analysis
print("\n4. MACHINE TYPE ANALYSIS")
print(df.groupby("Type")["Machine failure"].agg(
    ["count", "sum", "mean"]
).round(4))

# 5. Failure mode analysis
print("\n5. FAILURE MODE COUNTS")
failure_modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]

for mode in failure_modes:
    print(f"{mode}: {df[mode].sum()}")

# 6. Sensor correlation
print("\n6. SENSOR CORRELATION")
sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print(df[sensor_columns].corr().round(3))

# 7. Save torque distribution
plt.figure(figsize=(9, 5))
plt.hist(df["Torque [Nm]"], bins=30, edgecolor="black")
plt.title("Torque Distribution")
plt.xlabel("Torque (Nm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(REPORT_DIR / "torque_distribution.png")
plt.close()

# 8. Save machine failure chart
plt.figure(figsize=(7, 5))
failure_counts.sort_index().plot(
    kind="bar",
    edgecolor="black"
)
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Machines")
plt.tight_layout()
plt.savefig(REPORT_DIR / "failure_distribution.png")
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY")
print("Charts saved in reports folder.")
