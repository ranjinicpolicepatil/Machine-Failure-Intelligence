
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = PROJECT_DIR / "ai4i2020.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== MACHINE FAILURE EDA REPORT ==========")

# 1. Dataset information
print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Dataset Columns:")
print(df.columns.tolist())

# 3. Missing values
print("\n3. Missing Values:")
print(df.isnull().sum())

# 4. Duplicate records
print("\n4. Duplicate Records:")
print(df.duplicated().sum())

# 5. Failure distribution
print("\n5. Machine Failure Distribution:")
print(df["Machine failure"].value_counts())

# 6. Failure percentage
print("\n6. Failure Percentage:")
print(df["Machine failure"].value_counts(normalize=True) * 100)

# 7. Statistical summary
print("\n7. Statistical Summary:")
print(df.describe())

# 8. Failure type analysis
failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\n8. Failure Type Counts:")
print(df[failure_columns].sum())

# 9. Failure distribution graph
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "failure_distribution.png")
plt.show()

# 10. Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm",
            fmt=".2f")
plt.title("Machine Failure Correlation Heatmap")
plt.tight_layout()
plt.savefig(PROJECT_DIR / "correlation_heatmap.png")
plt.show()

print("\nEDA REPORT COMPLETED SUCCESSFULLY!")
print("Graphs saved in your project folder.")
