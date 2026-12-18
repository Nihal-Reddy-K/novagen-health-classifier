import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "novagen_dataset.csv"
RESULTS_PATH = ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nTarget Distribution:")
print(df["Target"].value_counts())

plt.figure(figsize=(10, 6)) 

sns.countplot(data=df, x="Target")

plt.title("Distribution of Health Classes")
plt.xlabel("Target Class")
plt.ylabel("Number of Individuals")

plt.savefig(RESULTS_PATH / "target_distribution.png")
plt.show()

numeric_features = [
    "Age", "BMI", "Blood_Pressure", "Cholesterol",
    "Glucose_Level", "Heart_Rate", "Sleep_Hours",
    "Exercise_Hours", "Water_Intake", "Stress_Level"
]

df[numeric_features].hist(
    figsize=(14, 10),
    bins=20,
    edgecolor="black"
)

plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()

plt.savefig(RESULTS_PATH / "numeric_distributions.png")
plt.show()

plt.figure(figsize=(14, 10))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(RESULTS_PATH / "correlation_heatmap.png")
plt.show()

features = ["Age", "BMI", "Blood_Pressure", "Cholesterol"]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for feature, ax in zip(features, axes.flatten()):

    sns.boxplot(
        data=df,
        x="Target",
        y=feature,
        ax=ax
    )

    ax.set_title(f"{feature} vs Target")

plt.tight_layout()

plt.savefig(RESULTS_PATH / "feature_comparison.png")
plt.show()

print("\nEDA completed successfully!")