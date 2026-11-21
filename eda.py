import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 130

df = pd.read_csv("hydraulic_features.csv")

LABELS = ["cooler_condition", "valve_condition", "pump_leakage",
          "accumulator_pressure", "stable_flag"]
LABEL_NAMES = {
    "cooler_condition": "Cooler Condition",
    "valve_condition": "Valve Condition",
    "pump_leakage": "Internal Pump Leakage",
    "accumulator_pressure": "Accumulator Pressure (bar)",
}

# ---------------------------------------------------------------
# 1. Distribution of each fault label
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.flat, ["cooler_condition", "valve_condition",
                                 "pump_leakage", "accumulator_pressure"]):
    counts = df[col].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#3b6ea5")
    ax.set_title(LABEL_NAMES[col])
    ax.set_ylabel("Number of cycles")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 15, str(v), ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("fig1_fault_label_distributions.png")
plt.close()

# ---------------------------------------------------------------
# 2. Extracted pressure/temperature features by fault condition (box plots)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
sns.boxplot(data=df, x="cooler_condition", y="TS1_mean", ax=axes[0],
            order=sorted(df["cooler_condition"].unique()), palette="Blues")
axes[0].set_title("TS1 Mean Temperature by Cooler Condition")
axes[0].set_xlabel("Cooler Condition (3=near failure, 100=full efficiency)")
axes[0].set_ylabel("TS1 Mean Temperature")

sns.boxplot(data=df, x="valve_condition", y="PS2_mean", ax=axes[1],
            order=sorted(df["valve_condition"].unique()), palette="Oranges")
axes[1].set_title("PS2 Mean Pressure by Valve Condition")
axes[1].set_xlabel("Valve Condition (% opening)")
axes[1].set_ylabel("PS2 Mean Pressure")
plt.tight_layout()
plt.savefig("fig2_boxplots_by_fault.png")
plt.close()

# ---------------------------------------------------------------
# 3. Correlation heatmap of extracted features (means only, to keep readable)
# ---------------------------------------------------------------
mean_cols = [c for c in df.columns if c.endswith("_mean")]
corr = df[mean_cols].corr()
plt.figure(figsize=(11, 9))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True,
            xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap of Sensor Mean Features")
plt.tight_layout()
plt.savefig("fig3_correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------------
# 4. Vibration vs. pump leakage
# ---------------------------------------------------------------
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="pump_leakage", y="VS1_mean", palette="Greens")
plt.title("VS1 Mean Vibration by Pump Leakage Severity")
plt.xlabel("Pump Leakage (0=none, 1=weak, 2=severe)")
plt.ylabel("VS1 Mean Vibration")
plt.tight_layout()
plt.savefig("fig4_vibration_vs_pump_leakage.png")
plt.close()

# ---------------------------------------------------------------
# Print summary numbers for the writeup
# ---------------------------------------------------------------
print("=== Fault label distributions ===")
for col in ["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure", "stable_flag"]:
    print(col, dict(df[col].value_counts().sort_index()))

print("\n=== Top correlations with TS1_mean (temperature) ===")
print(corr["TS1_mean"].sort_values(ascending=False).head(6))

print("\n=== Top correlations with PS2_mean (pressure) ===")
print(corr["PS2_mean"].sort_values(ascending=False).head(6))

print("\n=== VS1_mean by pump_leakage group means ===")
print(df.groupby("pump_leakage")["VS1_mean"].agg(["mean", "std", "count"]))

print("\nSaved: fig1_fault_label_distributions.png, fig2_boxplots_by_fault.png, "
      "fig3_correlation_heatmap.png, fig4_vibration_vs_pump_leakage.png")
