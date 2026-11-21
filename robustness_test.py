"""
Noise-robustness test, leak-free.

Only the two faults that can be validated on unseen runs are tested:
valve condition (gradient boosting) and pump leakage (logistic regression).
For each fold, the model is trained on the training runs, then Gaussian noise
is added to the held-out runs only and the model is re-scored. Accuracy is
pooled over folds, so the 0% point equals the leak-free accuracy in model.py.

Run from the folder that contains hydraulic_features.csv:
    python3 ../robustness_test.py
"""
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)

df = pd.read_csv("hydraulic_features.csv")
TARGETS = ["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure"]
FEATURE_COLS = [c for c in df.columns if c not in TARGETS + ["stable_flag"]]
X = df[FEATURE_COLS]

CHOSEN = {
    "valve_condition": ("Valve Condition (gradient boosting)", "#ff7f0e",
                        lambda: HistGradientBoostingClassifier(random_state=42)),
    "pump_leakage": ("Pump Leakage (logistic regression)", "#2ca02c",
                     lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))),
}
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]   # fraction of each feature's std. dev.

results = {}
for target, (label, color, make_model) in CHOSEN.items():
    y = df[target]
    runs = (y != y.shift()).cumsum()
    correct = {n: 0 for n in NOISE_LEVELS}
    for train_idx, test_idx in StratifiedGroupKFold(5).split(X, y, runs):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        model = make_model().fit(X_train, y.iloc[train_idx])
        stds = X_train.std().values
        for n in NOISE_LEVELS:
            noisy = X_test + rng.normal(0.0, stds * n, size=X_test.shape) if n > 0 else X_test
            correct[n] += (model.predict(noisy) == y.iloc[test_idx].values).sum()
    results[target] = [correct[n] / len(df) for n in NOISE_LEVELS]
    print(f"{target}: " + ", ".join(
        f"{int(n*100)}%noise->acc={a:.3f}" for n, a in zip(NOISE_LEVELS, results[target])))

fig, ax = plt.subplots(figsize=(8, 6))
for target, (label, color, _) in CHOSEN.items():
    ax.plot([n * 100 for n in NOISE_LEVELS], results[target], marker="o", label=label, color=color, linewidth=2)
    ax.axhline(df[target].value_counts(normalize=True).max(), color=color, linestyle=":", linewidth=1)
ax.set_xlabel("Injected Gaussian noise (% of each feature's std. dev.)")
ax.set_ylabel("Accuracy on unseen runs")
ax.set_title("Model Robustness to Simulated Sensor Noise\n(dotted lines = always guessing the most common level)")
ax.set_ylim(0, 1.05)
ax.legend(loc="lower left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig5_noise_robustness.png", dpi=150)
plt.close()
print("\nSaved: fig5_noise_robustness.png")
