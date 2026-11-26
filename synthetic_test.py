"""
Synthetic data test: do the models still work on new, synthetic cycles?

For every valve x pump x cooler combination that exists in the data, builds synthetic cycles
from real cycles with that combination plus Gaussian noise, runs the trained models on them,
and measures how often each model recovers the condition that was set.

Two sources are compared:
  held-out  cycles from runs the valve and pump models never saw (the fair test)
  training  cycles the models were trained on (a sanity check only)

Run from the folder that contains hydraulic_models.joblib (after train_and_save_models.py):
    python3 ../synthetic_test.py
Saves synthetic_test_results.csv and fig6_synthetic_test.png.
"""
import warnings
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import agent_tools as a

warnings.filterwarnings("ignore")
NOISE = [0.0, 0.05, 0.10, 0.20, 0.30]
PER_COMBO = 20                       # synthetic cycles per condition combination
FAULTS = ["valve_condition", "pump_leakage", "cooler_condition"]
NAMES = {"valve_condition": "Valve", "pump_leakage": "Pump leakage", "cooler_condition": "Cooler"}

combos = (a.TEST_CYCLES[["valve_condition", "pump_leakage", "cooler_condition"]]
          .drop_duplicates().sort_values(["valve_condition", "pump_leakage", "cooler_condition"]))
print(f"{len(combos)} condition combinations, {PER_COMBO} synthetic cycles each, "
      f"{len(NOISE)} noise levels, 2 sources\n")

rows = []
for source in ["heldout", "train"]:
    for noise in NOISE:
        parts = []
        for k, (v, p, c) in enumerate(combos.itertuples(index=False)):
            syn = a.make_synthetic(PER_COMBO, v, p, c, noise, seed=100 + k, source=source)
            if not syn.empty:
                parts.append(syn)
        data = pd.concat(parts, ignore_index=True)
        res = {"source": source, "noise": noise, "cycles": len(data)}
        for f in FAULTS:
            pred = a.MODELS[f].predict(data[a.FEATURE_COLS])
            res[f] = float((pred.astype(int) == data[f].astype(int).values).mean())
        rows.append(res)
        print(f"{source:<8} noise {noise:>4.0%}  " + "  ".join(f"{NAMES[f]} {res[f]:.1%}" for f in FAULTS)
              + f"   ({len(data)} cycles)")

df = pd.DataFrame(rows)
df.to_csv("synthetic_test_results.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5.5))
colors = {"valve_condition": "#ff7f0e", "pump_leakage": "#2ca02c", "cooler_condition": "#1f77b4"}
for f in FAULTS:
    for source, style in [("heldout", "-"), ("train", ":")]:
        d = df[df.source == source]
        ax.plot(d.noise * 100, d[f], style, marker="o" if source == "heldout" else None,
                color=colors[f], linewidth=2 if source == "heldout" else 1.2,
                label=f"{NAMES[f]} ({'held-out based' if source == 'heldout' else 'training based'})")
ax.set_xlabel("Noise added to synthetic cycles (% of each feature's std. dev.)")
ax.set_ylabel("Share of synthetic cycles where the model recovers the set condition")
ax.set_title("Synthetic data test: models on new synthetic cycles\n(solid = built from held-out cycles, the fair test)")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig("fig6_synthetic_test.png", dpi=150)
print("\nSaved synthetic_test_results.csv and fig6_synthetic_test.png")
print("Note: cooler cannot be validated on independent runs, so its held-out result is not an independent test.")
