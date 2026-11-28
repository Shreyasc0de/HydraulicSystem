"""
Leak-free model comparison for each fault type.

Why the split is done this way
------------------------------
The rig held each fault setting for a long stretch of consecutive cycles
(a "run"), and consecutive cycles are nearly identical. If cycles from the
same run land in both train and test, the model can score well by recognising
the run instead of the fault. So each fault is evaluated with cross-validation
GROUPED BY THAT FAULT'S OWN RUNS: every test cycle comes from a run the model
never saw during training.

A fault can only be validated this way if every level was run at least twice.

Run from the folder that contains hydraulic_features.csv:
    python3 ../model.py
"""
import warnings
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

warnings.filterwarnings("ignore")

df = pd.read_csv("hydraulic_features.csv")
TARGETS = ["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure"]
FEATURE_COLS = [c for c in df.columns if c not in TARGETS + ["stable_flag"]]
X = df[FEATURE_COLS]


def make_models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42)),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "GradBoost": HistGradientBoostingClassifier(random_state=42),
    }


summary = {}
for target in TARGETS:
    y = df[target]
    runs = (y != y.shift()).cumsum()                      # consecutive cycles with the same setting
    runs_per_level = df.groupby(runs)[target].first().value_counts().sort_index()
    majority = y.value_counts(normalize=True).max()

    # What a plain random split would report (leaky, shown only for contrast)
    leaky = cross_val_score(make_models()["RandomForest"], X, y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean()

    print(f"\n{'='*64}\nTARGET: {target}\n{'='*64}")
    print(f"Runs: {runs.nunique()}   runs per level: {runs_per_level.to_dict()}")
    print(f"Majority-class baseline: {majority:.3f}   Random-split RF (leaky): {leaky:.3f}")

    if runs_per_level.min() < 2:
        print("CANNOT BE VALIDATED: each level was run only once, so there is no "
              "independent run to test on. Any score here would measure 'which stretch "
              "of the experiment is this', not the fault.")
        summary[target] = {"leaky": leaky, "majority": majority, "scores": None}
        continue

    cv = StratifiedGroupKFold(n_splits=min(5, int(runs_per_level.min())))
    scores = {}
    for name, model in make_models().items():
        pred = cross_val_predict(model, X, y, cv=cv, groups=runs)
        scores[name] = {
            "acc": accuracy_score(y, pred),
            "bal_acc": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, average="macro"),
            "pred": pred,
        }
        print(f"{name:<13}-> acc: {scores[name]['acc']:.3f}, "
              f"balanced_acc: {scores[name]['bal_acc']:.3f}, F1_macro: {scores[name]['f1']:.3f}")

    best = max(scores, key=lambda k: scores[k]["acc"])
    print(f"\nBest: {best}. Classification report (cycles from unseen runs):")
    print(classification_report(y, scores[best]["pred"], zero_division=0))
    summary[target] = {"leaky": leaky, "majority": majority, "scores": scores, "best": best}

print("\n\n" + "="*64 + "\nSUMMARY (accuracy on runs the model never saw)\n" + "="*64)
print(f"{'Target':<22}{'Leaky RF':<10}{'Baseline':<10}{'LogReg':<9}{'RF':<9}{'GradBoost':<11}{'Verdict'}")
for target in TARGETS:
    s = summary[target]
    if s["scores"] is None:
        print(f"{target:<22}{s['leaky']:<10.3f}{s['majority']:<10.3f}{'-':<9}{'-':<9}{'-':<11}cannot be validated")
        continue
    sc = s["scores"]
    best_acc = sc[s["best"]]["acc"]
    verdict = f"use {s['best']}" if best_acc > s["majority"] + 0.05 else "not predictable (no better than baseline)"
    print(f"{target:<22}{s['leaky']:<10.3f}{s['majority']:<10.3f}{sc['LogReg']['acc']:<9.3f}"
          f"{sc['RandomForest']['acc']:<9.3f}{sc['GradBoost']['acc']:<11.3f}{verdict}")

# Save the summary for the analytics dashboard (dashboard1.py, Models tab)
rows = []
for target in TARGETS:
    s = summary[target]
    sc = s["scores"]
    rows.append({
        "target": target,
        "leaky_random_split_rf": round(s["leaky"], 4),
        "majority_baseline": round(s["majority"], 4),
        "logreg": None if sc is None else round(sc["LogReg"]["acc"], 4),
        "random_forest": None if sc is None else round(sc["RandomForest"]["acc"], 4),
        "grad_boost": None if sc is None else round(sc["GradBoost"]["acc"], 4),
        "best": None if sc is None else s["best"],
        "validated": sc is not None,
    })
pd.DataFrame(rows).to_csv("model_results.csv", index=False)
print("\nSaved model_results.csv")
