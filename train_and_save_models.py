"""
Trains the models the agent and dashboard use, with a leak-free 70/30 split,
and saves them to hydraulic_models.joblib.

Split: whole pump-leakage runs are held out. Any training cycle that shares a
valve run with a held-out cycle is then dropped, so the held-out cycles come
from runs that neither the valve model nor the pump model has seen.

Models (chosen in model.py on unseen runs):
    valve_condition  -> gradient boosting
    pump_leakage     -> logistic regression
    cooler_condition -> logistic regression (cannot be independently validated:
                        each cooler level was run only once)
    accumulator_pressure -> no model (not predictable on unseen runs)

Run from the folder that contains hydraulic_features.csv:
    python3 ../train_and_save_models.py
"""
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

df = pd.read_csv("hydraulic_features.csv")
TARGETS = ["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure"]
FEATURE_COLS = [c for c in df.columns if c not in TARGETS + ["stable_flag"]]


def runs_of(col):
    return (df[col] != df[col].shift()).cumsum()


def new_model(target):
    if target == "valve_condition":
        return HistGradientBoostingClassifier(random_state=42)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))


MODELLED = ["cooler_condition", "valve_condition", "pump_leakage"]
pump_runs, valve_runs = runs_of("pump_leakage"), runs_of("valve_condition")

# 70/30 by whole pump runs; take the first seed whose split has every level on both sides
for seed in range(200):
    tr, te = next(GroupShuffleSplit(1, test_size=0.30, random_state=seed).split(df, groups=pump_runs))
    tr = tr[~np.isin(valve_runs.values[tr], valve_runs.values[te])]   # no shared valve runs
    ok = all(df[t].iloc[tr].nunique() == df[t].nunique() for t in MODELLED) and \
         all(df[t].iloc[te].nunique() == df[t].nunique() for t in ["valve_condition", "pump_leakage"])
    if ok and 0.25 <= len(te) / len(df) <= 0.35:
        break
train, test = df.iloc[tr], df.iloc[te]
print(f"Train: {len(train)} cycles ({len(train)/len(df):.0%})   Held out: {len(test)} cycles "
      f"({len(test)/len(df):.0%})   Dropped to prevent leakage: {len(df)-len(train)-len(test)}\n")

models, importance = {}, {}
print(f"{'Fault':<22}{'Model':<22}{'Held-out accuracy'}")
for target in MODELLED:
    model = new_model(target).fit(train[FEATURE_COLS], train[target])
    acc = accuracy_score(test[target], model.predict(test[FEATURE_COLS]))
    name = "gradient boosting" if target == "valve_condition" else "logistic regression"
    flag = "  (not an independent test: one run per level)" if target == "cooler_condition" else ""
    print(f"{target:<22}{name:<22}{acc:.3f}{flag}")
    models[target] = model
    # Which sensors the model leans on, measured on the held-out cycles
    pi = permutation_importance(model, test[FEATURE_COLS], test[target], n_repeats=5, random_state=42, n_jobs=-1)
    top = pd.Series(pi.importances_mean, index=FEATURE_COLS).sort_values(ascending=False).head(10)
    importance[target] = {k: round(float(v), 4) for k, v in top.items()}

print("\nReliability on unseen runs (5-fold, grouped by each fault's own runs)...")
reliability = {}
for target in ["valve_condition", "pump_leakage"]:
    acc = cross_val_score(new_model(target), df[FEATURE_COLS], df[target],
                          cv=StratifiedGroupKFold(5), groups=runs_of(target)).mean()
    reliability[target] = {
        "validated_accuracy": round(float(acc), 3),
        "trust_level": "high" if acc >= 0.95 else ("moderate" if acc >= 0.85 else "low"),
        "note": "Accuracy measured on runs the model never saw.",
    }
    print(f"{target:<22}{acc:.3f}  ({reliability[target]['trust_level']} trust)")
reliability["cooler_condition"] = {
    "validated_accuracy": None, "trust_level": "unvalidated",
    "note": "Each cooler level was run only once, so accuracy cannot be measured on an independent run. "
            "The prediction is physically plausible (a failing cooler heats the oil) but unproven.",
}
reliability["accumulator_pressure"] = {
    "validated_accuracy": None, "trust_level": "none",
    "note": "No model. On unseen runs every model scored below always guessing the most common level, "
            "so accumulator pressure cannot be diagnosed from these sensor features.",
}

joblib.dump({"models": models, "feature_cols": FEATURE_COLS,
             "reliability": reliability, "importance": importance}, "hydraulic_models.joblib")
test.to_csv("hydraulic_test_cycles.csv", index=False)
print("\nSaved hydraulic_models.joblib and hydraulic_test_cycles.csv")
