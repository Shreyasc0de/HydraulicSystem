"""
Drop-in experiments: put a .py file in the `experiments/` folder (next to this file)
and the agent and the dashboard can list it, run it and report its results.

An experiment file is plain Python. It needs NAME and DESCRIPTION, plus ONE of:

  make_model(target)   return an untrained scikit-learn classifier. The runner tests it the
                       same leak-free way as model.py (5-fold, grouped by each fault's own
                       runs) and compares it with our models.
  run(ctx)             do any analysis. Return a dict with "summary" (text) and optionally
                       "table" (a DataFrame or list of dicts) and "figure" (a matplotlib figure).

Files starting with "_" are skipped (see experiments/_template.py).

Only files placed in the folder on this computer are run. They run as normal Python with
your permissions, so only add files you trust.
"""
import importlib.util
import json
import os
import time
import traceback
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.join(HERE, "experiments")
RESULTS_DIR = os.path.join(EXP_DIR, "results")

TARGETS = ["valve_condition", "pump_leakage", "accumulator_pressure"]   # cooler: one run per level
TARGET_NAMES = {"valve_condition": "Valve", "pump_leakage": "Pump leakage",
                "accumulator_pressure": "Accumulator", "cooler_condition": "Cooler"}

# Our models, leak-free 5-fold accuracy from model.py, for comparison
BASELINE = {
    "valve_condition": {"best_model": "Gradient boosting", "accuracy": 0.911, "f1_macro": 0.894},
    "pump_leakage": {"best_model": "Logistic regression", "accuracy": 0.964, "f1_macro": 0.951},
    "accumulator_pressure": {"best_model": "none (not predictable)", "accuracy": 0.131, "f1_macro": 0.132},
}


def _slug(path):
    return os.path.splitext(os.path.basename(path))[0]


def _files():
    if not os.path.isdir(EXP_DIR):
        return []
    return sorted(os.path.join(EXP_DIR, f) for f in os.listdir(EXP_DIR)
                  if f.endswith(".py") and not f.startswith("_"))


def _load(path):
    spec = importlib.util.spec_from_file_location(f"experiment_{_slug(path)}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _context():
    df = pd.read_csv("hydraulic_features.csv")
    labels = ["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure"]
    feats = [c for c in df.columns if c not in labels + ["stable_flag"]]

    def runs_of(target):
        return (df[target] != df[target].shift()).cumsum()

    return {"df": df, "features": feats, "labels": labels, "runs_of": runs_of,
            "baseline": BASELINE, "evaluate": lambda make_model: evaluate(make_model, df, feats, runs_of)}


def evaluate(make_model, df, feats, runs_of):
    """Leak-free test of a classifier factory on every testable fault (same method as model.py)."""
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score, f1_score
    rows = []
    for t in TARGETS:
        y = df[t]
        pred = cross_val_predict(make_model(t), df[feats], y, cv=StratifiedGroupKFold(5), groups=runs_of(t))
        acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
        b = BASELINE[t]
        rows.append({"fault": TARGET_NAMES[t], "accuracy": round(acc, 3), "f1_macro": round(f1, 3),
                     "our_best_model": b["best_model"], "our_accuracy": b["accuracy"],
                     "difference": round(acc - b["accuracy"], 3)})
    return pd.DataFrame(rows)


def list_experiments() -> list:
    """Every experiment file, with its description and when it last ran."""
    out = []
    for path in _files():
        slug, info = _slug(path), {"name": _slug(path), "file": os.path.basename(path)}
        try:
            mod = _load(path)
            info["title"] = getattr(mod, "NAME", slug)
            info["description"] = getattr(mod, "DESCRIPTION", "")
            info["kind"] = "model" if hasattr(mod, "make_model") else ("analysis" if hasattr(mod, "run") else "invalid")
        except Exception as err:
            info.update(title=slug, description="", kind="invalid", error=f"Could not load: {err}")
        res = load_result(slug)
        info["last_run"] = res.get("ran_at") if res else None
        info["outdated"] = bool(res) and res.get("file_mtime") != os.path.getmtime(path)
        out.append(info)
    return out


def run_experiment(name: str) -> dict:
    """Runs one experiment file and saves its results (summary, table, figure)."""
    path = os.path.join(EXP_DIR, f"{_slug(name)}.py")
    if not os.path.exists(path):
        return {"error": f"No experiment named '{name}'. Available: {[e['name'] for e in list_experiments()]}"}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    slug, t0 = _slug(path), time.time()
    result = {"name": slug, "file": os.path.basename(path), "ran_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "file_mtime": os.path.getmtime(path)}
    try:
        warnings.filterwarnings("ignore")
        mod = _load(path)
        result["title"] = getattr(mod, "NAME", slug)
        ctx = _context()
        if hasattr(mod, "make_model"):
            table = ctx["evaluate"](mod.make_model)
            better = table[table["difference"] > 0.005]["fault"].tolist()
            result["summary"] = (f"{result['title']} tested leak-free (5-fold, grouped by runs). "
                                 + "; ".join(f"{r.fault}: {r.accuracy:.1%} vs our {r.our_accuracy:.1%}"
                                             for r in table.itertuples())
                                 + (f". Beats our model on: {', '.join(better)}." if better
                                    else ". Does not beat our models on any fault."))
            fig = None
        elif hasattr(mod, "run"):
            out = mod.run(ctx) or {}
            result["summary"] = str(out.get("summary", ""))
            table = out.get("table")
            table = pd.DataFrame(table) if table is not None else None
            fig = out.get("figure")
        else:
            return {"error": f"{os.path.basename(path)} defines neither make_model(target) nor run(ctx)."}
        result["table"] = table.round(4).to_dict("records") if table is not None else []
        if fig is not None:
            fig_path = os.path.join(RESULTS_DIR, f"{slug}.png")
            fig.savefig(fig_path, dpi=130, bbox_inches="tight")
            result["figure"] = os.path.basename(fig_path)     # stored relative to the results folder
    except Exception as err:
        result["error"] = f"{type(err).__name__}: {err}"
        result["traceback"] = traceback.format_exc()[-1500:]
    result["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS_DIR, f"{slug}.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    return result


def load_result(name: str) -> dict:
    p = os.path.join(RESULTS_DIR, f"{_slug(name)}.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        r = json.load(f)
    if r.get("figure"):
        r["figure"] = os.path.join(RESULTS_DIR, os.path.basename(r["figure"]))
    return r


def get_experiment_results(name: str = "") -> dict:
    """Saved results of one experiment (or all), without re-running anything."""
    names = [_slug(name)] if name else [e["name"] for e in list_experiments()]
    out = {}
    for n in names:
        r = load_result(n)
        out[n] = ({k: r.get(k) for k in ("title", "summary", "table", "ran_at", "error")}
                  if r else {"note": "not run yet"})
    return {"our_models": BASELINE, "experiments": out}
