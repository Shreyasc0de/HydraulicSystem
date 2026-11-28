"""
The tools the agent can call. They wrap the already-trained models saved by
train_and_save_models.py. No training happens here: the agent only calls
these functions and reasons over what they return.

Three faults have a model: cooler condition, valve condition, pump leakage.
Accumulator pressure has NO model, because it could not be predicted on runs
the models had not seen, so the tools report it as not available.
"""
import copy
import csv
import json
import os
import urllib.request
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd

_bundle = joblib.load("hydraulic_models.joblib")
MODELS = _bundle["models"]                 # cooler_condition, valve_condition, pump_leakage
FEATURE_COLS = _bundle["feature_cols"]
RELIABILITY = _bundle["reliability"]       # trust information for all four faults
IMPORTANCE = _bundle["importance"]         # top sensors per modelled fault

# Held-out cycles: none of them (or their runs) were used to train the valve or pump models
TEST_CYCLES = pd.read_csv("hydraulic_test_cycles.csv")

# Extra cycles added at run time (an uploaded CSV, or synthetic cycles). They get ids after
# the held-out cycles: id len(TEST_CYCLES) is "new row 1", and so on.
NEW_ROWS = pd.DataFrame()
NEW_SOURCE = ""


def _all_rows():
    return TEST_CYCLES if NEW_ROWS.empty else pd.concat([TEST_CYCLES, NEW_ROWS], ignore_index=True)


def is_new(cycle_id: int) -> bool:
    return int(cycle_id) >= len(TEST_CYCLES)


def cycle_label(cycle_id: int) -> str:
    """How a cycle is named to people: 'cycle 6' (held-out) or 'new row 2' (uploaded/synthetic)."""
    cycle_id = int(cycle_id)
    return f"new row {cycle_id - len(TEST_CYCLES) + 1}" if is_new(cycle_id) else f"cycle {cycle_id + 1}"

ALL_FAULTS = ["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure"]

FAULT_DESCRIPTIONS = {
    "cooler_condition": {3: "close to total failure", 20: "reduced efficiency", 100: "full efficiency"},
    "valve_condition": {73: "severely degraded (73% opening)", 80: "degraded (80% opening)",
                        90: "slightly degraded (90% opening)", 100: "optimal (100% opening)"},
    "pump_leakage": {0: "no leakage", 1: "weak leakage", 2: "severe leakage"},
}

# A rough urgency score per predicted level, higher = more urgent (0-100)
SEVERITY_SCORE = {
    "cooler_condition": {3: 100, 20: 60, 100: 0},
    "valve_condition": {73: 100, 80: 70, 90: 30, 100: 0},
    "pump_leakage": {0: 0, 1: 50, 2: 100},
}

# Below this confidence a prediction is flagged as uncertain instead of acted on
CONFIDENCE_THRESHOLD = 0.60


_PRED_CACHE = {}


def get_fault_predictions(cycle_id: int) -> dict:
    """Cached wrapper: predictions for a held-out cycle never change, so compute once."""
    cycle_id = int(cycle_id)
    if cycle_id not in _PRED_CACHE:
        _PRED_CACHE[cycle_id] = _predict(cycle_id)
    return copy.deepcopy(_PRED_CACHE[cycle_id])


def _predict(cycle_id: int) -> dict:
    """Predicted condition, confidence, severity and trust level for one held-out cycle.
    Accumulator pressure is returned as not available (no reliable model exists)."""
    cycle_id = int(cycle_id)
    rows = _all_rows()
    if not 0 <= cycle_id < len(rows):
        return {"error": f"cycle_id must be between 0 and {len(rows) - 1}"}
    return predict_features(rows.iloc[[cycle_id]][FEATURE_COLS])


def predict_features(X) -> dict:
    """Predictions for one row of the 87 features (a 1-row DataFrame, or a dict feature -> value)."""
    if isinstance(X, dict):
        X = pd.DataFrame([X])[FEATURE_COLS]
    results = {}
    for fault, model in MODELS.items():
        proba = model.predict_proba(X)[0]
        pred = int(model.classes_[proba.argmax()])
        confidence = float(proba.max())
        uncertain = confidence < CONFIDENCE_THRESHOLD
        results[fault] = {
            "predicted_value": pred,
            "description": FAULT_DESCRIPTIONS[fault].get(pred, str(pred)),
            "confidence": round(confidence, 3),
            "severity_score": SEVERITY_SCORE[fault].get(pred, 0),
            "status": "uncertain" if uncertain else "confident",
            "trust_level": RELIABILITY[fault]["trust_level"],
            "note": (
                f"Confidence ({confidence:.0%}) is below the {CONFIDENCE_THRESHOLD:.0%} threshold. "
                "Recommend manual inspection rather than acting on this prediction alone."
                if uncertain else ""
            ),
        }
    results["accumulator_pressure"] = {
        "status": "not_available",
        "trust_level": RELIABILITY["accumulator_pressure"]["trust_level"],
        "note": RELIABILITY["accumulator_pressure"]["note"] + " Check the accumulator pre-charge manually.",
    }
    return results


def get_feature_importance(fault_type: str, top_n: int = 5) -> dict:
    """Top sensors/features the model for this fault relies on (permutation
    importance measured on held-out cycles)."""
    if fault_type not in IMPORTANCE:
        return {"error": f"No model for '{fault_type}'. Available: {list(IMPORTANCE.keys())}"}
    return dict(list(IMPORTANCE[fault_type].items())[: int(top_n)])


def get_model_reliability() -> dict:
    """How far each fault's prediction can be trusted. 'validated_accuracy' is
    accuracy on runs the model never saw; trust_level is high, moderate, low,
    unvalidated (cannot be tested independently) or none (no model)."""
    return RELIABILITY


# ---------------------------------------------------------------------------
# Risk tiers and notifications
# ---------------------------------------------------------------------------
# Who hears about each level. In a plant these would be real people or channels.
RECIPIENTS = {
    "HIGH": ["Maintenance manager", "On-shift technician"],
    "MEDIUM": ["Maintenance planner"],
    "LOW": ["Shift technician"],
}
ACTION = {
    "HIGH": "Act now: inspect or stop the rig this shift.",
    "MEDIUM": "Schedule maintenance within the next few days.",
    "LOW": "Take a look at the next routine check.",
    "NONE": "No action needed.",
}
# Pass/fail answer to "is maintenance required?". HIGH and MEDIUM need a repair
# (they also create a work order); LOW is a watch item, so the rig still passes.
MAINTENANCE_LEVELS = ("HIGH", "MEDIUM")


def maintenance_required(level: str) -> bool:
    return level in MAINTENANCE_LEVELS


def pass_fail(level: str) -> str:
    """FAIL = maintenance required, PASS = no maintenance required."""
    return "FAIL" if maintenance_required(level) else "PASS"


NOTIFICATIONS_FILE = "notifications.jsonl"
WORK_ORDERS_FILE = "work_orders.csv"
FEEDBACK_FILE = "feedback.jsonl"

# ---------------------------------------------------------------------------
# Cost model (ASSUMPTIONS, set them to the plant's own figures)
# ---------------------------------------------------------------------------
# Cost of one hour of unplanned downtime, in USD. Override with the environment
# variable DOWNTIME_COST_PER_HOUR. Real figures vary widely by plant and line.
DOWNTIME_COST_PER_HOUR = float(os.environ.get("DOWNTIME_COST_PER_HOUR", 5000))
# Hours of unplanned downtime if the fault is left until it fails, by predicted level
UNPLANNED_HOURS = {
    "pump_leakage": {2: 8, 1: 4},
    "valve_condition": {73: 6, 80: 4, 90: 2},
    "cooler_condition": {3: 6, 20: 3},
}
# Hours to fix the same component in a scheduled repair
PLANNED_HOURS = {"pump_leakage": 2, "valve_condition": 1.5, "cooler_condition": 1.5}
PRIORITY = {"HIGH": "P1", "MEDIUM": "P2", "LOW": "P3"}
DUE_DAYS = {"HIGH": 0, "MEDIUM": 3, "LOW": 7}


def estimate_cost(preds: dict) -> dict:
    """Downtime and cost at risk for the confident, non-healthy faults in one cycle.
    Uncertain predictions are left out; the cooler is included but marked unvalidated."""
    items, hours, planned = [], 0.0, 0.0
    for fault, table in UNPLANNED_HOURS.items():
        p = preds.get(fault, {})
        h = table.get(p.get("predicted_value"))
        if not h or p.get("status") != "confident":
            continue
        hours += h
        planned += PLANNED_HOURS[fault]
        items.append({"fault": fault, "unplanned_hours": h, "planned_repair_hours": PLANNED_HOURS[fault],
                      "validated": fault != "cooler_condition"})
    at_risk = hours * DOWNTIME_COST_PER_HOUR
    avoidable = max(0.0, (hours - planned) * DOWNTIME_COST_PER_HOUR)
    return {
        "downtime_hours_at_risk": hours,
        "planned_repair_hours": planned,
        "cost_at_risk_usd": round(at_risk),
        "avoidable_cost_usd": round(avoidable),
        "cost_per_hour_usd": round(DOWNTIME_COST_PER_HOUR),
        "items": items,
        "note": "Estimate from assumed downtime hours and an assumed hourly cost; replace with plant figures.",
    }


def cost_sentence(cost: dict) -> str:
    if not cost["downtime_hours_at_risk"]:
        return ""
    return (f"Estimated downtime at risk: {cost['downtime_hours_at_risk']:g} h "
            f"(about ${cost['cost_at_risk_usd']:,} at an assumed ${cost['cost_per_hour_usd']:,}/h). "
            f"Repairing now in a planned {cost['planned_repair_hours']:g} h avoids about "
            f"${cost['avoidable_cost_usd']:,}.")


def assess_risk(cycle_id: int) -> dict:
    """Rule-based risk level for one cycle. Rules (validated models count more):
    HIGH   = pump leakage or valve predicted at Urgent severity (70+) with confidence
    MEDIUM = pump leakage or valve at Watch severity (30-69), or cooler at Urgent
             (cooler is unvalidated, so it is capped at MEDIUM)
    LOW    = any uncertain prediction on a non-healthy level
    NONE   = everything healthy and confident"""
    preds = get_fault_predictions(cycle_id)
    if "error" in preds:
        return preds
    return risk_from_predictions(preds, cycle_id)


def risk_from_predictions(preds: dict, cycle_id=None) -> dict:
    """The same risk rules, applied to any set of predictions (for example typed-in features)."""
    reasons = {"HIGH": [], "MEDIUM": [], "LOW": []}
    for fault in ["pump_leakage", "valve_condition", "cooler_condition"]:
        p = preds[fault]
        name = fault.replace("_", " ")
        if p["status"] == "uncertain":
            if p["severity_score"] > 0:
                reasons["LOW"].append(f"{name}: possibly {p['description']} (uncertain)")
            continue
        sev = p["severity_score"]
        if fault == "cooler_condition":
            if sev >= 70:
                reasons["MEDIUM"].append(f"{name}: {p['description']} (unvalidated model)")
            elif sev >= 30:
                reasons["LOW"].append(f"{name}: {p['description']} (unvalidated model)")
        elif sev >= 70:
            reasons["HIGH"].append(f"{name}: {p['description']}")
        elif sev >= 30:
            reasons["MEDIUM"].append(f"{name}: {p['description']}")
    level = next((lv for lv in ["HIGH", "MEDIUM", "LOW"] if reasons[lv]), "NONE")
    return {
        "cycle_id": None if cycle_id is None else int(cycle_id),
        "risk_level": level,
        "maintenance_required": "YES" if maintenance_required(level) else "NO",
        "check": pass_fail(level),
        "reasons": reasons,
        "recipients": RECIPIENTS.get(level, []),
        "recommended_action": ACTION[level],
        "cost_estimate": estimate_cost(preds),
    }


def send_notification(cycle_id: int, subject: str, message: str) -> dict:
    """Sends a maintenance notification for one cycle. The risk level and the
    recipients are set by assess_risk, not by the caller, so an alert can never
    be downgraded. Always logged to notifications.jsonl; also posted to a chat
    channel if ALERT_WEBHOOK_URL is set (for example a Slack incoming webhook)."""
    risk = assess_risk(cycle_id)
    if "error" in risk:
        return risk
    if risk["risk_level"] == "NONE":
        return {"sent": False, "reason": "Risk level is NONE, so no notification is needed."}
    message = str(message)[:2000]
    cost = risk["cost_estimate"]
    if cost["downtime_hours_at_risk"] and "$" not in message:     # every alert carries the cost
        message = (message.rstrip() + " " + cost_sentence(cost))[:2300]
    now = datetime.now()
    record = {
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "cycle_id": int(cycle_id),
        "level": risk["risk_level"],
        "maintenance_required": risk["maintenance_required"],
        "check": risk["check"],
        "recipients": risk["recipients"],
        "subject": str(subject)[:150],
        "message": message,
        "cost_at_risk_usd": cost["cost_at_risk_usd"],
        "avoidable_cost_usd": cost["avoidable_cost_usd"],
    }
    with open(NOTIFICATIONS_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
    wo_id = None
    if risk["risk_level"] in ("HIGH", "MEDIUM"):
        wo_id = create_work_order(risk, now)
    delivered = ["dashboard log"]
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if url:
        try:
            text = (f"[{record['level']} | maintenance required: {record['maintenance_required']}] "
                    f"{record['subject']}\nTo: {', '.join(record['recipients'])}\n{record['message']}")
            # "text" works for Slack or Teams webhooks; the other fields let a
            # Power Automate flow build its own email or Teams message.
            payload = {"text": text, "level": record["level"], "check": record["check"],
                       "maintenance_required": record["maintenance_required"],
                       "cycle": record["cycle_id"] + 1, "subject": record["subject"],
                       "message": record["message"], "recipients": ", ".join(record["recipients"]),
                       "cost_at_risk_usd": record["cost_at_risk_usd"], "work_order": wo_id or "",
                       "time": record["time"]}
            req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
            delivered.append("webhook")
        except Exception as err:
            delivered.append(f"webhook failed: {err}")
    return {"sent": True, "level": record["level"], "maintenance_required": record["maintenance_required"], "recipients": record["recipients"],
            "delivered_to": delivered, "work_order": wo_id,
            "cost_at_risk_usd": record["cost_at_risk_usd"]}


WORK_ORDER_FIELDS = ["work_order", "created", "cycle", "priority", "components", "action",
                     "assigned_to", "due", "planned_repair_hours", "cost_at_risk_usd",
                     "avoidable_cost_usd", "status"]


def create_work_order(risk: dict, now=None) -> str:
    """Writes a ready-to-file work order (CSV row) for a HIGH or MEDIUM alert. The columns
    map onto the usual fields of maintenance software such as SAP PM or IBM Maximo."""
    now = now or datetime.now()
    level, cost = risk["risk_level"], risk["cost_estimate"]
    wo_id = f"WO-{now.strftime('%Y%m%d-%H%M%S')}-C{risk['cycle_id'] + 1}"
    row = {
        "work_order": wo_id,
        "created": now.strftime("%Y-%m-%d %H:%M"),
        "cycle": risk["cycle_id"] + 1,
        "priority": PRIORITY[level],
        "components": "; ".join(risk["reasons"].get(level, [])),
        "action": risk["recommended_action"],
        "assigned_to": risk["recipients"][-1] if risk["recipients"] else "",
        "due": (now + timedelta(days=DUE_DAYS[level])).strftime("%Y-%m-%d"),
        "planned_repair_hours": cost["planned_repair_hours"],
        "cost_at_risk_usd": cost["cost_at_risk_usd"],
        "avoidable_cost_usd": cost["avoidable_cost_usd"],
        "status": "Open",
    }
    new_file = not os.path.exists(WORK_ORDERS_FILE) or os.path.getsize(WORK_ORDERS_FILE) == 0
    with open(WORK_ORDERS_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=WORK_ORDER_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    return wo_id


def read_work_orders() -> list:
    """All work orders, newest first."""
    if not os.path.exists(WORK_ORDERS_FILE) or os.path.getsize(WORK_ORDERS_FILE) == 0:
        return []
    with open(WORK_ORDERS_FILE, newline="") as f:
        return list(csv.DictReader(f))[::-1]


def record_feedback(cycle_id: int, alert_time: str, verdict: str, note: str = "") -> dict:
    """Technician feedback on an alert: verdict is 'confirmed' or 'false_alarm'.
    Saved to feedback.jsonl so false-alarm rates can be tracked and the models retrained."""
    if verdict not in ("confirmed", "false_alarm"):
        return {"error": "verdict must be 'confirmed' or 'false_alarm'"}
    rec = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "cycle_id": int(cycle_id),
           "alert_time": alert_time, "verdict": verdict, "note": str(note)[:500]}
    with open(FEEDBACK_FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def read_feedback() -> dict:
    """Latest verdict per alert, plus counts and the false-alarm rate."""
    latest = {}
    if os.path.exists(FEEDBACK_FILE):
        with open(FEEDBACK_FILE) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    latest[(r["cycle_id"], r["alert_time"])] = r["verdict"]
    confirmed = sum(v == "confirmed" for v in latest.values())
    false_alarm = sum(v == "false_alarm" for v in latest.values())
    total = confirmed + false_alarm
    return {"by_alert": latest, "confirmed": confirmed, "false_alarm": false_alarm,
            "false_alarm_rate": (false_alarm / total) if total else None}


def read_notifications(limit: int = 50) -> list:
    """Most recent notifications first."""
    if not os.path.exists(NOTIFICATIONS_FILE):
        return []
    with open(NOTIFICATIONS_FILE) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[::-1][:limit]


def list_available_cycles(n: int = 10) -> list:
    """Returns a sample of cycle indices available to inspect."""
    return list(range(min(int(n), len(TEST_CYCLES))))


# ---------------------------------------------------------------------------
# "Why this prediction": which sensors pushed the model to its answer
# ---------------------------------------------------------------------------
HEALTHY_LEVEL = {"cooler_condition": 100, "valve_condition": 100, "pump_leakage": 0}
_SENSOR = {"PS": "pressure", "EPS": "motor power", "FS": "flow", "TS": "temperature",
           "VS": "vibration", "CE": "cooling efficiency", "CP": "cooling power", "SE": "efficiency"}
_STAT = {"mean": "average", "std": "variability", "min": "minimum", "max": "peak", "slope": "trend"}
_train_cache = {}


def nice_name(feature: str) -> str:
    """'PS2_slope' -> 'PS2 pressure trend'."""
    if feature == "pressure_diff_PS1_PS6":
        return "PS1 minus PS6 pressure"
    if feature == "temp_diff_TS1_TS4":
        return "TS1 minus TS4 temperature"
    sensor, _, stat = feature.partition("_")
    kind = next((v for k, v in _SENSOR.items() if sensor.startswith(k)), sensor)
    return f"{sensor} {kind} {_STAT.get(stat, stat)}".replace(f"{sensor} {sensor}", sensor)


def _train_rows():
    """Training cycles only (the held-out cycles shown in the dashboard are left out)."""
    if "train" not in _train_cache:
        full = pd.read_csv("hydraulic_features.csv")
        key = ["PS1_mean", "PS2_mean", "TS1_mean", "FS1_mean", "EPS1_mean"]
        test_keys = set(map(tuple, TEST_CYCLES[key].round(6).values))
        _train_cache["train"] = full[[tuple(r) not in test_keys for r in full[key].round(6).values]]
    return _train_cache["train"]


def _healthy_median(fault, cooler_level):
    """Median of each feature over training cycles where this component was healthy,
    matched on the cooler state (the cooler shifts every sensor)."""
    k = (fault, cooler_level)
    if k not in _train_cache:
        t = _train_rows()
        h = t[t[fault] == HEALTHY_LEVEL[fault]]
        if fault != "cooler_condition" and (h["cooler_condition"] == cooler_level).sum() >= 30:
            h = h[h["cooler_condition"] == cooler_level]
        _train_cache[k] = h[FEATURE_COLS].median()
    return _train_cache[k]


def _explain_fault(fault, X, cooler_level, top_n):
    model = MODELS[fault]
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    k = int(proba.argmax())
    healthy_idx = classes.index(HEALTHY_LEVEL[fault])
    ref = healthy_idx if k != healthy_idx else int(np.argsort(proba)[-2])
    desc = FAULT_DESCRIPTIONS[fault]
    med = _healthy_median(fault, cooler_level)
    rows = []
    if hasattr(model, "named_steps"):                      # logistic regression: exact breakdown
        scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
        z = scaler.transform(X)[0]
        contrib = (lr.coef_[k] - lr.coef_[ref]) * z
        pos = contrib.clip(min=0).sum() or 1.0
        for i in np.argsort(-contrib)[: int(top_n)]:
            f = FEATURE_COLS[i]
            rows.append({"feature": f, "name": nice_name(f), "effect": round(float(contrib[i] / pos), 3),
                         "value": round(float(X[f].iloc[0]), 4), "healthy_value": round(float(med[f]), 4)})
        method = (f"Share of the model's evidence for '{desc[classes[k]]}' over "
                  f"'{desc[classes[ref]]}' (exact for logistic regression)")
    else:                                                  # gradient boosting: sensor swap
        for f in list(IMPORTANCE[fault])[:10]:
            X2 = X.copy()
            X2[f] = med[f]
            drop = float(proba[k] - model.predict_proba(X2)[0][k])
            rows.append({"feature": f, "name": nice_name(f), "effect": round(drop, 3),
                         "value": round(float(X[f].iloc[0]), 4), "healthy_value": round(float(med[f]), 4)})
        rows = sorted(rows, key=lambda r: -r["effect"])[: int(top_n)]
        method = (f"Drop in the model's confidence in '{desc[classes[k]]}' when this one sensor "
                  "is set to a healthy cycle's value")
    return {"predicted": desc[classes[k]], "confidence": round(float(proba[k]), 3),
            "compared_with": desc[classes[ref]], "method": method, "drivers": rows,
            "validated": fault != "cooler_condition"}


def explain_cycle(cycle_id: int, top_n: int = 5) -> dict:
    """Why each model predicted what it did for one cycle: the sensors that pushed it there,
    with this cycle's value next to a healthy cycle's value."""
    cycle_id = int(cycle_id)
    rows = _all_rows()
    if not 0 <= cycle_id < len(rows):
        return {"error": f"cycle_id must be between 0 and {len(rows) - 1}"}
    X = rows.iloc[[cycle_id]][FEATURE_COLS]
    cooler = get_fault_predictions(cycle_id)["cooler_condition"]["predicted_value"]
    return {"cycle_id": cycle_id, "shown_as": cycle_label(cycle_id),
            "faults": {f: _explain_fault(f, X, cooler, top_n) for f in MODELS},
            "note": "Accumulator pressure has no model, so it has no explanation."}


def get_fleet_overview() -> dict:
    """Big picture across the held-out cycles: risk levels, the cycles needing attention most,
    open work orders with their cost at risk, and the technicians' false-alarm rate."""
    levels = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0}
    scored = []
    for i in range(len(TEST_CYCLES)):
        r = assess_risk(i)
        levels[r["risk_level"]] += 1
        p = get_fault_predictions(i)
        scored.append((p["pump_leakage"]["severity_score"] + p["valve_condition"]["severity_score"], i))
    top = sorted(scored, reverse=True)[:5]
    orders = read_work_orders()
    open_orders = [o for o in orders if o.get("status") == "Open"]
    fb = read_feedback()
    return {
        "held_out_cycles": len(TEST_CYCLES),
        "risk_level_counts": levels,
        "most_urgent_cycles": [{"cycle_id": i, "dashboard_cycle": i + 1,
                                "pump_plus_valve_severity": s} for s, i in top],
        "open_work_orders": len(open_orders),
        "open_work_order_cost_at_risk_usd": sum(int(float(o["cost_at_risk_usd"] or 0)) for o in open_orders),
        "alerts_sent": len(read_notifications(100000)),
        "false_alarm_rate": fb["false_alarm_rate"],
        "note": "Held-out cycles only (dashboard_cycle is 1-based). For uploaded or synthetic "
                "data ('new rows') use list_new_rows instead.",
    }


# ---------------------------------------------------------------------------
# New data: an uploaded CSV, or synthetic cycles built from real ones
# ---------------------------------------------------------------------------
LABEL_COLS = ["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure"]


def load_new_rows(df: pd.DataFrame, source: str) -> dict:
    """Replaces the extra rows with `df` (must hold the 87 feature columns; label columns
    are optional). Returns the new ids, or the missing columns."""
    global NEW_ROWS, NEW_SOURCE
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        return {"error": f"{len(missing)} feature columns are missing, for example: {', '.join(missing[:5])}"}
    df = df.copy()
    bad = df[FEATURE_COLS].isna().any(axis=1)
    if bad.any():
        return {"error": f"{int(bad.sum())} rows have empty feature values; fill or remove them first."}
    for k in [k for k in _PRED_CACHE if k >= len(TEST_CYCLES)]:       # forget old extra rows
        del _PRED_CACHE[k]
    keep = FEATURE_COLS + [c for c in LABEL_COLS + ["source"] if c in df.columns]
    NEW_ROWS = df[keep].reset_index(drop=True)
    NEW_SOURCE = source
    _save_new_rows()
    start = len(TEST_CYCLES)
    return {"ids": list(range(start, start + len(NEW_ROWS))), "rows": len(NEW_ROWS), "source": source}


# The new rows are also kept in a file, so the dashboard and the agent app (two separate
# programs) share them: whatever is loaded in one appears in the other on its next refresh.
NEW_ROWS_FILE = "new_rows.csv"
NEW_ROWS_META = "new_rows_source.json"
_NEW_ROWS_STAMP = {"mtime": None}


def _save_new_rows():
    try:
        NEW_ROWS.to_csv(NEW_ROWS_FILE, index=False)
        with open(NEW_ROWS_META, "w") as f:
            json.dump({"source": NEW_SOURCE, "saved": datetime.now().isoformat(timespec="seconds")}, f)
        _NEW_ROWS_STAMP["mtime"] = os.path.getmtime(NEW_ROWS_FILE)
    except OSError:
        pass


def clear_new_rows():
    """Removes the uploaded or synthetic rows (in both apps). The held-out cycles are untouched."""
    global NEW_ROWS, NEW_SOURCE
    for k in [k for k in _PRED_CACHE if k >= len(TEST_CYCLES)]:
        del _PRED_CACHE[k]
    NEW_ROWS, NEW_SOURCE = pd.DataFrame(columns=FEATURE_COLS), ""
    _save_new_rows()          # an empty file, so the other app clears too on its next refresh
    NEW_ROWS = pd.DataFrame()


def sync_new_rows() -> bool:
    """Picks up rows another app saved since this one last looked. Returns True if they changed."""
    global NEW_ROWS, NEW_SOURCE
    try:
        mtime = os.path.getmtime(NEW_ROWS_FILE)
    except OSError:
        return False
    if mtime == _NEW_ROWS_STAMP["mtime"]:
        return False
    try:
        df = pd.read_csv(NEW_ROWS_FILE)
        with open(NEW_ROWS_META) as f:
            source = json.load(f).get("source", "shared data")
    except (OSError, ValueError):
        return False
    if [c for c in FEATURE_COLS if c not in df.columns]:
        return False
    for k in [k for k in _PRED_CACHE if k >= len(TEST_CYCLES)]:
        del _PRED_CACHE[k]
    NEW_ROWS, NEW_SOURCE = (df.reset_index(drop=True), source) if len(df) else (pd.DataFrame(), "")
    _NEW_ROWS_STAMP["mtime"] = mtime
    return True


def make_synthetic(n: int, valve: int, pump: int, cooler: int, noise: float, seed: int = 0,
                   source: str = "heldout") -> pd.DataFrame:
    """n synthetic cycles with the chosen conditions: real cycles that had those conditions,
    resampled, with Gaussian noise added (noise = fraction of each feature's standard deviation).
    source="heldout" (default, the fair test) builds them from the held-out cycles, whose runs the
    valve and pump models never saw; source="train" builds them from training cycles (a sanity
    check: the models have seen those). The true conditions are kept as label columns."""
    t = _train_rows()
    base_rows = TEST_CYCLES if source == "heldout" else t
    pool = base_rows[(base_rows["valve_condition"] == valve) & (base_rows["pump_leakage"] == pump)
                     & (base_rows["cooler_condition"] == cooler)]
    if pool.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    base = pool.sample(int(n), replace=True, random_state=seed).reset_index(drop=True)
    stds = t[FEATURE_COLS].std().values
    feats = base[FEATURE_COLS].values + rng.normal(0, 1, (int(n), len(FEATURE_COLS))) * stds * float(noise)
    out = pd.DataFrame(feats, columns=FEATURE_COLS)
    for c in LABEL_COLS:
        out[c] = base[c].values
    out["source"] = f"synthetic from {'held-out' if source == 'heldout' else 'training'} cycles ({noise:.0%} noise)"
    return out


_SCORE_CACHE = {}


def score_new_rows() -> pd.DataFrame:
    """Predictions, risk and cost for every extra row, plus agreement with labels if present.
    Cached until new rows are loaded."""
    key = (id(NEW_ROWS), len(NEW_ROWS))
    if key in _SCORE_CACHE:
        return _SCORE_CACHE[key].copy()
    _SCORE_CACHE.clear()
    rows = []
    for i in range(len(NEW_ROWS)):
        cid = len(TEST_CYCLES) + i
        p, r = get_fault_predictions(cid), assess_risk(cid)
        row = {"row": i + 1, "risk": r["risk_level"],
               "cost_at_risk_usd": r["cost_estimate"]["cost_at_risk_usd"]}
        for f in MODELS:
            row[f] = p[f]["description"] + (" (uncertain)" if p[f]["status"] == "uncertain" else "")
            if f in NEW_ROWS.columns:
                row[f + "_correct"] = int(p[f]["predicted_value"]) == int(NEW_ROWS.at[i, f])
        rows.append(row)
    _SCORE_CACHE[key] = pd.DataFrame(rows)
    return _SCORE_CACHE[key].copy()


RISK_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0}


def list_new_rows(top_n: int = 5) -> dict:
    """The uploaded or synthetic data: how many rows, how many need maintenance, the most urgent
    new rows ranked (risk level, then cost at risk), and how often the models agree with the
    true conditions when the file has them."""
    if NEW_ROWS.empty:
        return {"rows": 0, "note": "No uploaded or synthetic data is loaded."}
    start = len(TEST_CYCLES)
    scored = score_new_rows()
    scored["_rank"] = scored["risk"].map(RISK_RANK)
    ranked = scored.sort_values(["_rank", "cost_at_risk_usd"], ascending=False).head(int(top_n))
    out = {"rows": len(NEW_ROWS), "source": NEW_SOURCE,
           "need_maintenance": int(scored["risk"].isin(["HIGH", "MEDIUM"]).sum()),
           "risk_level_counts": {k: int((scored["risk"] == k).sum()) for k in RISK_RANK},
           "most_urgent_new_rows": [
               {"new_row": int(r["row"]), "cycle_id": start + int(r["row"]) - 1, "risk": r["risk"],
                "cost_at_risk_usd": int(r["cost_at_risk_usd"]),
                **{f: r[f] for f in MODELS}} for _, r in ranked.iterrows()],
           "how_to_refer": f"Call them 'new row N'. new row 1 = cycle_id {start}.",
           "note": "These are the user's uploaded or synthetic rows, not the held-out cycles."}
    agree = {f: round(float(scored[f + "_correct"].mean()), 3) for f in MODELS if f + "_correct" in scored}
    if agree:
        out["models_agree_with_true_conditions"] = agree
    return out


# ---------------------------------------------------------------------------
# What-if: start from a cycle and change feature values one by one
# ---------------------------------------------------------------------------
def key_features(n_per_model: int = 4) -> list:
    """The features the valve and pump models rely on most (then cooler), without repeats."""
    out = []
    for fault in ["valve_condition", "pump_leakage", "cooler_condition"]:
        for f in list(IMPORTANCE[fault])[:n_per_model]:
            if f not in out:
                out.append(f)
    return out


def feature_ranges() -> pd.DataFrame:
    """Observed minimum, median and maximum of every feature over all 2,205 cycles."""
    if "ranges" not in _train_cache:
        full = pd.read_csv("hydraulic_features.csv")[FEATURE_COLS]
        _train_cache["ranges"] = pd.DataFrame({"min": full.min(), "median": full.median(), "max": full.max()})
    return _train_cache["ranges"]


def typical_healthy_cycle() -> dict:
    """Median features of training cycles where valve, pump and cooler were all healthy."""
    t = _train_rows()
    h = t[(t["valve_condition"] == 100) & (t["pump_leakage"] == 0) & (t["cooler_condition"] == 100)]
    return h[FEATURE_COLS].median().to_dict()


# Tool schemas for Gemini function calling
TOOL_DECLARATIONS = [
    {
        "name": "get_fault_predictions",
        "description": "Get the predicted condition, confidence, severity and trust level for cooler, valve and pump leakage on one test cycle. Accumulator pressure is reported as not available.",
        "parameters": {
            "type": "object",
            "properties": {
                "cycle_id": {"type": "integer", "description": "Index of the cycle to check (0-based, within the held-out set)."}
            },
            "required": ["cycle_id"],
        },
    },
    {
        "name": "get_feature_importance",
        "description": "Get the top sensors/features the model relies on for a specific fault type.",
        "parameters": {
            "type": "object",
            "properties": {
                "fault_type": {"type": "string", "enum": list(IMPORTANCE.keys())},
                "top_n": {"type": "integer", "description": "How many top features to return. Default 5."},
            },
            "required": ["fault_type"],
        },
    },
    {
        "name": "get_model_reliability",
        "description": "Get how trustworthy each fault's prediction is: accuracy on unseen runs where it could be measured, and a trust level (high, moderate, low, unvalidated, none).",
    },
    {
        "name": "get_risk_assessment",
        "description": "Get the rule-based risk level (HIGH, MEDIUM, LOW or NONE) for one cycle, the reasons, who should be notified and the recommended action.",
        "parameters": {
            "type": "object",
            "properties": {"cycle_id": {"type": "integer", "description": "Index of the cycle to check."}},
            "required": ["cycle_id"],
        },
    },
    {
        "name": "explain_cycle",
        "description": "Explain one cycle's predictions: for each fault, the sensors that model relies on and how many standard deviations they sit from healthy cycles.",
        "parameters": {
            "type": "object",
            "properties": {"cycle_id": {"type": "integer", "description": "Index of the cycle (0-based)."}},
            "required": ["cycle_id"],
        },
    },
    {
        "name": "get_fleet_overview",
        "description": "Big picture across all held-out cycles: risk level counts, the most urgent cycles, open work orders and their cost at risk, and the false-alarm rate.",
    },
    {
        "name": "list_available_cycles",
        "description": "List sample cycle indices available to inspect.",
        "parameters": {
            "type": "object",
            "properties": {"n": {"type": "integer", "description": "How many cycle ids to list."}},
        },
    },
]

TOOL_FUNCTIONS = {
    "get_fault_predictions": get_fault_predictions,
    "get_feature_importance": get_feature_importance,
    "get_model_reliability": get_model_reliability,
    "get_risk_assessment": assess_risk,
    "explain_cycle": explain_cycle,
    "get_fleet_overview": get_fleet_overview,
    "list_new_rows": list_new_rows,
    "list_available_cycles": list_available_cycles,
}
