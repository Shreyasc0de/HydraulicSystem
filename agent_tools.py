"""
The tools the agent can call. They wrap the already-trained models saved by
train_and_save_models.py. No training happens here: the agent only calls
these functions and reasons over what they return.

Three faults have a model: cooler condition, valve condition, pump leakage.
Accumulator pressure has NO model, because it could not be predicted on runs
the models had not seen, so the tools report it as not available.
"""
import json
import os
import urllib.request
from datetime import datetime

import joblib
import pandas as pd

_bundle = joblib.load("hydraulic_models.joblib")
MODELS = _bundle["models"]                 # cooler_condition, valve_condition, pump_leakage
FEATURE_COLS = _bundle["feature_cols"]
RELIABILITY = _bundle["reliability"]       # trust information for all four faults
IMPORTANCE = _bundle["importance"]         # top sensors per modelled fault

# Held-out cycles: none of them (or their runs) were used to train the valve or pump models
TEST_CYCLES = pd.read_csv("hydraulic_test_cycles.csv")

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


def get_fault_predictions(cycle_id: int) -> dict:
    """Predicted condition, confidence, severity and trust level for one held-out cycle.
    Accumulator pressure is returned as not available (no reliable model exists)."""
    cycle_id = int(cycle_id)
    if not 0 <= cycle_id < len(TEST_CYCLES):
        return {"error": f"cycle_id must be between 0 and {len(TEST_CYCLES) - 1}"}
    X = TEST_CYCLES.iloc[[cycle_id]][FEATURE_COLS]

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
NOTIFICATIONS_FILE = "notifications.jsonl"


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
        "cycle_id": int(cycle_id),
        "risk_level": level,
        "reasons": reasons,
        "recipients": RECIPIENTS.get(level, []),
        "recommended_action": ACTION[level],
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
    record = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cycle_id": int(cycle_id),
        "level": risk["risk_level"],
        "recipients": risk["recipients"],
        "subject": str(subject)[:150],
        "message": str(message)[:2000],
    }
    with open(NOTIFICATIONS_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
    delivered = ["dashboard log"]
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if url:
        try:
            text = (f"[{record['level']}] {record['subject']}\n"
                    f"To: {', '.join(record['recipients'])}\n{record['message']}")
            req = urllib.request.Request(url, data=json.dumps({"text": text}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
            delivered.append("webhook")
        except Exception as err:
            delivered.append(f"webhook failed: {err}")
    return {"sent": True, "level": record["level"], "recipients": record["recipients"],
            "delivered_to": delivered}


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
    "list_available_cycles": list_available_cycles,
}
