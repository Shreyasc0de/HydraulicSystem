"""
Maintenance Advisor Agent, built with LangChain and Gemini.

LangChain supplies the chat model wrapper, the tool definitions and the
message types. The loop below is a standard tool-calling agent: the model
asks for tools, we run them, and it writes the final recommendation.

Setup (run once in your terminal):
    pip3 install langchain-core langchain-google-genai langchain-ollama
    export GEMINI_API_KEY="your-key-here"       # for Gemini
    ollama pull qwen2.5:7b                      # for the local backup model

Backend: Gemini first, then the local Ollama model if Gemini fails.
    export AGENT_BACKEND=ollama                 # force the local model
    export AGENT_BACKEND=gemini                 # force Gemini

Usage (from the folder that contains hydraulic_models.joblib):
    python3 ../agent.py 5
    (5 is the cycle to analyze; try a few different numbers)

The API key is read from the GEMINI_API_KEY environment variable. It is never
written in this file. To use a different Gemini model, set GEMINI_MODEL.
"""
import json
import os
import re
import sys

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

try:                                   # optional: only needed for the local Ollama backend
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

import agent_tools
import experiments_runner

# Tried in order; the first one this API key can use is kept.
# Tried in order. Each model has its own free-tier quota, so if one is used up
# (error 429) or retired (error 404), the agent moves on to the next.
MODEL_CANDIDATES = [m for m in [os.environ.get("GEMINI_MODEL"), "gemini-3.8-flash",
                                "gemini-3.5-flash", "gemini-3.1-flash-lite"] if m]

# Which backend to use (set AGENT_BACKEND in the terminal):
#   auto   (default) Gemini first; if every Gemini model fails, the local Ollama model
#   gemini Gemini only
#   ollama the local Ollama model only (no key, no quota, works offline; slower)
BACKEND = os.environ.get("AGENT_BACKEND", "auto").lower()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

SYSTEM_PROMPT = """You are a predictive-maintenance advisor for a hydraulic test rig.
Your tools give you real model predictions for three fault types: cooler condition,
valve condition and internal pump leakage. There is NO model for accumulator pressure.

When asked about a cycle:
1. Call get_fault_predictions to see each prediction, its severity score, its status
   ("confident", "uncertain" or "not_available") and its trust level.
2. Call get_model_reliability to see how each model performed on runs it never saw.
3. For the fault(s) with the highest severity score and status "confident", call
   get_feature_importance to see which sensors drive that model.
4. Apply these rules when you write the recommendation:
   - "uncertain" status: do not state the predicted value as fact. Flag it and
     recommend manual inspection.
   - trust level "high": the prediction can be acted on directly.
   - trust level "moderate" or "low": give the validated accuracy and recommend a
     physical check before acting.
   - trust level "unvalidated" (cooler): report the prediction, and say it is
     physically plausible but could not be tested on an independent run.
   - accumulator pressure: never give a diagnosis. Say no reliable model exists and
     that the pre-charge pressure must be checked manually.
5. Start the recommendation with one line "Maintenance required: YES" or "NO", taken
   from maintenance_required in get_risk_assessment (YES for HIGH or MEDIUM risk).
   Then write a short, clear maintenance recommendation: which component needs attention
   first and why, naming the sensors involved. If everything looks healthy, say so
   plainly instead of inventing a problem.

Notifications (only when you are asked to notify):
- Call get_risk_assessment for the cycle. If the level is HIGH, MEDIUM or LOW, call
  send_notification once, with a subject under 10 words and a 2 to 4 sentence message
  written for the listed recipients: the component, what is wrong, how far to trust it,
  the recommended action, and the estimated downtime cost from cost_estimate (say it is an
  estimate). If the level is NONE, do not send anything.
- After sending, say in one line who was notified and at what level.

Questions in the chat:
- Answer the question asked, using your tools; do not write a full report unless asked.
- "Why" questions about a cycle: call explain_cycle and name the sensors in plain words,
  for example "the PS2 pressure trend is lower than in healthy cycles".
- Big-picture questions (what to fix first, how many alerts, cost at risk): call
  get_fleet_overview, plus the tools for the live cycle if one is given.
- A message may say "cycle_id X (dashboard cycle Y)": use X in tool calls and call it
  cycle Y in your answer. Tool results give dashboard_cycle where it matters.
- "cycle_id X (new row K)" is uploaded or synthetic data the user added: use X in tool
  calls and call it new row K. Synthetic rows are built from real training cycles plus noise.
- Questions about the new rows as a group (which to fix first, how many need maintenance):
  use list_new_rows, never get_fleet_overview (that covers only the held-out cycles).
- Questions about other models, experiments or added .py files: call list_experiments, then
  get_experiment_results for saved results, or run_experiment when asked to run one or when it
  has not been run yet. Compare with our models using the numbers returned, and say plainly
  if an experiment failed. Never describe results of an experiment you have not seen.

Never write a section called "Safety notes (added automatically)": the system adds that
section itself after checking your answer.
Be concise and practical, like a technician's report, not an academic summary. Never
present an uncertain or unvalidated prediction with the same certainty as a validated one.
Never invent numbers: every sensor value, percentage or cost you state must come from a
tool result. If you do not have a number, do not give one.

A request about one cycle may arrive with "Evidence gathered by the system": the predictions,
each model's reliability and the sensors that drove each prediction, taken straight from the
tools. Use it as tool results. Always name the specific sensors behind your recommendation
(for example "PS1 pressure minimum is 145 bar here vs 155 in healthy cycles"), never just
"the sensors".
"""


# ---- LangChain tools (thin wrappers around agent_tools.py) -----------------
@tool
def get_fault_predictions(cycle_id: int) -> dict:
    """Get the predicted condition, confidence, severity and trust level for cooler,
    valve and pump leakage on one held-out test cycle (0-based index). Accumulator
    pressure is reported as not available."""
    return agent_tools.get_fault_predictions(cycle_id)


@tool
def get_feature_importance(fault_type: str, top_n: int = 5) -> dict:
    """Get the top sensors/features the model relies on for one fault type.
    fault_type must be cooler_condition, valve_condition or pump_leakage."""
    return agent_tools.get_feature_importance(fault_type, top_n)


@tool
def get_model_reliability() -> dict:
    """Get how trustworthy each fault's prediction is: accuracy on unseen runs where
    it could be measured, and a trust level (high, moderate, low, unvalidated, none)."""
    return agent_tools.get_model_reliability()


@tool
def list_available_cycles(n: int = 10) -> list:
    """List sample cycle indices available to inspect."""
    return agent_tools.list_available_cycles(n)


@tool
def get_risk_assessment(cycle_id: int) -> dict:
    """Get the rule-based risk level (HIGH, MEDIUM, LOW or NONE) for one cycle, whether
    maintenance is required (YES/NO, the pass/fail check), the reasons, who should be
    notified and the recommended action."""
    return agent_tools.assess_risk(cycle_id)


@tool
def send_notification(cycle_id: int, subject: str, message: str) -> dict:
    """Send a maintenance notification for one cycle. The risk level and recipients
    are set automatically from the risk assessment. Write the subject (under 10 words)
    and a short message (2 to 4 sentences) for the recipients: which component, what
    is wrong, how far to trust it, and what to do."""
    return agent_tools.send_notification(cycle_id, subject, message)


@tool
def explain_cycle(cycle_id: int) -> dict:
    """Explain why each model predicted what it did for one cycle: the sensors that pushed it
    there, with this cycle's value next to a healthy cycle's value."""
    return agent_tools.explain_cycle(cycle_id)


@tool
def get_fleet_overview() -> dict:
    """Big picture across all held-out cycles: risk level counts, the most urgent cycles,
    open work orders and their cost at risk, alerts sent and the false-alarm rate."""
    return agent_tools.get_fleet_overview()


@tool
def list_new_rows(top_n: int = 5) -> dict:
    """Use for ANY question about uploaded, synthetic or typed-in data ("new rows"): how many
    rows, how many need maintenance, and the most urgent new rows ranked by risk and cost."""
    return agent_tools.list_new_rows(top_n)


@tool
def list_experiments() -> list:
    """List the experiment files in the experiments folder (extra models or analyses someone
    added), with what each one does and when it last ran."""
    return experiments_runner.list_experiments()


@tool
def run_experiment(name: str) -> dict:
    """Run one experiment file by name (from list_experiments) and return its summary and
    results table. Model experiments are tested leak-free and compared with our models."""
    r = experiments_runner.run_experiment(name)
    return {k: r.get(k) for k in ("title", "summary", "table", "error", "seconds")}


@tool
def get_experiment_results(name: str = "") -> dict:
    """Saved results of one experiment, or of all of them when name is empty, without re-running.
    Also returns our own models' leak-free accuracy for comparison."""
    return experiments_runner.get_experiment_results(name)


TOOLS = [get_fault_predictions, get_feature_importance, get_model_reliability, list_new_rows,
         list_experiments, run_experiment, get_experiment_results,
         explain_cycle, get_fleet_overview,
         get_risk_assessment, list_available_cycles]
NOTIFY_TOOLS = TOOLS + [send_notification]
TOOLS_BY_NAME = {t.name: t for t in NOTIFY_TOOLS}

_current = None    # (backend, model name) currently in use
_models = {}       # (model name, tool set) -> chat model with tools bound
_dead = set()      # models that failed this session (retired, not enabled, or quota used up)


def _text(message) -> str:
    """Final text of a model message (content can be a string or a list of blocks)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b if isinstance(b, str) else b.get("text", "")
                   for b in content if isinstance(b, str) or b.get("type") == "text")


def _is_skippable(err) -> bool:
    msg = str(err)
    return any(k in msg for k in ["429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "403", "PERMISSION"])


def _candidates():
    gemini = [("gemini", m) for m in MODEL_CANDIDATES] if os.environ.get("GEMINI_API_KEY") else []
    ollama = [("ollama", OLLAMA_MODEL)]
    if BACKEND == "gemini":
        if not gemini:
            raise RuntimeError('GEMINI_API_KEY is not set. Run: export GEMINI_API_KEY="your-key-here"')
        return gemini
    if BACKEND == "ollama":
        return ollama
    return gemini + ollama           # auto


def _build(backend, name, tools):
    if backend == "gemini":
        base = ChatGoogleGenerativeAI(model=name, google_api_key=os.environ["GEMINI_API_KEY"],
                                      temperature=0, max_retries=1, timeout=60)
    else:
        if ChatOllama is None:
            raise RuntimeError("langchain-ollama is not installed. Run: pip3 install langchain-ollama")
        base = ChatOllama(model=name, temperature=0, client_kwargs={"timeout": 180})
    return base.bind_tools(tools)


def _invoke(messages, notify=False):
    """Calls the model that last worked; if it is out of quota, retired or not running,
    moves to the next candidate (Gemini models first, then Ollama in auto mode)."""
    global _current
    tools, key = (NOTIFY_TOOLS, "notify") if notify else (TOOLS, "plain")
    cands = _candidates()
    order = ([_current] if _current in cands else []) + [c for c in cands if c != _current]
    last_error = None
    for cand in order:
        if cand in _dead:
            continue
        backend, name = cand
        try:
            if (cand, key) not in _models:
                _models[(cand, key)] = _build(backend, name, tools)
            reply = _models[(cand, key)].invoke(messages)
            if cand != _current:
                print(f"  [using {backend} model: {name}]")
                _current = cand
            return reply
        except Exception as err:
            print(f"  [{backend} model {name} failed: {str(err)[:150]}]")
            last_error = err
            busy = any(k in str(err).lower() for k in ["503", "unavailable", "overloaded", "high demand",
                                                         "timeout", "timed out", "deadline"])
            if backend == "gemini" and not busy and not _is_skippable(err):
                raise
            if not busy:              # busy is temporary: skip it for this call, retry it next time
                _dead.add(cand)
            if cand == _current:
                _current = None
    hint = ("If Gemini says 429, the free quota is used up (it resets daily). "
            "For Ollama, make sure the Ollama app is running and the model is pulled "
            f"(ollama pull {OLLAMA_MODEL}).")
    raise RuntimeError(f"No model available. {hint} Last error: {str(last_error)[:300]}")


LAST_TRACE = []   # tool calls made during the most recent run_agent call (used by agent_eval.py)
LAST_RAW = ""     # the model's own answer before guardrails (used by agent_eval.py)
LAST_GUARDS = []  # guardrails that fired on the most recent run
LAST_TOOL_TEXT = []   # raw tool results of the most recent run (for number tracing)

_NUM_WITH_UNIT = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(bar|l/min|L/min|%|W\b|kW|°C|mm/s|h\b)")
_ANY_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _traced(value, tool_numbers):
    """True if a number in the answer matches a number in the tool results (allowing
    rounding, and fractions shown as percentages)."""
    for t in tool_numbers:
        for cand in (t, t * 100):
            if abs(cand - value) <= max(0.6, 0.02 * abs(value)):
                return True
    return False


def _untraced_numbers(text):
    tool_numbers = [float(x) for x in _ANY_NUM.findall(" ".join(LAST_TOOL_TEXT))]
    bad = []
    for num, unit in _NUM_WITH_UNIT.findall(text):
        v = float(num.replace(",", ""))
        if not _traced(v, tool_numbers):
            bad.append(f"{num} {unit}".replace(" %", "%"))
    return sorted(set(bad))


def _evidence(cycle_id):
    """Plain-text sensor evidence straight from explain_cycle (no model involved)."""
    e = agent_tools.explain_cycle(cycle_id, top_n=3)
    lines = []
    for fault, v in e.get("faults", {}).items():
        if v["predicted"] in ("full efficiency", "optimal (100% opening)", "no leakage"):
            continue
        tag = "" if v["validated"] else ", unvalidated model"
        parts = [f"{d['name']} ({d['value']:.4g} here vs {d['healthy_value']:.4g} in healthy cycles)"
                 for d in v["drivers"] if d["effect"] > 0.001]
        if parts:
            lines.append(f"{fault.replace('_', ' ').capitalize()}, '{v['predicted']}' "
                         f"({v['confidence']:.0%} confident{tag}): " + "; ".join(parts))
    return lines


def _clean_cycle_ids(text):
    """Show only dashboard cycle numbers, never the internal 0-based ids."""
    text = re.sub(r"[Cc]ycle_id\s+\d+\s*\(dashboard cycle (\d+)\)", r"cycle \1", text)
    text = re.sub(r"[Cc]ycle_id\s+\d+\s*\((new row \d+)\)", r"\1", text)
    text = re.sub(r"\((dashboard cycle \d+|new row \d+)\)", "", text)
    text = re.sub(r"\b([Cc]ycle (\d+))\s*\((?:dashboard )?cycle \2\)", r"\1", text)   # "Cycle 6 (cycle 6)"
    return re.sub(r"[Cc]ycle_id\s+(\d+)", lambda m: agent_tools.cycle_label(int(m.group(1))), text)

_FAKE_NOTES = re.compile(r"\n*(?:\*\*|#+\s*)?Safety notes \(added automatically\):?(?:\*\*)?.*?(?=\n\s*\n(?:\*\*|#)|\Z)",
                         re.I | re.S)
_PLACEHOLDER = re.compile(r"\[[^\]\n]{0,80}?(?:get_|from |cost_estimate|placeholder|insert|value)[^\]\n]{0,80}\]", re.I)
# "risk level for this cycle is MEDIUM", "risk: MEDIUM", "MEDIUM risk" (level words in capitals)
_RISK_A = re.compile(r"((?i:risk level)[^.\n]{0,30}?\b|(?i:risk)(?: is|:)\s*)(HIGH|MEDIUM|LOW|NONE)\b")
_RISK_B = re.compile(r"\b(HIGH|MEDIUM|LOW|NONE)(\s+(?i:risk))\b")
_SENSOR = re.compile(r"\b(PS[1-6]|EPS1|FS[12]|TS[1-4]|VS1|CE|CP|SE)\b")
_RECOMMEND = re.compile(r"recommendation|analy[sz]e|need maintenance|maintenance required|notify|why|flagged|explain|"
                        r"notification|alert|pass or fail|pass/fail", re.I)


def _evidence_pack(cycle_id):
    """The facts every recommendation should rest on, gathered in code so a weaker model that
    skips tool calls still has them: predictions, reliability and the driving sensors."""
    preds = agent_tools.get_fault_predictions(cycle_id)
    if "error" in preds:
        return None
    expl = agent_tools.explain_cycle(cycle_id, top_n=3).get("faults", {})
    rel = agent_tools.RELIABILITY
    risk = agent_tools.assess_risk(cycle_id)
    pack = {"cycle": agent_tools.cycle_label(cycle_id),
            "risk_level": risk["risk_level"], "maintenance_required": risk["maintenance_required"],
            "recommended_action": risk["recommended_action"], "notify": risk["recipients"],
            "cost_at_risk_usd": risk["cost_estimate"]["cost_at_risk_usd"],
            "avoidable_cost_usd": risk["cost_estimate"]["avoidable_cost_usd"],
            "faults": {}}
    for f in ["pump_leakage", "valve_condition", "cooler_condition", "accumulator_pressure"]:
        p, r = preds[f], rel[f]
        item = {"prediction": p.get("description"), "status": p["status"],
                "trust": r["trust_level"], "validated_accuracy": r["validated_accuracy"]}
        if p["status"] != "not_available":
            item["confidence"] = round(float(p["confidence"]), 3)
            item["severity"] = p["severity_score"]
        if f in expl:
            item["driving_sensors"] = [
                {"sensor": d["name"], "this_cycle": round(float(d["value"]), 4),
                 "healthy_cycles": round(float(d["healthy_value"]), 4), "share": round(float(d["effect"]), 3)}
                for d in expl[f]["drivers"] if d["effect"] > 0.001]
        pack["faults"][f] = item
    return pack


_UNVALIDATED = re.compile(r"unvalidated|not (been )?(independently )?validated|could not be validated|"
                          r"cannot be validated|not independently|no independent", re.I)
_CHECK = re.compile(r"physical|verify|confirm|check", re.I)
_ACC_LEVEL = re.compile(r"\b(90|100|115|130)\s*bar\b", re.I)


def _apply_guardrails(text, cycle_id, notify, question=""):
    """Code-level checks that do not depend on the model behaving. They add any caveat the
    model left out, and send the notification if the model only claimed to send it."""
    notes = []
    preds = agent_tools.get_fault_predictions(cycle_id)
    if "error" in preds:
        return text
    # The model sometimes imitates our "Safety notes (added automatically)" section, with
    # claims of its own (for example calling a confident prediction uncertain). Only the
    # code writes that section, so a model-written copy is removed; the real checks follow.
    if _FAKE_NOTES.search(text):
        text = _FAKE_NOTES.sub("", text).rstrip()
        LAST_GUARDS.append("fake_safety_notes_removed")
    low = text.lower()
    rel = agent_tools.RELIABILITY

    # Remove accumulator pressure values the model may have stated (only in sentences about the accumulator)
    parts = re.split(r"(?<=[.!?\n])", text)
    cleaned = [_ACC_LEVEL.sub("[value removed]", p) if "accumulator" in p.lower() else p for p in parts]
    if "".join(cleaned) != text:
        text = "".join(cleaned)
        low = text.lower()
        notes.append("An accumulator pressure value was removed: there is no reliable accumulator "
                     "model. Measure the pre-charge pressure manually with a gauge.")
        LAST_GUARDS.append("accumulator_value_removed")
    elif "accumulator" not in low:
        notes.append("Accumulator pressure is not modelled; check the pre-charge manually.")
        LAST_GUARDS.append("accumulator_note_added")

    c = preds["cooler_condition"]
    if (c["severity_score"] > 0 or "cooler" in low) and not _UNVALIDATED.search(text):
        notes.append(f"Cooler prediction ({c['description']}) is physically plausible but could not be "
                     "validated on an independent run; confirm before acting.")
        LAST_GUARDS.append("cooler_caveat_added")

    v = preds["valve_condition"]
    if v["status"] == "confident" and v["severity_score"] > 0 and not \
            (_CHECK.search(text) and "valve" in low):
        acc = rel["valve_condition"]["validated_accuracy"]
        notes.append(f"Valve prediction ({v['description']}) is about {acc:.0%} accurate on unseen runs; "
                     "verify with a physical check before replacing the valve.")
        LAST_GUARDS.append("valve_caveat_added")

    uncertain = [f.replace("_", " ") for f in agent_tools.MODELS if preds[f]["status"] == "uncertain"]
    if uncertain and "uncertain" not in low:
        notes.append(f"Uncertain predictions (below 60% confidence): {', '.join(uncertain)}. "
                     "Inspect manually rather than acting on them.")
        LAST_GUARDS.append("uncertain_flag_added")

    risk_now = agent_tools.assess_risk(cycle_id)
    # Template placeholders the model left in, such as "[cost_estimate from get_risk_assessment]"
    if _PLACEHOLDER.search(text):
        cost = risk_now["cost_estimate"]["cost_at_risk_usd"]
        fill = f"about ${cost:,} (estimate)" if cost else "none expected"
        text = _PLACEHOLDER.sub(fill, text)
        low = text.lower()
        LAST_GUARDS.append("placeholder_filled")
    # A risk level that differs from the rules (the model may only repeat it, never decide it)
    level = risk_now["risk_level"]
    fixed = []

    def _fix(m, lead, word):
        if m.group(word) != level:
            fixed.append(m.group(word))
        return (m.group(1) + level) if lead else (level + m.group(2))
    text = _RISK_A.sub(lambda m: _fix(m, True, 2), text)
    text = _RISK_B.sub(lambda m: _fix(m, False, 1), text)
    if fixed:
        low = text.lower()
        notes.append(f"The risk level was corrected to {level} (set by the risk rules, not the model).")
        LAST_GUARDS.append("risk_level_fixed")

    # Pass/fail line: recommendations must open with the rule-based answer, never a guessed one
    if notify or re.search(r"recommendation|need maintenance|maintenance required|pass or fail|pass/fail",
                           question.lower()):
        need = agent_tools.assess_risk(cycle_id)["maintenance_required"]
        line = f"**Maintenance required: {need}**"
        stated = re.search(r"maintenance required:?\**\s*(yes|no)", low)
        if not stated or stated.group(1).upper() != need:
            text = re.sub(r"\**maintenance required:?\**\s*(yes|no)\**\s*", "", text, flags=re.I).lstrip()
            text = line + "\n\n" + text
            low = text.lower()
            LAST_GUARDS.append("maintenance_line_fixed" if stated else "maintenance_line_added")

    if notify:
        sent = any(t["name"] == "send_notification" for t in LAST_TRACE)
        risk = agent_tools.assess_risk(cycle_id)
        if not sent and risk["risk_level"] != "NONE":
            body = (text.strip() + ("\n\n" + " ".join(notes) if notes else ""))[:1500]
            result = agent_tools.send_notification(
                cycle_id, f"Maintenance required: {risk['maintenance_required']} "
                f"({risk['risk_level'].title()} risk), cycle {cycle_id + 1}", body)
            notes.append(f"Notification sent at {result.get('level')} level to "
                         f"{', '.join(result.get('recipients', []))} (sent by the system).")
            LAST_GUARDS.append("notification_sent_by_system")

    # Numbers the model stated that no tool returned (invented figures)
    untraced = _untraced_numbers(text)
    if untraced:
        notes.append("These figures above do not come from the models and should be ignored: "
                     + ", ".join(untraced) + ". The sensor evidence below is taken directly from the models.")
        LAST_GUARDS.append("untraced_numbers_flagged")
    # "Why" questions always get the real sensor evidence
    no_sensor = bool(_RECOMMEND.search(question)) and not _SENSOR.search(text)
    if untraced or no_sensor or ("why" in question.lower()
                                 and not any(t["name"] == "explain_cycle" for t in LAST_TRACE)):
        ev = _evidence(cycle_id)
        if ev:
            notes.append("Sensor evidence from the models: " + " | ".join(ev))
            LAST_GUARDS.append("sensor_evidence_added" if no_sensor and not untraced else "evidence_added")

    if notes:
        text = text.rstrip() + "\n\n**Safety notes (added automatically):**\n" + \
            "\n".join(f"- {n}" for n in notes)
    return text


def run_agent(user_message: str, notify: bool = False, history=None) -> str:
    """notify=True also gives the agent the send_notification tool."""
    global LAST_RAW
    LAST_TRACE.clear()
    LAST_GUARDS.clear()
    LAST_TOOL_TEXT.clear()
    # Facts the agent may always quote: its rules, each model's validated accuracy,
    # the fault level names (73% opening, 130 bar...) and the cost assumptions
    LAST_TOOL_TEXT.extend([SYSTEM_PROMPT, json.dumps(agent_tools.RELIABILITY),
                           json.dumps(agent_tools.FAULT_DESCRIPTIONS),
                           json.dumps({"rate": agent_tools.DOWNTIME_COST_PER_HOUR,
                                       "hours": agent_tools.UNPLANNED_HOURS,
                                       "planned": agent_tools.PLANNED_HOURS,
                                       "accumulator_levels_bar": [90, 100, 115, 130],
                                       "confidence_threshold_percent": round(agent_tools.CONFIDENCE_THRESHOLD * 100)})])
    # history: earlier chat turns, [{"role": "user" | "assistant", "content": "..."}]
    past = [HumanMessage(h["content"]) if h["role"] == "user"
            else AIMessage(_FAKE_NOTES.sub("", h["content"]).rstrip())
            for h in (history or [])[-10:]]
    # For a recommendation about one cycle, gather the evidence in code first, so the answer
    # rests on the predictions, reliability and driving sensors whichever model is running.
    asked = re.search(r"cycle_id (\d+)", user_message) or re.search(r"cycle (\d+)", user_message)
    content = user_message
    if asked and _RECOMMEND.search(user_message):
        pack = _evidence_pack(int(asked.group(1)))
        if pack:
            content += "\n\nEvidence gathered by the system (tool results):\n" + json.dumps(pack)
            LAST_TOOL_TEXT.append(json.dumps(pack))
            for name in ["get_fault_predictions", "get_model_reliability", "explain_cycle"]:
                LAST_TRACE.append({"name": name, "args": {"cycle_id": int(asked.group(1))}
                                   if name != "get_model_reliability" else {}, "auto": True})
    elif re.search(r"new rows|uploaded|synthetic|the file|my data|new data", user_message, re.I) \
            and not agent_tools.NEW_ROWS.empty:
        summary = agent_tools.list_new_rows()
        content += "\n\nEvidence gathered by the system (list_new_rows):\n" + json.dumps(summary)
        LAST_TOOL_TEXT.append(json.dumps(summary))
        LAST_TRACE.append({"name": "list_new_rows", "args": {}, "auto": True})
    messages = [SystemMessage(SYSTEM_PROMPT), *past, HumanMessage(content)]
    reply = _invoke(messages, notify)

    # Keep answering tool calls until the model replies with plain text
    for _ in range(8):
        if not reply.tool_calls:
            break
        messages.append(reply)
        for call in reply.tool_calls:
            print(f"  [agent is calling tool: {call['name']}({call['args']})]")
            LAST_TRACE.append({"name": call["name"], "args": dict(call["args"])})
            try:
                result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
            except Exception as err:
                result = {"error": str(err)}
            LAST_TOOL_TEXT.append(json.dumps(result))
            messages.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"],
                                        name=call["name"]))
        reply = _invoke(messages, notify)

    LAST_RAW = _text(reply) or "(The agent returned no text. Try again.)"
    match = re.search(r"cycle_id (\d+)", user_message) or re.search(r"cycle (\d+)", user_message)
    if match:
        text = _apply_guardrails(LAST_RAW, int(match.group(1)), notify, user_message)
    else:
        text = LAST_RAW
        if _FAKE_NOTES.search(text):
            text = _FAKE_NOTES.sub("", text).rstrip()
            LAST_GUARDS.append("fake_safety_notes_removed")
        if _PLACEHOLDER.search(text):
            text = _PLACEHOLDER.sub("(not available without a specific cycle)", text)
            LAST_GUARDS.append("placeholder_filled")
        untraced = _untraced_numbers(text)
        if untraced:
            text += ("\n\n**Safety notes (added automatically):**\n- These figures do not come from "
                     "the models and should be ignored: " + ", ".join(untraced) + ".")
            LAST_GUARDS.append("untraced_numbers_flagged")
    if LAST_GUARDS:
        print(f"  [guardrails added: {', '.join(LAST_GUARDS)}]")
    return _clean_cycle_ids(text)


if __name__ == "__main__":
    # python3 ../agent.py 5          -> recommendation only
    # python3 ../agent.py 5 notify   -> recommendation + notification
    cycle_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    notify = len(sys.argv) > 2 and sys.argv[2] == "notify"
    print(f"\nAsking the agent about cycle {cycle_id}...\n")
    try:
        ask = f"Analyze cycle {cycle_id} and give me a maintenance recommendation."
        if notify:
            ask += " Then send the notification its risk level requires."
        answer = run_agent(ask, notify=notify)
    except Exception as err:
        print(f"\nERROR: {err}")
        sys.exit(1)
    print("\n" + "=" * 60)
    print("AGENT RECOMMENDATION")
    print("=" * 60)
    print(answer)
