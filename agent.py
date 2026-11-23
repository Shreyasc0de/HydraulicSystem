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

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

try:                                   # optional: only needed for the local Ollama backend
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

import agent_tools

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
5. Write a short, clear maintenance recommendation: which component needs attention
   first and why, naming the sensors involved. If everything looks healthy, say so
   plainly instead of inventing a problem.

Notifications (only when you are asked to notify):
- Call get_risk_assessment for the cycle. If the level is HIGH, MEDIUM or LOW, call
  send_notification once, with a subject under 10 words and a 2 to 4 sentence message
  written for the listed recipients: the component, what is wrong, how far to trust it,
  and the recommended action. If the level is NONE, do not send anything.
- After sending, say in one line who was notified and at what level.

Be concise and practical, like a technician's report, not an academic summary. Never
present an uncertain or unvalidated prediction with the same certainty as a validated one.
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
    """Get the rule-based risk level (HIGH, MEDIUM, LOW or NONE) for one cycle, the
    reasons, who should be notified and the recommended action."""
    return agent_tools.assess_risk(cycle_id)


@tool
def send_notification(cycle_id: int, subject: str, message: str) -> dict:
    """Send a maintenance notification for one cycle. The risk level and recipients
    are set automatically from the risk assessment. Write the subject (under 10 words)
    and a short message (2 to 4 sentences) for the recipients: which component, what
    is wrong, how far to trust it, and what to do."""
    return agent_tools.send_notification(cycle_id, subject, message)


TOOLS = [get_fault_predictions, get_feature_importance, get_model_reliability,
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

_UNVALIDATED = re.compile(r"unvalidated|not (been )?(independently )?validated|could not be validated|"
                          r"cannot be validated|not independently|no independent", re.I)
_CHECK = re.compile(r"physical|verify|confirm|check", re.I)
_ACC_LEVEL = re.compile(r"\b(90|100|115|130)\s*bar\b", re.I)


def _apply_guardrails(text, cycle_id, notify):
    """Code-level checks that do not depend on the model behaving. They add any caveat the
    model left out, and send the notification if the model only claimed to send it."""
    notes = []
    preds = agent_tools.get_fault_predictions(cycle_id)
    if "error" in preds:
        return text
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

    if notify:
        sent = any(t["name"] == "send_notification" for t in LAST_TRACE)
        risk = agent_tools.assess_risk(cycle_id)
        if not sent and risk["risk_level"] != "NONE":
            body = (text.strip() + ("\n\n" + " ".join(notes) if notes else ""))[:1500]
            result = agent_tools.send_notification(
                cycle_id, f"{risk['risk_level'].title()} risk on hydraulic rig, cycle {cycle_id + 1}", body)
            notes.append(f"Notification sent at {result.get('level')} level to "
                         f"{', '.join(result.get('recipients', []))} (sent by the system).")
            LAST_GUARDS.append("notification_sent_by_system")

    if notes:
        text = text.rstrip() + "\n\n**Safety notes (added automatically):**\n" + \
            "\n".join(f"- {n}" for n in notes)
    return text


def run_agent(user_message: str, notify: bool = False) -> str:
    """notify=True also gives the agent the send_notification tool."""
    global LAST_RAW
    LAST_TRACE.clear()
    LAST_GUARDS.clear()
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(user_message)]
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
            messages.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"],
                                        name=call["name"]))
        reply = _invoke(messages, notify)

    LAST_RAW = _text(reply) or "(The agent returned no text. Try again.)"
    match = re.search(r"cycle (\d+)", user_message)
    if match:
        text = _apply_guardrails(LAST_RAW, int(match.group(1)), notify)
        if LAST_GUARDS:
            print(f"  [guardrails added: {', '.join(LAST_GUARDS)}]")
        return text
    return LAST_RAW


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
