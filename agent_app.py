"""
Hydraulic Maintenance Agent: a standalone chat app for the agent (separate from the dashboard).

Run from the folder that contains hydraulic_models.joblib:
    streamlit run ../agent_app.py --server.port 8502
(Port 8502 lets it run next to the dashboard, which uses 8501.)

It uses the same agent as everything else: Gemini first (GEMINI_API_KEY), the local
Ollama model as backup. Under every answer it shows the tools the agent used and the
safety checks (guardrails) that fired, so no Terminal is needed.
"""
import os
import re
import time

import streamlit as st

import agent_tools

st.set_page_config(page_title="Hydraulic Maintenance Agent", page_icon="🤖", layout="centered")

N_HELD_OUT = len(agent_tools.TEST_CYCLES)
TOOL_LABELS = {
    "get_fault_predictions": "Checked the fault predictions",
    "get_feature_importance": "Looked up which sensors a model relies on",
    "get_model_reliability": "Checked how reliable each model is on unseen runs",
    "get_risk_assessment": "Assessed the risk level, recipients and cost",
    "explain_cycle": "Explained which sensors drove the prediction",
    "get_fleet_overview": "Reviewed the whole fleet of cycles",
    "send_notification": "Sent an alert and created a work order",
    "list_new_rows": "Checked the uploaded or synthetic data",
    "list_experiments": "Listed the experiment files",
    "run_experiment": "Ran an experiment",
    "get_experiment_results": "Read saved experiment results",
    "list_available_cycles": "Listed available cycles",
}
GUARD_LABELS = {
    "accumulator_note_added": "Added the accumulator manual-check note",
    "accumulator_value_removed": "Removed an accumulator pressure value (no reliable model)",
    "cooler_caveat_added": "Added that the cooler model is unvalidated",
    "valve_caveat_added": "Added the valve physical-check advice",
    "uncertain_flag_added": "Flagged predictions below 60% confidence",
    "notification_sent_by_system": "Sent the alert the model only claimed to send",
    "untraced_numbers_flagged": "Flagged numbers that did not come from the models",
    "evidence_added": "Added the real sensor evidence from the models",
    "maintenance_line_added": "Added the pass/fail line (maintenance required YES/NO)",
    "maintenance_line_fixed": "Corrected a wrong maintenance required YES/NO",
}
STARTERS = ["Does cycle 132 need maintenance?", "What should we fix first?", "Why was cycle 6 flagged?",
            "How far can we trust each model?", "Which experiments are there, and do any beat our models?"]


def md_safe(text):
    """Streamlit reads $...$ as maths; escape dollar signs so costs show as written."""
    return str(text).replace("\\$", "$").replace("$", "\\$")


def to_tool_ids(text):
    """'cycle 6' -> 'cycle_id 5 (dashboard cycle 6)'; 'new row 3' -> its id, for the tools."""
    text = re.sub(r"\bnew row\s+(\d+)",
                  lambda m: f"cycle_id {N_HELD_OUT + int(m.group(1)) - 1} (new row {m.group(1)})",
                  text, flags=re.IGNORECASE)
    return re.sub(r"(?<!_)\bcycle\s+(\d+)",
                  lambda m: f"cycle_id {int(m.group(1)) - 1} (dashboard cycle {m.group(1)})",
                  text, flags=re.IGNORECASE)


def describe_args(args):
    parts = []
    for k, v in args.items():
        if k == "cycle_id":
            parts.append(agent_tools.cycle_label(int(v)))
        elif k in ("fault_type", "name"):
            parts.append(str(v).replace("_", " "))
    return f" ({', '.join(parts)})" if parts else ""


def show_steps(meta):
    if not meta:
        return
    with st.expander(f"🔧 How the agent got this answer · {len(meta['trace'])} tool call(s)"
                     + (f" · {len(meta['guards'])} safety check(s)" if meta["guards"] else "")):
        if meta["trace"]:
            st.markdown("**Steps**\n" + "\n".join(
                f"{i}. {TOOL_LABELS.get(t['name'], t['name'])}{describe_args(t['args'])} · `{t['name']}`"
                for i, t in enumerate(meta["trace"], 1)))
        else:
            st.markdown("**Steps:** answered without calling a tool.")
        if meta["guards"]:
            st.markdown("**Safety checks that changed the answer**\n" + "\n".join(
                f"- {GUARD_LABELS.get(g, g)}" for g in meta["guards"]))
        else:
            st.markdown("**Safety checks:** all passed, nothing added.")
        st.caption(f"Model: {meta['model']} · {meta['seconds']} s")


def ask_agent(question, history):
    import agent
    wants_alert = bool(re.search(r"\b(alert|notify|notification)\b", question, re.IGNORECASE))
    prompt = to_tool_ids(question)
    if wants_alert:
        prompt += " Send the notification its risk level requires."
    t0 = time.time()
    try:
        answer = agent.run_agent(prompt, notify=wants_alert, history=history)
    except Exception as err:
        answer = f"Agent unavailable: {err}"
    model = agent._current[1] + f" ({agent._current[0]})" if agent._current else "none"
    return answer, {"trace": list(agent.LAST_TRACE), "guards": list(agent.LAST_GUARDS),
                    "model": model, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# Sidebar: what the agent is and what it can do
# ---------------------------------------------------------------------------
backend = os.environ.get("AGENT_BACKEND", "auto").lower()
has_key = bool(os.environ.get("GEMINI_API_KEY"))
with st.sidebar:
    st.header("🤖 Agent status")
    if backend == "ollama":
        st.info("Running on the local model (Qwen 2.5 7B through Ollama). Keep the Ollama app open.")
    elif has_key:
        st.success("Gemini key found. Gemini first, local Qwen model as backup.")
    else:
        st.warning("No Gemini key: answers come from the local Qwen model (slower). "
                   "Set GEMINI_API_KEY and restart for Gemini.")
    st.markdown("**What it can use**")
    st.markdown("\n".join(f"- {v}" for k, v in TOOL_LABELS.items() if k != "list_available_cycles"))
    st.markdown("**Rules it follows**\n- Pump leakage: act directly (96% on unseen runs)\n"
                "- Valve: physical check first (91%)\n- Cooler: plausible but unvalidated\n"
                "- Accumulator: never diagnosed, check by hand\n- Below 60% confidence: flagged uncertain")
    st.caption(f"Cycles are numbered 1 to {N_HELD_OUT}, as on the dashboard. Data added in the dashboard's "
               "'Analyze new data' section is called 'new row 1, 2, ...'. Ask it to 'send an alert' and it will.")
    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------
st.title("🔧 Hydraulic Maintenance Agent")
st.caption("Ask about the rig's condition, why a cycle was flagged, what to fix first, how far to trust "
           "the models, or the experiments. Answers come from our tested models through the agent's tools.")
ss = st.session_state
ss.setdefault("messages", [])

if not ss.messages:
    st.markdown("**Try one of these:**")
    cols = st.columns(2)
    for i, q in enumerate(STARTERS):
        if cols[i % 2].button(q, key=f"starter-{i}", width="stretch"):
            ss.pending = q
            st.rerun()

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(md_safe(m["content"]))
        if m["role"] == "assistant":
            show_steps(m.get("meta"))

question = st.chat_input("Ask the maintenance agent...") or ss.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(md_safe(question))
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    with st.chat_message("assistant"):
        with st.spinner("Checking the models..."):
            answer, meta = ask_agent(question, history)
        st.markdown(md_safe(answer))
        show_steps(meta)
    ss.messages += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer, "meta": meta}]
