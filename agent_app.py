"""
Hydraulic Maintenance Agent: a standalone chat app for the agent (separate from the dashboard).

Run from the folder that contains hydraulic_models.joblib:
    streamlit run ../agent_app.py --server.port 8502
(Port 8502 lets it run next to the dashboard, which uses 8501.)

It uses the same agent as everything else: Gemini first (GEMINI_API_KEY), the local
Ollama model as backup. Under every answer it shows the tools the agent used and the
safety checks (guardrails) that fired, so no Terminal is needed.

Three tabs:
    Chat                      ask the agent anything
    Upload or generate data   score your own cycles (CSV) or synthetic ones, then ask the agent
    Enter features            type feature values one by one, see the prediction, ask the agent
"""
import os
import re
import time

import pandas as pd
import streamlit as st

import agent_tools
import analytics
import answer_charts
from agent_tools import TEST_CYCLES, FEATURE_COLS, MODELS

agent_tools.sync_new_rows()     # uploaded or synthetic rows loaded in the other app (shared file)

st.set_page_config(page_title="Hydraulic Maintenance Agent", layout="wide")
FAULT_LABELS = {"valve_condition": "Valve", "pump_leakage": "Pump leakage",
                "cooler_condition": "Cooler", "accumulator_pressure": "Accumulator"}
LEVEL_COLOR = {"HIGH": "red", "MEDIUM": "orange", "LOW": "blue", "NONE": "green"}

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
    "sensor_evidence_added": "Added the sensor evidence the answer left out",
    "risk_level_fixed": "Corrected a risk level the model got wrong",
    "fake_safety_notes_removed": "Removed a 'safety notes' section the model wrote itself",
    "placeholder_filled": "Filled in a placeholder the model left in (cost)",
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
    with st.expander(f"How the agent got this answer · {len(meta['trace'])} tool call(s)"
                     + (f" · {len(meta['guards'])} safety check(s)" if meta["guards"] else "")):
        if meta["trace"]:
            st.markdown("**Steps**\n" + "\n".join(
                f"{i}. {TOOL_LABELS.get(t['name'], t['name'])}{describe_args(t['args'])} · `{t['name']}`"
                + (" · *gathered automatically before the model answered*" if t.get("auto") else "")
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
    mode, cid = answer_charts.pick(question, None, list(agent.LAST_TRACE))
    return answer, {"trace": list(agent.LAST_TRACE), "guards": list(agent.LAST_GUARDS),
                    "model": model, "seconds": round(time.time() - t0, 1), "mode": mode, "cid": cid}


def show_chart(meta, key):
    """A chart under every answer, drawn from the models (not from the language model's text)."""
    if not meta:
        return
    fig = answer_charts.chart(meta.get("mode"), meta.get("cid"))
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Sidebar: what the agent is and what it can do
# ---------------------------------------------------------------------------
backend = os.environ.get("AGENT_BACKEND", "auto").lower()
has_key = bool(os.environ.get("GEMINI_API_KEY"))
with st.sidebar:
    st.header("Agent status")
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
    st.caption(f"Cycles are numbered 1 to {N_HELD_OUT}, as on the dashboard. Uploaded, synthetic or "
               "typed-in cycles are called 'new row 1, 2, ...'. Ask it to 'send an alert' and it will.")
    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Page: three tabs
# ---------------------------------------------------------------------------
st.title("Hydraulic Maintenance Agent")
ss = st.session_state
ss.setdefault("messages", [])


def ask_and_show(question, label=None):
    """Runs the agent, shows the answer where it was asked, and adds it to the chat history."""
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    with st.spinner("The agent is checking the models..."):
        answer, meta = ask_agent(question, history)
    with st.container(border=True):
        st.markdown(md_safe(answer))
        show_chart(meta, f"chart-ask-{len(ss.messages)}")
        show_steps(meta)
    ss.messages += [{"role": "user", "content": label or question},
                    {"role": "assistant", "content": answer, "meta": meta}]
    st.caption("Also added to the Chat tab, so you can ask follow-up questions there.")


tab_chat, tab_data, tab_feat = st.tabs(["Chat", "Upload or generate data", "Enter features"])

# ---------------------------------------------------------------------------
# CHAT
# ---------------------------------------------------------------------------
with tab_chat:
    st.caption("Ask about the rig's condition, why a cycle was flagged, what to fix first, how far to trust "
               "the models, the experiments, or any new row you added in the other tabs.")
    if not ss.messages:
        st.markdown("**Try one of these:**")
        cols = st.columns(3)
        for i, q in enumerate(STARTERS):
            if cols[i % 3].button(q, key=f"starter-{i}", width="stretch"):
                ss.pending = q
                st.rerun()
    for i, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            st.markdown(md_safe(m["content"]))
            if m["role"] == "assistant":
                show_chart(m.get("meta"), f"chart-{i}")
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
            show_chart(meta, f"chart-new-{len(ss.messages)}")
            show_steps(meta)
        ss.messages += [{"role": "user", "content": question},
                        {"role": "assistant", "content": answer, "meta": meta}]

# ---------------------------------------------------------------------------
# UPLOAD OR GENERATE DATA
# ---------------------------------------------------------------------------
LEVELS = {"valve_condition": [100, 90, 80, 73], "pump_leakage": [0, 1, 2], "cooler_condition": [100, 20, 3]}
with tab_data:
    st.caption("Give the agent cycles it has never seen: your own as a CSV, or synthetic cycles with "
               "conditions you choose. Every row is scored, and the agent can analyze any of them.")
    src = st.radio("Data", ["upload", "synthetic"], horizontal=True,
                   format_func=lambda v: {"upload": "Upload a CSV", "synthetic": "Generate synthetic cycles"}[v])
    if src == "upload":
        st.write("The CSV needs the 87 feature columns made by `hydraulic_aggregate.py`. If it also has the "
                 "true condition columns, you will see how often the models agree with them.")
        sample = TEST_CYCLES.sample(20, random_state=7)[FEATURE_COLS + agent_tools.LABEL_COLS]
        st.download_button("Download a sample CSV (20 held-out cycles)", sample.to_csv(index=False),
                           "sample_cycles.csv", "text/csv")
        upfile = st.file_uploader("Upload cycles (CSV)", type="csv")
        if upfile is not None and st.button("Analyze uploaded file", type="primary"):
            try:
                res = agent_tools.load_new_rows(pd.read_csv(upfile), f"uploaded file {upfile.name}")
            except Exception as err:
                res = {"error": f"Could not read the file: {err}"}
            if "error" in res:
                st.error(res["error"])
            else:
                st.success(f"Loaded {res['rows']} rows.")
    else:
        st.write("Builds new cycles from real cycles that had the conditions you pick, adds random noise, and "
                 "checks whether the models recover the conditions you set.")
        syn_source = st.radio("Build them from", ["heldout", "train"], horizontal=True,
                              format_func=lambda v: {"heldout": "Held-out cycles (fair test)",
                                                     "train": "Training cycles (sanity check)"}[v])
        c1, c2, c3, c4, c5 = st.columns(5)
        v_lvl = c1.selectbox("Valve (%)", LEVELS["valve_condition"], index=3)
        p_lvl = c2.selectbox("Pump leakage", LEVELS["pump_leakage"], index=2,
                             format_func=lambda v: {0: "0: none", 1: "1: weak", 2: "2: severe"}[v])
        c_lvl = c3.selectbox("Cooler (%)", LEVELS["cooler_condition"], index=1)
        n_syn = c4.slider("Cycles", 5, 100, 30, step=5)
        noise_syn = c5.slider("Noise (% of std. dev.)", 0, 50, 10, step=5) / 100
        if st.button("Generate and analyze", type="primary"):
            syn = agent_tools.make_synthetic(n_syn, v_lvl, p_lvl, c_lvl, noise_syn,
                                             seed=int(time.time()) % 10000, source=syn_source)
            if syn.empty:
                st.error("No cycles have this combination of conditions; pick another.")
            else:
                where = "held-out" if syn_source == "heldout" else "training"
                res = agent_tools.load_new_rows(syn, f"{n_syn} synthetic cycles from {where} cycles: valve "
                                                     f"{v_lvl}%, pump {p_lvl}, cooler {c_lvl}%, {noise_syn:.0%} noise")
                st.success(f"Generated {res['rows']} synthetic cycles.")

    if not agent_tools.NEW_ROWS.empty:
        scored = agent_tools.score_new_rows()
        rh1, rh2 = st.columns([4, 1])
        rh1.markdown(f"#### Results · {agent_tools.NEW_SOURCE}")
        if rh2.button("Clear new data", width="stretch", help="Remove these rows from both apps; the held-out cycles stay"):
            agent_tools.clear_new_rows()
            st.rerun()
        st.caption("Shared with the dashboard: refresh it to see these rows there too.")
        m = st.columns(5)
        m[0].metric("Rows", len(scored))
        m[1].metric("Need maintenance", int(scored["risk"].isin(["HIGH", "MEDIUM"]).sum()))
        for col, f in zip(m[2:], MODELS):
            if f + "_correct" in scored:
                col.metric(f"{FAULT_LABELS[f]}: model agrees", f"{scored[f + '_correct'].mean():.0%}")
        show = scored.rename(columns={**FAULT_LABELS, "cost_at_risk_usd": "cost at risk ($)"})
        show = show[[c for c in show.columns if not c.endswith("_correct")]]
        st.dataframe(show, hide_index=True, width="stretch", height=240)
        r1, r2 = st.columns([1, 3])
        pick = int(r1.number_input("New row to analyze", 1, len(scored), 1))
        r2.write("")
        if r2.button(f"Ask the agent about new row {pick}", type="primary"):
            ask_and_show(f"Analyze new row {pick} and give me a maintenance recommendation.")
        st.caption("You can also ask about these rows in the Chat tab, for example \"Why is new row 3 high risk?\"")

# ---------------------------------------------------------------------------
# ENTER FEATURES ONE BY ONE
# ---------------------------------------------------------------------------
with tab_feat:
    st.caption("Build a cycle yourself: start from a healthy cycle or a real one, change the feature values, and "
               "the models predict again instantly. Then ask the agent what it means.")
    ranges = agent_tools.feature_ranges()
    key_feats = agent_tools.key_features()
    b1, b2, b3 = st.columns([2, 1, 1])
    base_choice = b1.radio("Start from", ["healthy", "cycle"], horizontal=True,
                           format_func=lambda v: {"healthy": "A typical healthy cycle", "cycle": "A held-out cycle"}[v])
    base_cycle = int(b2.number_input("Cycle", 1, N_HELD_OUT, 6, disabled=base_choice == "healthy"))
    base_key = "healthy" if base_choice == "healthy" else f"cycle-{base_cycle}"
    base_vals = (agent_tools.typical_healthy_cycle() if base_choice == "healthy"
                 else TEST_CYCLES.iloc[base_cycle - 1][FEATURE_COLS].to_dict())
    if b3.button("Reset values", width="stretch") or ss.get("wi_base") != base_key:
        for f in key_feats:
            ss[f"wi_{f}"] = float(base_vals[f])
        ss.wi_base = base_key
        ss.wi_table_ver = ss.get("wi_table_ver", 0) + 1

    vals = dict(base_vals)
    st.markdown("**The features the models rely on most**")
    in_cols = st.columns(4)
    for i, f in enumerate(key_feats):
        lo, hi = float(ranges.at[f, "min"]), float(ranges.at[f, "max"])
        pad = (hi - lo) * 0.5 or abs(lo) * 0.1 or 1.0
        vals[f] = in_cols[i % 4].number_input(
            agent_tools.nice_name(f), min_value=lo - pad, max_value=hi + pad, step=(hi - lo) / 50 or 0.001,
            format="%.5g", key=f"wi_{f}", help=f"{f}: seen from {lo:.5g} to {hi:.5g} in the data")
    with st.expander("All 87 features (edit any value in the table)"):
        other = [f for f in FEATURE_COLS if f not in key_feats]
        table = pd.DataFrame({"feature": other, "name": [agent_tools.nice_name(f) for f in other],
                              "value": [float(base_vals[f]) for f in other]})
        edited = st.data_editor(table, disabled=["feature", "name"], hide_index=True, width="stretch",
                                height=300, key=f"wi_table_{ss.wi_table_ver}")
        for f, v in zip(edited["feature"], edited["value"]):
            vals[f] = float(v)

    changed = [f for f in FEATURE_COLS if abs(vals[f] - float(base_vals[f])) > 1e-12]
    outside = [f for f in changed if not ranges.at[f, "min"] <= vals[f] <= ranges.at[f, "max"]]
    wi_preds = agent_tools.predict_features(vals)
    base_preds = agent_tools.predict_features(base_vals)
    wi_risk = agent_tools.risk_from_predictions(wi_preds)
    verdict = (":red[**FAIL: maintenance required**]" if wi_risk["check"] == "FAIL"
               else ":green[**PASS: no maintenance required**]")
    st.markdown(f"#### Prediction · {verdict} · :{LEVEL_COLOR[wi_risk['risk_level']]}[{wi_risk['risk_level']} risk]"
                + (f" · cost at risk \\${wi_risk['cost_estimate']['cost_at_risk_usd']:,}"
                   if wi_risk["cost_estimate"]["cost_at_risk_usd"] else "")
                + f" · {len(changed)} feature(s) changed")
    res_cols = st.columns(4)
    for col, f in zip(res_cols, FAULT_LABELS):
        p = wi_preds[f]
        with col:
            if p["status"] == "not_available":
                st.metric(FAULT_LABELS[f], "No model", "check by hand", delta_color="off")
                continue
            moved = p["predicted_value"] != base_preds[f]["predicted_value"]
            st.metric(FAULT_LABELS[f], p["description"].split(" (")[0],
                      f"was {base_preds[f]['description'].split(' (')[0]}" if moved else None, delta_color="inverse")
            st.caption(f"{p['confidence']:.0%} confident" + (" · uncertain" if p["status"] == "uncertain" else ""))
    g1, g2 = st.columns([1, 1.2])
    g1.plotly_chart(analytics.whatif_feature_chart(base_vals, vals, key_feats, changed), width="stretch")
    g2.plotly_chart(analytics.whatif_probability_chart(base_vals, vals), width="stretch")
    if outside:
        st.warning("Outside the range seen in the data, so these predictions are extrapolations: "
                   + ", ".join(agent_tools.nice_name(f) for f in outside))
    if st.button("Ask the agent about this cycle", type="primary", key="wi-ask"):
        agent_tools.load_new_rows(pd.DataFrame([vals]), "typed-in cycle (feature values entered by hand)")
        note = ("I built this cycle by starting from "
                + ("a typical healthy cycle" if base_choice == "healthy" else f"cycle {base_cycle}")
                + (" and changing: " + "; ".join(f"{agent_tools.nice_name(f)} from {base_vals[f]:.5g} to {vals[f]:.5g}"
                                                 for f in changed[:10]) if changed else " without changes") + ".")
        ask_and_show(f"Analyze new row 1 and give me a maintenance recommendation. {note}",
                     label=f"Analyze my typed-in cycle. {note}")
        st.caption("The typed-in cycle replaced any uploaded or synthetic rows.")
