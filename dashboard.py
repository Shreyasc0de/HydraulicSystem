"""
Hydraulic Systems Health Monitor: Streamlit dashboard.

Run from the folder that contains hydraulic_models.joblib:
    streamlit run ../dashboard.py

Layout
    Sidebar   the maintenance agent as a chatbot, on every tab; every answer comes with a chart
    Live      control room, sensor feed, the agent's latest recommendation, alerts, work orders
    Cycle     one cycle in detail: gauges, where its sensors sit, why the models predicted it
    Analysis  risk across all cycles, data leakage, model choice, experiments, comparisons
    Data      upload or generate cycles, and enter feature values one by one (what-if)

GEMINI_API_KEY (or the local Ollama model) is needed only for the agent. All cycles shown
are held-out cycles: neither they nor their runs were used to train the valve or pump models.
"""
import os
import re
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from agent_tools import (get_fault_predictions, TEST_CYCLES, MODELS, SEVERITY_SCORE,
                         FEATURE_COLS, RELIABILITY, assess_risk, send_notification,
                         read_notifications, NOTIFICATIONS_FILE, WORK_ORDERS_FILE,
                         FEEDBACK_FILE, read_work_orders, record_feedback, read_feedback,
                         DOWNTIME_COST_PER_HOUR, explain_cycle)
import agent_tools
import analytics
import answer_charts
import experiments_runner as er

agent_tools.sync_new_rows()     # uploaded or synthetic rows loaded in the other app (shared file)

st.set_page_config(page_title="Hydraulic Systems Health Monitor", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Look: dark control-room style everywhere (the page theme itself comes from
# .streamlit/config.toml; this adds cards, tabs and a wider sidebar for the chat)
# ---------------------------------------------------------------------------
st.markdown("""<style>
.block-container {padding-top: 1.4rem;}
section[data-testid="stSidebar"] {width: 400px !important; min-width: 400px !important;}
div[data-testid="stMetricDelta"] svg {display: none;}
div[data-testid="stMetric"] {background: radial-gradient(120% 90% at 0% 0%, #161b2e 0%, #11161f 70%);
    border: 1px solid #222a35; border-radius: 14px; padding: 12px 16px;}
div[data-testid="stMetricLabel"] p {letter-spacing: .08em; text-transform: uppercase; font-size: 11px; color: #7d8590;}
.stTabs [data-baseweb="tab-list"] {gap: 6px; background: #11161f; padding: 6px; border-radius: 12px;
    border: 1px solid #222a35;}
.stTabs [data-baseweb="tab"] {border-radius: 9px; padding: 6px 16px; font-weight: 600;}
.stTabs [aria-selected="true"] {background: #1f2937 !important;}
.pill {display:inline-block; padding:3px 12px; border-radius:20px; font-weight:700; font-size:13px; border:1px solid;}
.pill.fail {color:#f85149; border-color:#f85149; background:rgba(248,81,73,.12);}
.pill.pass {color:#3fb950; border-color:#3fb950; background:rgba(63,185,80,.12);}
.subtle {color:#7d8590; font-size:13px;}
</style>""", unsafe_allow_html=True)

FAULT_LABELS = {"cooler_condition": "Cooler Condition", "valve_condition": "Valve Condition",
                "pump_leakage": "Pump Leakage", "accumulator_pressure": "Accumulator Pressure"}
SPEEDS = {"Real time (60 s per cycle)": 60, "Demo (10 s per cycle)": 10, "Fast demo (3 s per cycle)": 3}
COOLDOWN = 15          # cycles: no repeat alert at the same or lower level within 15 minutes of rig time
RANK = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
LEVEL_ICON = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟡", "NONE": "🟢"}
SENSORS = {"PS1_mean": "Pressure PS1 (bar)", "PS2_mean": "Pressure PS2 (bar)",
           "EPS1_mean": "Motor power EPS1 (W)", "FS1_mean": "Flow FS1 (l/min)",
           "TS1_mean": "Temperature TS1 (°C)", "VS1_mean": "Vibration VS1 (mm/s)",
           "CE_mean": "Cooling efficiency CE (%)", "SE_mean": "Efficiency SE (%)"}
TOOL_SHORT = {"get_fault_predictions": "predictions", "get_model_reliability": "reliability",
              "get_feature_importance": "importance", "get_risk_assessment": "risk",
              "send_notification": "notify", "explain_cycle": "explain", "get_fleet_overview": "fleet",
              "list_new_rows": "new rows"}
GUARD_LABELS = {
    "accumulator_note_added": "Added the accumulator manual-check note",
    "accumulator_value_removed": "Removed an accumulator pressure value",
    "cooler_caveat_added": "Added that the cooler model is unvalidated",
    "valve_caveat_added": "Added the valve physical-check advice",
    "uncertain_flag_added": "Flagged predictions below 60% confidence",
    "notification_sent_by_system": "Sent the alert the model only claimed to send",
    "untraced_numbers_flagged": "Flagged numbers that did not come from the models",
    "evidence_added": "Added the real sensor evidence",
    "sensor_evidence_added": "Added the sensor evidence the answer left out",
    "maintenance_line_added": "Added the pass/fail line",
    "maintenance_line_fixed": "Corrected a wrong pass/fail answer",
    "risk_level_fixed": "Corrected a wrong risk level",
    "placeholder_filled": "Filled in a placeholder the model left in",
    "fake_safety_notes_removed": "Removed a safety-notes section the model wrote itself",
}
HAS_KEY = bool(os.environ.get("GEMINI_API_KEY")) or os.environ.get("AGENT_BACKEND", "auto").lower() != "gemini"
START_POS = 59         # the replay opens one hour into the rig's run, so the charts already show history

ss = st.session_state
for key, default in {"live": False, "live_pos": START_POS, "live_last": 0.0, "live_sig": None,
                     "live_reco": None, "live_reco_cycle": None, "live_log": [],
                     "live_risk_sig": None, "live_seen_alerts": 0, "alert_hist": {},
                     "live_trace": [], "live_model": None, "live_guards": [],
                     "chat": [], "pending_chat": None, "inspect": 1}.items():
    ss.setdefault(key, default)


import inspect as _inspect
_SPARK = "chart_data" in _inspect.signature(st.metric).parameters     # newer Streamlit draws sparklines


def kpi(col, label, value, delta=None, spark=None, delta_color="off"):
    """A metric card, with a sparkline when this Streamlit version supports it."""
    extra = {"chart_data": list(spark), "chart_type": "area"} if (_SPARK and spark is not None) else {}
    col.metric(label, value, delta, delta_color=delta_color, **extra)


def md_safe(text):
    """Streamlit reads $...$ as maths; escape dollar signs so costs show as written."""
    return str(text).replace("\\$", "$").replace("$", "\\$")


def trust_text(fault):
    r = RELIABILITY[fault]
    if r["validated_accuracy"] is not None:
        return f"{r['trust_level'].capitalize()} trust: {r['validated_accuracy']*100:.0f}% on unseen runs"
    return {"unvalidated": "Not independently validated", "none": "No reliable model"}[r["trust_level"]]


def maint_pill(risk):
    return (f"<span class='pill fail'>FAIL · maintenance required · {risk['risk_level']}</span>"
            if risk["check"] == "FAIL" else
            f"<span class='pill pass'>PASS · no maintenance required · {risk['risk_level']}</span>")


def to_tool_ids(text):
    """'cycle 57' -> 'cycle_id 56 (dashboard cycle 57)'; 'new row 3' -> its cycle_id, for the tools."""
    text = re.sub(r"\bnew row\s+(\d+)",
                  lambda m: f"cycle_id {len(TEST_CYCLES) + int(m.group(1)) - 1} (new row {m.group(1)})",
                  text, flags=re.IGNORECASE)
    return re.sub(r"(?<!_)\bcycle\s+(\d+)",
                  lambda m: f"cycle_id {int(m.group(1)) - 1} (dashboard cycle {m.group(1)})",
                  text, flags=re.IGNORECASE)


def ask_in_chat(question, label=None):
    """Sends a question from any tab to the sidebar agent (answered on the next run)."""
    ss.pending_chat = {"q": question, "label": label or question}
    st.rerun()


# ---------------------------------------------------------------------------
# SIDEBAR: the maintenance agent as a chatbot, with a chart under every answer
# ---------------------------------------------------------------------------
def render_answer(msg, idx):
    st.markdown(md_safe(msg["content"]))
    fig = answer_charts.chart(msg.get("mode"), msg.get("cid"))
    if fig is not None:
        st.plotly_chart(fig, width="stretch", key=f"ans-chart-{idx}", config={"displayModeBar": False})
    meta = msg.get("meta")
    if meta:
        with st.expander(f"How the agent got this answer · {len(meta['trace'])} step(s)"
                         + (f" · {len(meta['guards'])} check(s)" if meta["guards"] else "")):
            if meta["trace"]:
                st.markdown("\n".join(f"{i}. `{t['name']}`" + (" · gathered automatically" if t.get("auto") else "")
                                      for i, t in enumerate(meta["trace"], 1)))
            else:
                st.markdown("Answered without a tool.")
            st.markdown("**Safety checks:** " + ("; ".join(GUARD_LABELS.get(g, g) for g in meta["guards"])
                                                 if meta["guards"] else "all passed, nothing added."))
            st.caption(f"{meta['model']} · {meta['seconds']} s · chart drawn from the models, not the language model")


def run_chat(question, label):
    """Asks the agent; the live cycle and the latest alert are added only when the question needs them."""
    q = question.lower()
    prompt = to_tool_ids(question)
    if re.search(r"\b(this|current|live) cycle\b|\bright now\b", q):
        prompt = re.sub(r"\b(this|the current|current|the live|live) cycle\b",
                        f"cycle_id {ss.live_pos} (dashboard cycle {ss.live_pos + 1})", prompt, flags=re.I)
    if re.search(r"latest alert|last alert|just (got|raised|sent)", q):
        last = read_notifications(1)
        if last:
            prompt += (f" (The latest alert was for cycle_id {last[0]['cycle_id']} "
                       f"(dashboard cycle {last[0]['cycle_id'] + 1}), level {last[0]['level']}.)")
    notify = bool(re.search(r"\b(notify|alert the|send (an |the )?alert|tell the team)\b", q))
    if notify:
        prompt += " Send the notification its risk level requires."
    t0 = time.time()
    history = [{"role": m["role"], "content": m["content"]} for m in ss.chat]
    trace, guards, model = [], [], "none"
    if not HAS_KEY:
        answer = "No agent backend is available. Set GEMINI_API_KEY, or allow the local Ollama model."
    else:
        try:
            import agent as _agent
            answer = _agent.run_agent(prompt, notify=notify, history=history)
            trace, guards = list(_agent.LAST_TRACE), list(_agent.LAST_GUARDS)
            model = _agent._current[1] if _agent._current else "agent"
        except Exception as err:
            answer = f"Agent unavailable: {err}"
    mode, cid = answer_charts.pick(question, ss.live_pos, trace)
    ss.chat += [{"role": "user", "content": label},
                {"role": "assistant", "content": answer, "mode": mode, "cid": cid,
                 "meta": {"trace": trace, "guards": guards, "model": model,
                          "seconds": round(time.time() - t0, 1)}}]


with st.sidebar:
    head_l, head_r = st.columns([3, 1])
    head_l.markdown("### Maintenance Agent")
    if head_r.button("Clear", width="stretch"):
        ss.chat = []
        st.rerun()
    backend = ("Gemini, local model as backup" if os.environ.get("GEMINI_API_KEY")
               else ("local Qwen model" if HAS_KEY else "not available"))
    st.markdown(f"<div class='subtle'>{backend} · live replay at cycle {ss.live_pos + 1} · "
                "every answer comes with a chart</div>", unsafe_allow_html=True)
    picked = None
    starters = st.empty()
    if not ss.chat and not ss.pending_chat:
        with starters.container():
            for q in ["Why is the current cycle flagged?", "What should we fix first?",
                      "How far can we trust each model?", "Do any experiments beat our models?"]:
                if st.button(q, width="stretch", key=f"start-{q}"):
                    picked = q
    convo = st.container(height=640, border=False)
    with convo:
        for i, m in enumerate(ss.chat):
            with st.chat_message(m["role"]):
                if m["role"] == "assistant":
                    render_answer(m, i)
                else:
                    st.markdown(md_safe(m["content"]))
    typed = st.chat_input("Ask the agent… (e.g. why is cycle 6 flagged?)")
    job = None
    if ss.pending_chat:
        job, ss.pending_chat = ss.pending_chat, None
    elif typed or picked:
        job = {"q": typed or picked, "label": typed or picked}
    if job:
        starters.empty()
        with convo:
            st.chat_message("user").markdown(md_safe(job["label"]))
            with st.chat_message("assistant"):
                with st.spinner("Checking the models…"):
                    run_chat(job["q"], job["label"])
                render_answer(ss.chat[-1], len(ss.chat) - 1)


# ---------------------------------------------------------------------------
# HEADER AND TABS
# ---------------------------------------------------------------------------
st.markdown("## Hydraulic Systems Health Monitor")
st.markdown(f"<div class='subtle'>ASDS 5302 · Condition monitoring of hydraulic systems (UCI 447) · "
            f"{len(TEST_CYCLES)} held-out cycles · 17 sensors · 87 features</div>", unsafe_allow_html=True)
tab_live, tab_cycle, tab_analysis, tab_data = st.tabs(
    ["Live Monitoring", "Cycle Detail", "Analysis", "Data & What-If"])


@st.cache_data(show_spinner=False)
def severity_history():
    out = pd.DataFrame(index=TEST_CYCLES.index)
    for fault, model in MODELS.items():
        out[fault] = pd.Series(model.predict(TEST_CYCLES[FEATURE_COLS]), index=TEST_CYCLES.index) \
            .map(SEVERITY_SCORE[fault]).fillna(0)
    return out.reset_index(drop=True)


SEV = severity_history()


def fallback_notification(cycle, risk):
    """Used when the agent is not available: a template message instead of an agent-written one."""
    parts = [r for lv in ["HIGH", "MEDIUM", "LOW"] for r in risk["reasons"][lv]]
    send_notification(cycle, f"Maintenance required: {risk['maintenance_required']} "
                             f"({risk['risk_level'].title()} risk), cycle {cycle + 1}",
                      "; ".join(parts) + ". " + risk["recommended_action"])


def control_room(cycle, preds, risk, interval):
    """The animated control room for one cycle (0-based index in, dashboard number shown)."""
    level, check = risk["risk_level"], risk["check"]
    lc = answer_charts.LEVEL_COLOR
    fired = ss.live_reco_cycle == cycle and ss.live_risk_sig == (cycle, level)
    alerts = read_notifications(8)
    m = {f: preds[f] for f in MODELS}
    model_txt = " · ".join(f"{n}: {m[f]['predicted_value']} ({m[f]['confidence']:.0%})"
                           for f, n in [("valve_condition", "Valve"), ("pump_leakage", "Pump"),
                                        ("cooler_condition", "Cooler")])
    if fired and ss.live_trace:
        agent_txt = (f"{ss.live_model or 'LLM'}: " + " → ".join(TOOL_SHORT.get(t, t) for t in ss.live_trace)
                     + (f" · {len(ss.live_guards)} guardrail(s)" if ss.live_guards else ""))
    elif fired:
        agent_txt = "template alert (agent not available)"
    elif level == "NONE":
        agent_txt = "idle: all healthy"
    else:
        agent_txt = "idle: this risk level was already alerted (15-cycle cooldown)"
    if fired and alerts and alerts[0]["cycle_id"] == cycle:
        orders = [o for o in read_work_orders() if str(o.get("cycle")) == str(cycle + 1)]
        action_txt = f"{alerts[0]['level']} alert → {', '.join(alerts[0]['recipients'])}" + \
            (f" · {orders[-1]['work_order']}" if orders else "")
    elif level == "NONE":
        action_txt = "none needed"
    else:
        action_txt = "watching: " + risk["recommended_action"]
    stages = [
        ("1 · SENSORS", f"17 sensors · {analytics.READINGS_PER_CYCLE:,} readings in 60 s", "#58a6ff"),
        ("2 · FEATURES", "87 features: mean, std, min, max and trend of each sensor", "#79c0ff"),
        ("3 · MODELS", model_txt, "#a371f7"),
        ("4 · RISK RULES", f"{level} risk → maintenance check {check}", lc[level]),
        ("5 · AGENT", agent_txt, "#d2a8ff"),
        ("6 · ACTION", action_txt, lc[level] if fired else "#7d8590"),
    ]
    events = []
    if ss.live_trace:
        events.append((f"agent · cycle {ss.live_reco_cycle + 1}", "called " + " → ".join(ss.live_trace), "#d2a8ff"))
        for g in ss.live_guards:
            events.append(("guardrail", g.replace("_", " "), "#d29922"))
    for a in alerts:
        events.append((f"{a['time'][11:19]} · cycle {a['cycle_id'] + 1}",
                       f"{a['level']} alert → {', '.join(a['recipients'])}: {a['subject']}",
                       lc.get(a["level"], "#c9d1d9")))
    return analytics.control_room_html(cycle + 1, interval, ss.live, stages, events)


# ===========================================================================
# LIVE
# ===========================================================================
with tab_live:
    st.markdown("<div class='subtle'>Replay of the held-out cycles in the order they were recorded; on the "
                "real rig a cycle finishes every 60 seconds. When the rig enters a new risk level the agent "
                "writes a recommendation and notifies the right people (no repeat within 15 cycles).</div>",
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    speed_label = c1.selectbox("Playback speed", list(SPEEDS), index=1)
    sensor = c2.selectbox("Sensor for the candlesticks", list(SENSORS), format_func=SENSORS.get,
                          index=list(SENSORS).index("TS1_mean"))
    if c3.button("Pause" if ss.live else "Start live replay", width="stretch", type="primary"):
        ss.live = not ss.live
        ss.live_last = time.time()
        st.rerun()
    if c4.button("Reset", width="stretch"):
        ss.update(live=False, live_pos=START_POS, live_last=0.0, live_sig=None, live_reco=None,
                  live_reco_cycle=None, live_log=[], live_risk_sig=None, live_seen_alerts=0,
                  alert_hist={}, live_trace=[], live_guards=[], live_model=None)
        for f in (NOTIFICATIONS_FILE, WORK_ORDERS_FILE, FEEDBACK_FILE):
            open(f, "w").close()
        st.rerun()
    interval = SPEEDS[speed_label]

    @st.fragment(run_every=interval if ss.live else None)
    def live_panel():
        if ss.live and time.time() - ss.live_last >= interval - 0.5:
            if ss.live_pos < len(TEST_CYCLES) - 1:
                ss.live_pos += 1
            else:
                ss.live = False
            ss.live_last = time.time()
        cycle = ss.live_pos
        preds = get_fault_predictions(cycle)
        risk = assess_risk(cycle)
        orders = read_work_orders()
        lo = max(0, cycle - 59)
        hist = SEV.iloc[lo:cycle + 1]
        fleet = answer_charts._fleet().iloc[lo:cycle + 1]
        k1, k2, k3, k4 = st.columns(4)
        kpi(k1, "Rig health index", f"{100 - hist.iloc[-1].mean():.0f} / 100",
            f"cycle {cycle + 1} of {len(TEST_CYCLES)} · rig time {cycle // 60:02d}h {cycle % 60:02d}m",
            spark=(100 - hist.mean(axis=1)).round(1))
        kpi(k2, "Maintenance check", risk["check"], f"{risk['risk_level']} risk",
            spark=(fleet["check"] == "FAIL").astype(int),
            delta_color="inverse" if risk["check"] == "FAIL" else "normal")
        kpi(k3, "Cost at risk (est.)", f"${risk['cost_estimate']['cost_at_risk_usd']:,}",
            f"${risk['cost_estimate']['avoidable_cost_usd']:,} avoidable by repairing now", spark=fleet["cost"])
        kpi(k4, "Open work orders", len([o for o in orders if o.get("status") == "Open"]),
            f"{len(read_notifications(100000))} alerts sent")

        room = st.container()

        # change log of predicted levels
        sig = tuple((f, preds[f]["predicted_value"], preds[f]["status"]) for f in MODELS)
        if sig != ss.live_sig:
            if ss.live_sig is not None:
                old = {f: (v, s_) for f, v, s_ in ss.live_sig}
                changes = [f"{FAULT_LABELS[f]}: {preds[f]['description']}"
                           + (" (uncertain)" if preds[f]["status"] == "uncertain" else "")
                           for f in MODELS if old[f] != (preds[f]["predicted_value"], preds[f]["status"])]
                ss.live_log.insert(0, {"cycle": cycle + 1, "change": "; ".join(changes)})
            ss.live_sig = sig

        # alert when the rig enters a risk level not alerted at the same or higher level recently
        level = risk["risk_level"]
        recent = any(RANK[lv] >= RANK[level] and cycle - c < COOLDOWN for lv, c in ss.alert_hist.items())
        if ss.live and level != "NONE" and not recent and ss.live_risk_sig != (cycle, level):
            ss.live_risk_sig = (cycle, level)
            ss.alert_hist[level] = cycle
            if HAS_KEY:
                with st.spinner(f"{level} risk detected. The agent is analyzing cycle {cycle + 1} and notifying…"):
                    try:
                        import agent as _agent
                        ss.live_reco = _agent.run_agent(
                            f"Analyze cycle_id {cycle} (dashboard cycle {cycle + 1}) and give me a "
                            "maintenance recommendation. Then send the notification its risk level requires.",
                            notify=True)
                        ss.live_trace = [t["name"] for t in _agent.LAST_TRACE]
                        ss.live_guards = list(_agent.LAST_GUARDS)
                        ss.live_model = _agent._current[1] if _agent._current else None
                    except Exception as err:
                        ss.live_reco = f"Agent unavailable: {err}"
                        ss.live_trace, ss.live_model, ss.live_guards = [], None, []
                        fallback_notification(cycle, risk)
            else:
                ss.live_trace, ss.live_model, ss.live_guards = [], None, []
                fallback_notification(cycle, risk)
            ss.live_reco_cycle = cycle

        with room:
            html_doc = control_room(cycle, preds, risk, interval)
            if hasattr(st, "iframe"):
                st.iframe(html_doc, height=790)
            else:
                components.html(html_doc, height=790)

        # sensor feed: ticker, one candle per cycle, model confidence
        with st.container(key="livefeed"):
            st.markdown(analytics.feed_header(cycle + 1, ss.live), unsafe_allow_html=True)
            fc1, fc2 = st.columns([1.75, 1])
            candles, foot = analytics.candle_chart(sensor.split("_")[0], SENSORS[sensor], cycle + 1)
            fc1.plotly_chart(candles, width="stretch", theme=None)
            fc1.markdown(foot, unsafe_allow_html=True)
            fc2.plotly_chart(analytics.confidence_chart(preds, risk), width="stretch", theme=None)

        alerts = read_notifications(20)
        total = len(read_notifications(100000))
        if total > ss.live_seen_alerts and alerts:
            a = alerts[0]
            st.toast(f"{LEVEL_ICON[a['level']]} {a['level']}: {a['subject']}")
            ss.live_seen_alerts = total

        r1, r2 = st.columns([1, 1])
        with r1:
            st.markdown("#### Latest agent recommendation")
            if ss.live_reco:
                with st.container(border=True, height=330):
                    st.caption(f"Cycle {ss.live_reco_cycle + 1}")
                    st.markdown(md_safe(ss.live_reco))
            elif not HAS_KEY:
                st.info("No agent backend: alerts use a template message.")
            else:
                st.caption("Start the live replay: the agent writes one when the rig enters a new risk level.")
            if ss.live_log:
                with st.expander("Change log"):
                    st.dataframe(pd.DataFrame(ss.live_log[:30]), hide_index=True, width="stretch")
        with r2:
            st.markdown("#### Alerts and technician sign-off")
            if alerts:
                fb = read_feedback()
                verdict = {"confirmed": "✅ confirmed", "false_alarm": "❌ false alarm"}
                st.dataframe(pd.DataFrame([{
                    "level": f"{LEVEL_ICON[a['level']]} {a['level']}", "cycle": a["cycle_id"] + 1,
                    "to": ", ".join(a["recipients"]), "cost at risk": f"${a.get('cost_at_risk_usd', 0):,}",
                    "technician": verdict.get(fb["by_alert"].get((a["cycle_id"], a["time"])), "pending"),
                    "subject": a["subject"]} for a in alerts]), hide_index=True, width="stretch", height=180)
                for a in [a for a in alerts if (a["cycle_id"], a["time"]) not in fb["by_alert"]][:2]:
                    b0, b1, b2 = st.columns([2, 1, 1])
                    b0.caption(f"{LEVEL_ICON[a['level']]} Cycle {a['cycle_id'] + 1}")
                    if b1.button("✅ Confirm", key=f"ok-{a['cycle_id']}-{a['time']}", width="stretch"):
                        record_feedback(a["cycle_id"], a["time"], "confirmed")
                        st.rerun()
                    if b2.button("❌ False alarm", key=f"fa-{a['cycle_id']}-{a['time']}", width="stretch"):
                        record_feedback(a["cycle_id"], a["time"], "false_alarm")
                        st.rerun()
                if fb["false_alarm_rate"] is not None:
                    st.caption(f"False-alarm rate {fb['false_alarm_rate']:.0%} "
                               f"({fb['confirmed']} confirmed, {fb['false_alarm']} false)")
            else:
                st.caption("No alerts yet.")

        st.markdown("#### Work orders (every HIGH and MEDIUM alert)")
        if orders:
            st.dataframe(pd.DataFrame(orders)[["work_order", "priority", "due", "components", "assigned_to",
                                               "planned_repair_hours", "cost_at_risk_usd", "status"]],
                         hide_index=True, width="stretch")
            with open(WORK_ORDERS_FILE, "rb") as f:
                st.download_button("Download work orders (CSV)", f.read(), "work_orders.csv", "text/csv",
                                   key="wo-download")
        else:
            st.caption("None yet.")
        st.caption(f"Costs are estimates: assumed downtime hours at an assumed ${DOWNTIME_COST_PER_HOUR:,.0f} "
                   "per hour (set DOWNTIME_COST_PER_HOUR to the plant's figure).")

    live_panel()

    with st.expander("Scheduled monitor (runs without the dashboard and sends the alerts)"):
        st.caption("scheduled_monitor.py checks the next cycle on a timer (hourly by default). "
                   "Start it in a second Terminal: python3 ../scheduled_monitor.py --every 60")
        if os.path.exists("monitor_log.csv"):
            mlog = pd.read_csv("monitor_log.csv")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cycles checked", len(mlog))
            m2.metric("FAIL", int((mlog["check"] == "FAIL").sum()))
            m3.metric("PASS", int((mlog["check"] == "PASS").sum()))
            m4.metric("Last run", str(mlog["time"].iloc[-1])[11:] if len(mlog) else "-")
            st.dataframe(mlog.iloc[::-1].head(50)[["time", "cycle", "check", "risk_level", "reasons",
                                                    "notified", "work_order"]], hide_index=True, width="stretch")
        else:
            st.info("The scheduled monitor has not run yet.")


# ===========================================================================
# CYCLE
# ===========================================================================
with tab_cycle:
    if ss.get("inspect_jump"):          # set by the button below; applied before the slider exists
        ss.inspect, ss.inspect_jump = ss.inspect_jump, None
    s1, s2, s3 = st.columns([5, 1.2, 1.2])
    shown = s1.slider("Held-out cycle to inspect", 1, len(TEST_CYCLES), key="inspect")
    s2.write("")
    if s2.button("Live cycle", width="stretch", help="Jump to the cycle the live replay is on"):
        ss.inspect_jump = ss.live_pos + 1
        st.rerun()
    s3.write("")
    if s3.button("Ask the agent", width="stretch", type="primary"):
        ask_in_chat(f"Analyze cycle {shown} and give me a maintenance recommendation.")
    cycle_id = shown - 1
    predictions = get_fault_predictions(cycle_id)
    single_risk = assess_risk(cycle_id)
    st.markdown(f"{maint_pill(single_risk)} &nbsp; <span class='subtle'>{single_risk['recommended_action']}"
                + (f" · ${single_risk['cost_estimate']['cost_at_risk_usd']:,} at risk (est.)"
                   if single_risk["cost_estimate"]["cost_at_risk_usd"] else "") + "</span>",
                unsafe_allow_html=True)

    cols = st.columns(4)
    for col, fault in zip(cols, FAULT_LABELS):
        info = predictions[fault]
        with col:
            if info["status"] == "not_available":
                st.markdown(f"**{FAULT_LABELS[fault]}**")
                st.info("No model: on unseen runs no model beat guessing. Check the pre-charge by hand.")
                continue
            sev = info["severity_score"]
            color = "#3fb950" if sev == 0 else ("#f0883e" if sev < 70 else "#f85149")
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=sev, number={"font": {"size": 34}},
                title={"text": f"<b>{FAULT_LABELS[fault]}</b><br><span style='font-size:12px'>{info['description']}</span>",
                       "font": {"size": 15}},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": 0.3},
                       "bgcolor": "rgba(0,0,0,0)",
                       "steps": [{"range": [0, 30], "color": "rgba(63,185,80,.15)"},
                                 {"range": [30, 70], "color": "rgba(240,136,62,.15)"},
                                 {"range": [70, 100], "color": "rgba(248,81,73,.15)"}]}))
            g.update_layout(height=230, margin=dict(l=24, r=24, t=70, b=8), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(g, width="stretch", config={"displayModeBar": False})
            st.caption(("⚠️ Uncertain: " if info["status"] == "uncertain" else "")
                       + f"{info['confidence']:.0%} confident · {trust_text(fault)}")

    cc1, cc2 = st.columns([1, 1])
    with cc1:
        st.plotly_chart(analytics.sensor_context_chart(shown), width="stretch")
    with cc2:
        expl = explain_cycle(cycle_id, top_n=6)["faults"]
        modelled = [f for f in FAULT_LABELS if f in expl]
        default = max(modelled, key=lambda f: (predictions[f]["severity_score"], f != "cooler_condition"))
        fault_pick = st.radio("Why this prediction", modelled, index=modelled.index(default), horizontal=True,
                              format_func=FAULT_LABELS.get)
        e = expl[fault_pick]
        drivers = ([d for d in e["drivers"] if d["effect"] > 0.001] or e["drivers"][:3])[::-1]
        why = go.Figure(go.Bar(x=[d["effect"] for d in drivers], y=[d["name"] for d in drivers], orientation="h",
                               marker=dict(color=[d["effect"] for d in drivers], colorscale=[[0, "#1f4e79"], [1, "#58a6ff"]], cmin=0),
                               text=[f"{d['effect']:.0%} · {d['value']:.4g} vs {d['healthy_value']:.4g}"
                                     for d in drivers], textposition="auto", textfont=dict(color="#e6edf3"),
                               hovertext=[f"{d['name']}<br>this cycle: {d['value']:.4g}<br>healthy: "
                                          f"{d['healthy_value']:.4g}" for d in drivers], hoverinfo="text"))
        why.update_layout(title=f"{FAULT_LABELS[fault_pick]}: '{e['predicted']}' ({e['confidence']:.0%})",
                          height=80 + 42 * len(drivers), margin=dict(l=10, r=10, t=50, b=30),
                          xaxis=dict(tickformat=".0%"))
        st.plotly_chart(why, width="stretch")
        st.caption(e["method"] + ("" if e["validated"] else " · cooler model not independently validated"))
    st.caption("Ask the agent about this cycle and the answer, with its chart, appears in the sidebar.")


# ===========================================================================
# ANALYSIS
# ===========================================================================
with tab_analysis:
    fleet = answer_charts._fleet()
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Need maintenance", f"{int((fleet['check'] == 'FAIL').sum())} / {len(fleet)}",
              f"{(fleet['check'] == 'FAIL').mean():.0%} of cycles", delta_color="off")
    a2.metric("Pump leakage model", f"{RELIABILITY['pump_leakage']['validated_accuracy']:.1%}",
              "on unseen runs", delta_color="off")
    a3.metric("Valve model", f"{RELIABILITY['valve_condition']['validated_accuracy']:.1%}",
              "on unseen runs", delta_color="off")
    a4.metric("Random split (leaky)", "≈ 99%", "why we split by run", delta_color="off")
    analytics.render_risk_row()
    analytics.render_heatmap(shown)
    analytics.render_models()

    st.markdown("#### Experiments")
    st.caption("Add a .py file to the experiments folder (see _template.py) and it shows up here and to the "
               "agent. Only files you put there on this computer are run, so add only files you trust.")
    exps = er.list_experiments()
    missing = [ex for ex in exps if ex["kind"] != "invalid" and not er.load_result(ex["name"])]
    if missing:
        with st.spinner(f"Running {len(missing)} experiment(s) for the first time…"):
            for ex in missing:
                er.run_experiment(ex["name"])
    results = {ex["name"]: er.load_result(ex["name"]) for ex in exps}
    ec1, ec2 = st.columns([1.4, 1])
    cmp_fig, ari_fig = analytics.experiment_charts(exps, results)
    if cmp_fig is not None:
        ec1.plotly_chart(cmp_fig, width="stretch")
    if ari_fig is not None:
        ec2.plotly_chart(ari_fig, width="stretch")
    for ex in exps:
        with st.expander(f"{ex['title']} · {ex['file']}"):
            st.caption(ex.get("error") or ex["description"])
            if st.button("Run again", key=f"run-{ex['name']}", disabled=ex["kind"] == "invalid"):
                with st.spinner(f"Running {ex['file']}…"):
                    er.run_experiment(ex["name"])
            res = er.load_result(ex["name"])
            if res and not res.get("error"):
                st.markdown(md_safe(res.get("summary", "")))
                if res.get("table"):
                    st.dataframe(pd.DataFrame(res["table"]), hide_index=True, width="stretch")
                if res.get("figure") and os.path.exists(res["figure"]):
                    st.image(res["figure"])
            elif res:
                st.error(f"Last run failed: {res['error']}")

    st.markdown("#### Compare two cycles")
    analytics.render_compare(shown)
    t_raw, t_exp = st.tabs(["Raw 60-second signals", "Explore sensors"])
    with t_raw:
        analytics.render_raw(shown)
    with t_exp:
        analytics.render_explore(shown)


# ===========================================================================
# DATA AND WHAT-IF
# ===========================================================================
with tab_data:
    sub_new, sub_whatif = st.tabs(["Upload or generate cycles", "What-if: enter feature values"])

    with sub_new:
        LEVELS = {"valve_condition": [100, 90, 80, 73], "pump_leakage": [0, 1, 2], "cooler_condition": [100, 20, 3]}
        n1, n2 = st.columns(2)
        with n1:
            st.markdown("##### Upload a CSV")
            st.caption("The 87 feature columns from hydraulic_aggregate.py; with the true condition columns too, "
                       "you see how often the models agree.")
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
        with n2:
            st.markdown("##### Generate synthetic cycles")
            syn_source = st.radio("Build them from", ["heldout", "train"], horizontal=True,
                                  format_func=lambda v: {"heldout": "Held-out cycles (fair test)",
                                                         "train": "Training cycles (sanity check)"}[v])
            g1, g2, g3 = st.columns(3)
            v_lvl = g1.selectbox("Valve (%)", LEVELS["valve_condition"], index=3)
            p_lvl = g2.selectbox("Pump leakage", LEVELS["pump_leakage"], index=2,
                                 format_func=lambda v: {0: "0: none", 1: "1: weak", 2: "2: severe"}[v])
            c_lvl = g3.selectbox("Cooler (%)", LEVELS["cooler_condition"], index=1)
            g4, g5 = st.columns(2)
            n_syn = g4.slider("Cycles", 5, 100, 30, step=5)
            noise_syn = g5.slider("Noise (% of std. dev.)", 0, 50, 10, step=5) / 100
            if st.button("Generate and analyze", type="primary"):
                syn = agent_tools.make_synthetic(n_syn, v_lvl, p_lvl, c_lvl, noise_syn,
                                                 seed=int(time.time()) % 10000, source=syn_source)
                if syn.empty:
                    st.error("No cycles in that set have this combination; pick another.")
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
            st.caption("Shared with the agent app: refresh it to see these rows there too.")
            m = st.columns(5)
            m[0].metric("Rows", len(scored))
            m[1].metric("Need maintenance", int(scored["risk"].isin(["HIGH", "MEDIUM"]).sum()))
            for col, f in zip(m[2:], MODELS):
                if f + "_correct" in scored:
                    col.metric(f"{FAULT_LABELS[f].split()[0]}: model agrees", f"{scored[f + '_correct'].mean():.0%}")
            st.plotly_chart(answer_charts.new_rows_chart(), width="stretch", key="newrows-chart")
            show = scored.rename(columns={**FAULT_LABELS, "cost_at_risk_usd": "cost at risk ($)"})
            st.dataframe(show[[c for c in show.columns if not c.endswith("_correct")]], hide_index=True,
                         width="stretch", height=240)
            r1, r2, r3 = st.columns([1, 1.4, 1.4])
            pick = int(r1.number_input("New row", 1, len(scored), 1))
            r2.write("")
            if r2.button(f"Ask the agent about new row {pick}", type="primary", width="stretch"):
                ask_in_chat(f"Analyze new row {pick} and give me a maintenance recommendation.")
            r3.write("")
            if r3.button("Which new rows first?", width="stretch"):
                ask_in_chat("Which of the new rows should we fix first?")

    with sub_whatif:
        ranges = agent_tools.feature_ranges()
        KEY_FEATS = agent_tools.key_features()
        wb1, wb2, wb3 = st.columns([2, 1, 1])
        base_choice = wb1.radio("Start from", ["healthy", "cycle"], horizontal=True,
                                format_func=lambda v: {"healthy": "A typical healthy cycle",
                                                       "cycle": "A held-out cycle"}[v])
        base_cycle = int(wb2.number_input("Cycle", 1, len(TEST_CYCLES), 6, disabled=base_choice == "healthy"))
        base_key = "healthy" if base_choice == "healthy" else f"cycle-{base_cycle}"
        base_vals = (agent_tools.typical_healthy_cycle() if base_choice == "healthy"
                     else TEST_CYCLES.iloc[base_cycle - 1][FEATURE_COLS].to_dict())
        if wb3.button("Reset values", width="stretch") or ss.get("wi_base") != base_key:
            for f in KEY_FEATS:
                ss[f"wi_{f}"] = float(base_vals[f])
            ss.wi_base = base_key
            ss.wi_table_ver = ss.get("wi_table_ver", 0) + 1
        vals = dict(base_vals)
        st.markdown("**The features the models rely on most**")
        in_cols = st.columns(4)
        for i, f in enumerate(KEY_FEATS):
            lo, hi = float(ranges.at[f, "min"]), float(ranges.at[f, "max"])
            pad = (hi - lo) * 0.5 or abs(lo) * 0.1 or 1.0
            vals[f] = in_cols[i % 4].number_input(
                agent_tools.nice_name(f), min_value=lo - pad, max_value=hi + pad, step=(hi - lo) / 50 or 0.001,
                format="%.5g", key=f"wi_{f}", help=f"{f}: seen from {lo:.5g} to {hi:.5g} in the data")
        with st.expander("All 87 features (edit any value in the table)"):
            other = [f for f in FEATURE_COLS if f not in KEY_FEATS]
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
        st.markdown(f"{maint_pill(wi_risk)} &nbsp; <span class='subtle'>{len(changed)} feature(s) changed"
                    + (f" · ${wi_risk['cost_estimate']['cost_at_risk_usd']:,} at risk (est.)"
                       if wi_risk["cost_estimate"]["cost_at_risk_usd"] else "") + "</span>",
                    unsafe_allow_html=True)
        res_cols = st.columns(4)
        for col, f in zip(res_cols, FAULT_LABELS):
            p = wi_preds[f]
            with col:
                if p["status"] == "not_available":
                    st.metric(FAULT_LABELS[f], "No model", "check by hand", delta_color="off")
                    continue
                moved = p["predicted_value"] != base_preds[f]["predicted_value"]
                st.metric(FAULT_LABELS[f], p["description"].split(" (")[0],
                          f"was {base_preds[f]['description'].split(' (')[0]}" if moved else None,
                          delta_color="inverse")
                st.caption(f"{p['confidence']:.0%} confident" + (" · uncertain" if p["status"] == "uncertain" else ""))
        wi_c1, wi_c2 = st.columns([1, 1.2])
        wi_c1.plotly_chart(analytics.whatif_feature_chart(base_vals, vals, KEY_FEATS, changed), width="stretch")
        wi_c2.plotly_chart(analytics.whatif_probability_chart(base_vals, vals), width="stretch")
        if outside:
            st.warning("Outside the range seen in the data, so these predictions are extrapolations: "
                       + ", ".join(agent_tools.nice_name(f) for f in outside))
        if st.button("Ask the agent about this cycle", key="wi-ask", type="primary"):
            agent_tools.load_new_rows(pd.DataFrame([vals]), "what-if cycle (typed-in feature values)")
            note = ("I built this cycle by starting from "
                    + ("a typical healthy cycle" if base_choice == "healthy" else f"cycle {base_cycle}")
                    + (" and changing: " + "; ".join(f"{agent_tools.nice_name(f)} from {base_vals[f]:.5g} to "
                                                     f"{vals[f]:.5g}" for f in changed[:10]) if changed
                       else " without changes") + ".")
            ask_in_chat(f"Analyze new row 1 and give me a maintenance recommendation. {note}",
                        label=f"Analyze my what-if cycle. {note}")
