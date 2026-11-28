"""
Hydraulic Systems Machine Health Monitor — Streamlit dashboard.

Run from the folder that contains hydraulic_models.joblib:
    streamlit run ../dashboard.py

Needs GEMINI_API_KEY set in your environment (same as agent.py) for the live
maintenance recommendation. The gauges and fleet summary work without it.

All cycles shown here are held-out cycles: neither they nor their runs were
used to train the valve or pump models.
"""
import os
import re
import time
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.graph_objects as go

from agent_tools import (get_fault_predictions, TEST_CYCLES, MODELS, SEVERITY_SCORE,
                         FEATURE_COLS, RELIABILITY, assess_risk, send_notification,
                         read_notifications, NOTIFICATIONS_FILE, WORK_ORDERS_FILE,
                         FEEDBACK_FILE, read_work_orders, record_feedback, read_feedback,
                         DOWNTIME_COST_PER_HOUR, explain_cycle)
import agent_tools
import analytics

st.set_page_config(page_title="Hydraulic Systems Health Monitor", layout="wide")
st.title("🔧 Hydraulic Systems Health Monitor")
st.caption("ASDS 5302 Final Project — Condition Monitoring of Hydraulic Systems (UCI ID 447)")

fault_labels = {
    "cooler_condition": "Cooler Condition",
    "valve_condition": "Valve Condition",
    "pump_leakage": "Pump Leakage",
    "accumulator_pressure": "Accumulator Pressure",
}


def trust_text(fault):
    r = RELIABILITY[fault]
    if r["validated_accuracy"] is not None:
        return f"{r['trust_level'].capitalize()} trust: {r['validated_accuracy']*100:.0f}% on unseen runs"
    return {"unvalidated": "Not independently validated", "none": "No reliable model"}[r["trust_level"]]


@st.cache_data(show_spinner=False)
def recommendation_for(cycle):
    """Agent recommendation for one held-out cycle (cached, so each cycle costs one run)."""
    from agent import run_agent
    return run_agent(f"Analyze cycle_id {cycle} (dashboard cycle {cycle + 1}) and give me a "
                     "maintenance recommendation.")


# The agent can run if there is a Gemini key, or if the local Ollama backend is allowed
def md_safe(text):
    """Streamlit reads $...$ as maths; escape dollar signs so costs show as written."""
    return str(text).replace("\\$", "$").replace("$", "\\$")


HAS_KEY = bool(os.environ.get("GEMINI_API_KEY")) or os.environ.get("AGENT_BACKEND", "auto").lower() != "gemini"


# ---------------------------------------------------------------------------
# FLEET SUMMARY: severity across every held-out cycle. Model inference only,
# no agent/API calls, so it loads instantly.
# ---------------------------------------------------------------------------
st.subheader(f"📊 Fleet Health Summary: all {len(TEST_CYCLES)} held-out cycles")

X_all = TEST_CYCLES[FEATURE_COLS]
band_counts = {}
combined_severity = pd.Series(0.0, index=TEST_CYCLES.index)
for fault, model in MODELS.items():
    severities = pd.Series(model.predict(X_all), index=TEST_CYCLES.index).map(SEVERITY_SCORE[fault]).fillna(0)
    combined_severity += severities
    bands = pd.cut(severities, bins=[-1, 29, 69, 100], labels=["Healthy", "Watch", "Urgent"])
    band_counts[fault] = bands.value_counts().reindex(["Healthy", "Watch", "Urgent"]).fillna(0).astype(int)

summary_cols = st.columns(4)
for col, fault in zip(summary_cols, fault_labels):
    with col:
        if fault in MODELS:
            counts = band_counts[fault]
            st.metric(fault_labels[fault], f"{counts['Urgent'] / counts.sum() * 100:.1f}% urgent",
                      f"{counts['Urgent']} of {counts.sum()} cycles", delta_color="inverse")
        else:
            st.metric(fault_labels[fault], "Not modelled")
        st.caption(trust_text(fault))

bar_fig = go.Figure()
for band, color in {"Healthy": "#2ca02c", "Watch": "#ff7f0e", "Urgent": "#d62728"}.items():
    bar_fig.add_trace(go.Bar(name=band, x=[fault_labels[f] for f in MODELS],
                             y=[band_counts[f][band] for f in MODELS], marker_color=color))
bar_fig.update_layout(barmode="stack", height=320, margin=dict(l=20, r=20, t=30, b=20),
                      yaxis_title="Number of held-out cycles")
st.plotly_chart(bar_fig, width="stretch")

worst = combined_severity.sort_values(ascending=False).head(5)
with st.expander("⚠️ Top 5 highest-severity cycles (pick one on the slider below to inspect it)"):
    st.dataframe(pd.DataFrame({"cycle": worst.index + 1, "combined_severity": worst.values}),
                 hide_index=True)

st.divider()

# ---------------------------------------------------------------------------
# LIVE MONITORING (REPLAY): feeds held-out cycles in time order, as if each one
# had just come off the rig. A real cycle lasts 60 seconds.
# ---------------------------------------------------------------------------
st.subheader("📡 Live Monitoring (replay of held-out cycles)")
st.caption("Simulation: the held-out cycles are played back in the order they were recorded. "
           "On the real rig a new cycle finishes every 60 seconds. When the rig enters a new risk "
           "level, the agent writes a recommendation and notifies the right people "
           "(the same alert is not repeated within 15 cycles).")

SPEEDS = {"Real time (60 s per cycle)": 60, "Demo (10 s per cycle)": 10, "Fast demo (3 s per cycle)": 3}
WINDOW = 60  # cycles shown on the charts (one hour of rig time)
COOLDOWN = 15  # cycles: no repeat alert at the same or lower level within 15 minutes of rig time
RANK = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
LEVEL_ICON = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟡", "NONE": "🟢"}


def maint_text(risk):
    """Pass/fail answer to 'is maintenance required?' (FAIL = HIGH or MEDIUM risk)."""
    return ("❌ **FAIL: maintenance required**" if risk["check"] == "FAIL"
            else "✅ **PASS: no maintenance required**")
SENSORS = {"PS1_mean": "Pressure PS1 (bar)", "PS2_mean": "Pressure PS2 (bar)",
           "EPS1_mean": "Motor power EPS1 (W)", "FS1_mean": "Flow FS1 (l/min)",
           "TS1_mean": "Temperature TS1 (°C)", "VS1_mean": "Vibration VS1 (mm/s)",
           "CE_mean": "Cooling efficiency CE (%)", "SE_mean": "Efficiency SE (%)"}


@st.cache_data(show_spinner=False)
def severity_history():
    """Severity of each modelled fault for every held-out cycle (computed once)."""
    out = pd.DataFrame(index=TEST_CYCLES.index)
    for fault, model in MODELS.items():
        out[fault] = pd.Series(model.predict(TEST_CYCLES[FEATURE_COLS]), index=TEST_CYCLES.index) \
            .map(SEVERITY_SCORE[fault]).fillna(0)
    return out.reset_index(drop=True)


SEV = severity_history()

ss = st.session_state
START_POS = 59   # the replay opens one hour into the rig's run, so the charts already show history
for key, default in {"live": False, "live_pos": START_POS, "live_last": 0.0, "live_sig": None,
                     "live_reco": None, "live_reco_cycle": None, "live_log": [],
                     "live_risk_sig": None, "live_seen_alerts": 0, "alert_hist": {},
                     "live_trace": [], "live_model": None, "live_guards": []}.items():
    ss.setdefault(key, default)

c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
speed_label = c1.selectbox("Playback speed", list(SPEEDS), index=1)
sensor = c2.selectbox("Sensor for the live feed", list(SENSORS), format_func=SENSORS.get,
                      index=list(SENSORS).index("TS1_mean"))
if c3.button("⏸ Pause" if ss.live else "▶ Start", width="stretch"):
    ss.live = not ss.live
    ss.live_last = time.time()
    st.rerun()
if c4.button("↺ Reset", width="stretch"):
    ss.update(live=False, live_pos=START_POS, live_last=0.0, live_sig=None, live_reco=None,
              live_reco_cycle=None, live_log=[], live_risk_sig=None, live_seen_alerts=0,
              alert_hist={})
    for f in (NOTIFICATIONS_FILE, WORK_ORDERS_FILE, FEEDBACK_FILE):
        open(f, "w").close()                 # start fresh logs
    st.rerun()

interval = SPEEDS[speed_label]


def history_chart(pos):
    lo = max(0, pos - WINDOW + 1)
    x = list(range(lo + 1, pos + 2))           # cycle numbers (1-based)
    fig = go.Figure()
    for y0, y1, color in [(0, 30, "rgba(44,160,44,0.10)"), (30, 70, "rgba(255,165,0,0.12)"),
                          (70, 105, "rgba(214,39,40,0.10)")]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0, layer="below")
    colors = {"cooler_condition": "#1f77b4", "valve_condition": "#ff7f0e", "pump_leakage": "#2ca02c"}
    for fault in MODELS:
        fig.add_trace(go.Scatter(x=x, y=SEV[fault].iloc[lo:pos + 1], mode="lines",
                                 line_shape="hv", name=fault_labels[fault],
                                 line=dict(color=colors.get(fault), width=2.5)))
    fig.update_layout(title="Fault severity over time (green = healthy, orange = watch, red = urgent)",
                      height=300, margin=dict(l=20, r=20, t=40, b=20), yaxis=dict(range=[-5, 105]),
                      xaxis_title="Cycle", yaxis_title="Severity", legend=dict(orientation="h", y=-0.3))
    return fig


def fallback_notification(cycle, risk):
    """Used when there is no API key: a template message instead of an agent-written one."""
    parts = [r for lv in ["HIGH", "MEDIUM", "LOW"] for r in risk["reasons"][lv]]
    send_notification(cycle, f"{risk['risk_level'].title()} risk on hydraulic rig, cycle {cycle + 1}",
                      "; ".join(parts) + ". " + risk["recommended_action"])


TOOL_SHORT = {"get_fault_predictions": "predictions", "get_model_reliability": "reliability",
              "get_feature_importance": "importance", "get_risk_assessment": "risk",
              "send_notification": "notify", "explain_cycle": "explain", "get_fleet_overview": "fleet"}


def control_room(cycle, preds, risk):
    """Builds the animated control room for one cycle (0-based index in, dashboard number shown)."""
    level, check = risk["risk_level"], risk["check"]
    lc = {"HIGH": "#f85149", "MEDIUM": "#f0883e", "LOW": "#d29922", "NONE": "#3fb950"}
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
        events.append((f"agent · cycle {ss.live_reco_cycle + 1}",
                       "called " + " → ".join(ss.live_trace), "#d2a8ff"))
        for g in ss.live_guards:
            events.append(("guardrail", g.replace("_", " "), "#d29922"))
    for a in alerts:
        events.append((f"{a['time'][11:19]} · cycle {a['cycle_id'] + 1}",
                       f"{a['level']} alert → {', '.join(a['recipients'])}: {a['subject']}", lc.get(a["level"], "#c9d1d9")))
    return analytics.control_room_html(cycle + 1, interval, ss.live, stages, events)


@st.fragment(run_every=interval if ss.live else None)
def live_panel():
    # Advance one cycle per interval while playing (ignores reruns caused by other widgets)
    if ss.live and time.time() - ss.live_last >= interval - 0.5:
        if ss.live_pos < len(TEST_CYCLES) - 1:
            ss.live_pos += 1
        else:
            ss.live = False
        ss.live_last = time.time()

    cycle = ss.live_pos
    preds = get_fault_predictions(cycle)
    risk = assess_risk(cycle)
    st.markdown(f"**Cycle {cycle + 1} of {len(TEST_CYCLES)}** · rig time "
                f"{cycle // 60:02d}h {cycle % 60:02d}m · "
                + ("🟢 monitoring" if ss.live else "⏸ paused")
                + f" · {maint_text(risk)}"
                + f" · Risk: {LEVEL_ICON[risk['risk_level']]} **{risk['risk_level']}**"
                + (f" · Downtime cost at risk: **${risk['cost_estimate']['cost_at_risk_usd']:,}**"
                   if risk["cost_estimate"]["cost_at_risk_usd"] else ""))

    room = st.container()      # control room: filled in after the alert logic below

    # Live data feed: sensor ticker, one candle per cycle, and the model's response
    with st.container(key="livefeed"):
        st.markdown(analytics.feed_header(cycle + 1, ss.live), unsafe_allow_html=True)
        fc1, fc2 = st.columns([1.75, 1])
        candles, foot = analytics.candle_chart(sensor.split("_")[0], SENSORS[sensor], cycle + 1)
        fc1.plotly_chart(candles, width="stretch", theme=None)
        fc1.markdown(foot, unsafe_allow_html=True)
        payload = {
            "cycle": cycle + 1,
            "maintenance_required": risk["maintenance_required"],
            "risk_level": risk["risk_level"],
            "predictions": {f.split("_")[0]: {"value": int(preds[f]["predicted_value"]),
                                              "confidence": round(float(preds[f]["confidence"]), 3),
                                              **({"uncertain": True} if preds[f]["status"] == "uncertain" else {})}
                            for f in MODELS},
            "accumulator": "not modelled",
            "cost_at_risk_usd": int(risk["cost_estimate"]["cost_at_risk_usd"]),
            "action": risk["recommended_action"],
        }
        fc2.plotly_chart(analytics.confidence_chart(preds, risk), width="stretch", theme=None)
        with fc2.expander("View raw model payload"):
            st.markdown(analytics.json_panel(payload, ok=risk["check"] == "PASS"), unsafe_allow_html=True)

    st.plotly_chart(history_chart(cycle), width="stretch")

    # Change log: every change in a predicted level or status
    sig = tuple((f, preds[f]["predicted_value"], preds[f]["status"]) for f in MODELS)
    if sig != ss.live_sig:
        if ss.live_sig is not None:
            old = {f: (v, s_) for f, v, s_ in ss.live_sig}
            changes = [f"{fault_labels[f]}: {preds[f]['description']}"
                       + (" (uncertain)" if preds[f]["status"] == "uncertain" else "")
                       for f in MODELS if old[f] != (preds[f]["predicted_value"], preds[f]["status"])]
            ss.live_log.insert(0, {"cycle": cycle + 1, "change": "; ".join(changes)})
        ss.live_sig = sig

    # Notification: when the rig enters a risk level that has not been alerted at the same
    # or a higher level in the last COOLDOWN cycles (stops the same alert repeating).
    level = risk["risk_level"]
    recent = any(RANK[lv] >= RANK[level] and cycle - c < COOLDOWN for lv, c in ss.alert_hist.items())
    # Alerts fire only while the replay is playing (not when the page first loads)
    if ss.live and level != "NONE" and not recent and ss.live_risk_sig != (cycle, level):
        ss.live_risk_sig = (cycle, level)
        ss.alert_hist[level] = cycle
        if HAS_KEY:
            with st.spinner(f"{level} risk detected. Agent is analyzing cycle {cycle + 1} and notifying..."):
                try:
                    from agent import run_agent
                    import agent as _agent
                    ss.live_reco = run_agent(
                        f"Analyze cycle_id {cycle} (dashboard cycle {cycle + 1}) and give me a "
                        "maintenance recommendation. "
                        "Then send the notification its risk level requires.", notify=True)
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
        html_doc = control_room(cycle, preds, risk)
        if hasattr(st, "iframe"):          # newer Streamlit
            st.iframe(html_doc, height=790)
        else:
            components.html(html_doc, height=790)

    alerts = read_notifications(20)
    total = len(read_notifications(100000))
    if total > ss.live_seen_alerts and alerts:
        a = alerts[0]
        st.toast(f"{LEVEL_ICON[a['level']]} {a['level']}: {a['subject']} → {', '.join(a['recipients'])}")
        ss.live_seen_alerts = total

    left, right = st.columns([3, 2])
    with left:
        if ss.live_reco:
            with st.expander(f"🤖 Latest agent recommendation (cycle {ss.live_reco_cycle + 1})", expanded=True):
                st.markdown(md_safe(ss.live_reco))
        elif not HAS_KEY:
            st.info("No GEMINI_API_KEY set: notifications use a fixed template instead of the agent.")
        if ss.live_log:
            with st.expander("Change log", expanded=False):
                st.dataframe(pd.DataFrame(ss.live_log[:30]), hide_index=True, width="stretch")
    with right:
        st.markdown("**🔔 Notifications sent**")
        if alerts:
            fb = read_feedback()
            verdict_icon = {"confirmed": "✅ confirmed", "false_alarm": "❌ false alarm"}
            st.dataframe(pd.DataFrame([{
                "level": f"{LEVEL_ICON[a['level']]} {a['level']}",
                "cycle": a["cycle_id"] + 1,
                "to": ", ".join(a["recipients"]),
                "cost at risk": f"${a.get('cost_at_risk_usd', 0):,}",
                "subject": a["subject"],
                "technician": verdict_icon.get(fb["by_alert"].get((a["cycle_id"], a["time"])), "pending"),
            } for a in alerts]), hide_index=True, width="stretch")
            with st.expander("Latest message"):
                st.markdown(md_safe(alerts[0]["message"]))
        else:
            st.caption("None yet.")

    # Technician feedback and work orders
    fb_col, wo_col = st.columns([2, 3])
    with fb_col:
        st.markdown("**🧑‍🔧 Technician feedback**")
        fb = read_feedback()
        pending = [a for a in alerts if (a["cycle_id"], a["time"]) not in fb["by_alert"]][:3]
        if not alerts:
            st.caption("Alerts will appear here for the technician to confirm or reject.")
        for a in pending:
            st.caption(f"{LEVEL_ICON[a['level']]} Cycle {a['cycle_id'] + 1}: {a['subject']}")
            b1, b2 = st.columns(2)
            if b1.button("✅ Confirmed", key=f"ok-{a['cycle_id']}-{a['time']}", width="stretch"):
                record_feedback(a["cycle_id"], a["time"], "confirmed")
                st.rerun()
            if b2.button("❌ False alarm", key=f"fa-{a['cycle_id']}-{a['time']}", width="stretch"):
                record_feedback(a["cycle_id"], a["time"], "false_alarm")
                st.rerun()
        if fb["false_alarm_rate"] is not None:
            st.metric("False-alarm rate", f"{fb['false_alarm_rate']:.0%}",
                      f"{fb['confirmed']} confirmed, {fb['false_alarm']} false", delta_color="off")
    with wo_col:
        st.markdown("**🧾 Work orders** (created for every HIGH and MEDIUM alert)")
        orders = read_work_orders()
        if orders:
            st.dataframe(pd.DataFrame(orders)[["work_order", "priority", "due", "components",
                                               "assigned_to", "planned_repair_hours", "cost_at_risk_usd"]],
                         hide_index=True, width="stretch")
            with open(WORK_ORDERS_FILE, "rb") as f:
                st.download_button("Download work orders (CSV)", f.read(), "work_orders.csv",
                                   "text/csv", key="wo-download")
        else:
            st.caption("None yet.")
    st.caption(f"Costs are estimates from assumed downtime hours and an assumed "
               f"${DOWNTIME_COST_PER_HOUR:,.0f} per hour of unplanned downtime "
               "(set DOWNTIME_COST_PER_HOUR to the plant's figure).")


live_panel()

st.divider()

# ---------------------------------------------------------------------------
# ASK THE AGENT: a chat box; the agent answers with its tools
# ---------------------------------------------------------------------------
st.subheader("💬 Ask the Maintenance Agent")
st.caption("Ask in plain words, for example why a cycle was flagged or what to fix first. "
           "Cycle numbers are the ones shown on this dashboard.")
ss.setdefault("chat", [])


def to_tool_ids(text):
    """'cycle 57' -> 'cycle_id 56 (dashboard cycle 57)'; 'new row 3' -> its cycle_id, for the tools."""
    text = re.sub(r"\bnew row\s+(\d+)",
                  lambda m: f"cycle_id {len(TEST_CYCLES) + int(m.group(1)) - 1} (new row {m.group(1)})",
                  text, flags=re.IGNORECASE)
    return re.sub(r"(?<!_)\bcycle\s+(\d+)",
                  lambda m: f"cycle_id {int(m.group(1)) - 1} (dashboard cycle {m.group(1)})",
                  text, flags=re.IGNORECASE)


SUGGESTED = ["What should we fix first?", "Why was the latest alert raised?",
             "Which experiments are there, and do any beat our models?"]
picked = None
sug_cols = st.columns(len(SUGGESTED) + 1)
for c, q in zip(sug_cols, SUGGESTED):
    if c.button(q, width="stretch"):
        picked = q
if sug_cols[-1].button("Clear chat", width="stretch"):
    ss.chat = []
    st.rerun()

chat_box = st.container(border=True)          # the conversation, with the input right under it
with chat_box:
    if not ss.chat:
        st.caption("No questions yet.")
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(md_safe(m["content"]))
    typed = st.chat_input("Ask the maintenance agent...")   # inside a container = stays here, not pinned
question = typed or picked
if question:
    chat_box.chat_message("user").markdown(md_safe(question))
    if not HAS_KEY:
        answer = "No agent backend is available. Set GEMINI_API_KEY, or allow the local Ollama model."
    else:
        context = ""
        if ss.live_pos > 0 or ss.live:
            context = (f" (Context: the live replay is at cycle_id {ss.live_pos} "
                       f"(dashboard cycle {ss.live_pos + 1}).)")
        alerts_now = read_notifications(1)
        if "latest alert" in question.lower() and alerts_now:
            context += (f" (The latest alert was for cycle_id {alerts_now[0]['cycle_id']} "
                        f"(dashboard cycle {alerts_now[0]['cycle_id'] + 1}), level {alerts_now[0]['level']}.)")
        with chat_box.chat_message("assistant"):
            with st.spinner("Agent is checking its tools..."):
                try:
                    from agent import run_agent
                    answer = run_agent(to_tool_ids(question) + context, notify=False, history=ss.chat)
                except Exception as err:
                    answer = f"Agent unavailable: {err}"
            st.markdown(md_safe(answer))
    ss.chat += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

st.divider()

# ---------------------------------------------------------------------------
# ANALYZE NEW DATA: upload a CSV of cycles, or generate synthetic cycles
# ---------------------------------------------------------------------------
st.subheader("📤 Analyze New Data")
st.caption("Run the models and the agent on data that is not in the dashboard: your own cycles "
           "as a CSV, or synthetic cycles with conditions you choose.")
LEVELS = {"valve_condition": [100, 90, 80, 73], "pump_leakage": [0, 1, 2], "cooler_condition": [100, 20, 3]}
up_tab, syn_tab = st.tabs(["Upload a CSV", "Generate synthetic cycles"])
with up_tab:
    st.write("The CSV needs the 87 feature columns produced by `hydraulic_aggregate.py`. "
             "If it also has the true condition columns, the dashboard shows how often the models agree.")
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
with syn_tab:
    st.write("Builds new cycles from real cycles that had the conditions you pick, then adds random "
             "noise, and checks whether the models recover the conditions you set.")
    syn_source = st.radio("Build them from", ["heldout", "train"], horizontal=True,
                          format_func=lambda v: {"heldout": "Held-out cycles (fair test: runs the models never saw)",
                                                 "train": "Training cycles (sanity check: the models have seen these)"}[v])
    c1, c2, c3 = st.columns(3)
    v_lvl = c1.selectbox("Valve condition (%)", LEVELS["valve_condition"], index=3)
    p_lvl = c2.selectbox("Pump leakage", LEVELS["pump_leakage"], index=2,
                         format_func=lambda v: {0: "0: none", 1: "1: weak", 2: "2: severe"}[v])
    c_lvl = c3.selectbox("Cooler condition (%)", LEVELS["cooler_condition"], index=1)
    c4, c5 = st.columns(2)
    n_syn = c4.slider("Number of cycles", 5, 100, 30, step=5)
    noise_syn = c5.slider("Noise (% of each feature's std. dev.)", 0, 50, 10, step=5) / 100
    if st.button("Generate and analyze", type="primary"):
        syn = agent_tools.make_synthetic(n_syn, v_lvl, p_lvl, c_lvl, noise_syn,
                                         seed=int(time.time()) % 10000, source=syn_source)
        if syn.empty:
            st.error("No cycles in that set have this combination of conditions; pick another.")
        else:
            where = "held-out" if syn_source == "heldout" else "training"
            res = agent_tools.load_new_rows(syn, f"{n_syn} synthetic cycles from {where} cycles: valve "
                                                 f"{v_lvl}%, pump {p_lvl}, cooler {c_lvl}%, {noise_syn:.0%} noise")
            st.success(f"Generated {res['rows']} synthetic cycles.")

if not agent_tools.NEW_ROWS.empty:
    scored = agent_tools.score_new_rows()
    st.markdown(f"**Results: {agent_tools.NEW_SOURCE}**")
    m = st.columns(5)
    m[0].metric("Rows", len(scored))
    m[1].metric("HIGH risk", int((scored["risk"] == "HIGH").sum()))
    for col, f in zip(m[2:], MODELS):
        if f + "_correct" in scored:
            col.metric(f"{fault_labels[f]}: model agrees", f"{scored[f + '_correct'].mean():.0%}")
    show = scored.rename(columns={**fault_labels, "cost_at_risk_usd": "cost at risk ($)"})
    show = show[[c for c in show.columns if not c.endswith("_correct")]]
    st.dataframe(show, hide_index=True, width="stretch", height=260)
    pick = st.number_input("Row to look at", 1, len(scored), 1)
    cid = len(TEST_CYCLES) + int(pick) - 1
    b1, b2 = st.columns(2)
    if b1.button("Why this prediction?", width="stretch"):
        e = explain_cycle(cid, top_n=3)["faults"]
        st.dataframe(pd.DataFrame([{
            "fault": fault_labels[f], "prediction": v["predicted"], "confidence": f"{v['confidence']:.0%}",
            "main drivers": "; ".join(f"{d['name']} ({d['value']:.4g} vs {d['healthy_value']:.4g} healthy)"
                                      for d in v["drivers"] if d["effect"] > 0.001) or "none stand out",
        } for f, v in e.items()]), hide_index=True, width="stretch")
    if b2.button("Ask the agent about this row", type="primary", width="stretch"):
        if not HAS_KEY:
            st.error("No agent backend is available.")
        else:
            with st.spinner(f"Agent is analyzing new row {pick}..."):
                try:
                    from agent import run_agent
                    ans = run_agent(f"Analyze cycle_id {cid} (new row {pick}) and give me a "
                                    "maintenance recommendation.")
                except Exception as err:
                    ans = f"Agent unavailable: {err}"
            st.markdown(md_safe(ans))
    st.caption("New rows can also be asked about in the chat above, for example \"Why is new row 3 high risk?\"")

st.divider()

# ---------------------------------------------------------------------------
# WHAT-IF: enter feature values one by one and see the prediction change
# ---------------------------------------------------------------------------
st.subheader("🎛️ What-if: Enter Feature Values")
st.caption("Start from a cycle, change any feature values, and the models predict again instantly. "
           "The first inputs are the features the models rely on most; all 87 are in the table below.")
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
st.markdown("**Most important features**")
in_cols = st.columns(4)
for i, f in enumerate(KEY_FEATS):
    lo, hi = float(ranges.at[f, "min"]), float(ranges.at[f, "max"])
    pad = (hi - lo) * 0.5 or abs(lo) * 0.1 or 1.0
    vals[f] = in_cols[i % 4].number_input(
        agent_tools.nice_name(f), min_value=lo - pad, max_value=hi + pad, step=(hi - lo) / 50 or 0.001,
        format="%.5g", key=f"wi_{f}", help=f"{f}: seen from {lo:.5g} to {hi:.5g} in the data")
with st.expander("All other features (edit any value in the table)"):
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

st.markdown(f"**Prediction** · {maint_text(wi_risk)} · Risk: {LEVEL_ICON[wi_risk['risk_level']]} **{wi_risk['risk_level']}**"
            + (f" · Downtime cost at risk: **\\${wi_risk['cost_estimate']['cost_at_risk_usd']:,}**"
               if wi_risk["cost_estimate"]["cost_at_risk_usd"] else "")
            + f" · {len(changed)} feature(s) changed")
res_cols = st.columns(4)
for col, f in zip(res_cols, fault_labels):
    p = wi_preds[f]
    with col:
        if p["status"] == "not_available":
            st.metric(fault_labels[f], "No model")
            continue
        moved = p["predicted_value"] != base_preds[f]["predicted_value"]
        st.metric(fault_labels[f], p["description"].split(" (")[0],
                  f"changed from {base_preds[f]['description'].split(' (')[0]}" if moved else None,
                  delta_color="inverse")
        st.caption(f"{p['confidence']:.0%} confident" + (" · uncertain" if p["status"] == "uncertain" else "")
                   + f" · {trust_text(f)}")
wi_c1, wi_c2 = st.columns([1, 1.2])
wi_c1.plotly_chart(analytics.whatif_feature_chart(base_vals, vals, KEY_FEATS, changed), width="stretch")
wi_c2.plotly_chart(analytics.whatif_probability_chart(base_vals, vals), width="stretch")
if outside:
    st.warning("Outside the range seen in the data, so these predictions are extrapolations: "
               + ", ".join(agent_tools.nice_name(f) for f in outside))
if changed:
    st.caption("Changed: " + "; ".join(f"{agent_tools.nice_name(f)} {base_vals[f]:.5g} → {vals[f]:.5g}"
                                        for f in changed[:8]) + (" ..." if len(changed) > 8 else ""))
if st.button("Ask the agent about this cycle", key="wi-ask", type="primary"):
    if not HAS_KEY:
        st.error("No agent backend is available.")
    else:
        agent_tools.load_new_rows(pd.DataFrame([vals]), "what-if cycle (typed-in feature values)")
        wid = len(TEST_CYCLES)
        note = ("The user built this cycle by starting from "
                + ("a typical healthy cycle" if base_choice == "healthy" else f"cycle {base_cycle}")
                + (" and changing: " + "; ".join(f"{f} from {base_vals[f]:.5g} to {vals[f]:.5g}" for f in changed[:10])
                   if changed else " without changes") + ".")
        with st.spinner("Agent is analyzing the what-if cycle..."):
            try:
                from agent import run_agent
                ans = run_agent(f"Analyze cycle_id {wid} (new row 1) and give me a maintenance recommendation. {note}")
            except Exception as err:
                ans = f"Agent unavailable: {err}"
        st.markdown(md_safe(ans))
        st.caption("The what-if cycle replaced any uploaded or synthetic rows in 'Analyze New Data'.")

st.divider()

# ---------------------------------------------------------------------------
# EXPERIMENTS: .py files dropped into the experiments/ folder
# ---------------------------------------------------------------------------
import experiments_runner as er

st.subheader("🧪 Experiments")
st.caption("Extra models or analyses: add a .py file to the `experiments` folder (see `_template.py`) "
           "and it appears here and to the agent. Only files you put in that folder on this computer "
           "are run, as normal Python, so add only files you trust.")
base = pd.DataFrame([{"fault": er.TARGET_NAMES[t], "our best model": v["best_model"],
                      "accuracy on unseen runs": f"{v['accuracy']:.1%}"} for t, v in er.BASELINE.items()])
with st.expander("Our models (for comparison)"):
    st.dataframe(base, hide_index=True, width="stretch")
exps = er.list_experiments()
missing = [ex for ex in exps if ex["kind"] != "invalid" and not er.load_result(ex["name"])]
if missing:          # experiments run in seconds, so results are filled in on first load
    with st.spinner(f"Running {len(missing)} experiment(s) for the first time..."):
        for ex in missing:
            er.run_experiment(ex["name"])
results = {ex["name"]: er.load_result(ex["name"]) for ex in exps}
ec1, ec2 = st.columns([1.4, 1])
cmp_fig, ari_fig = analytics.experiment_charts(exps, results)
if cmp_fig is not None:
    ec1.plotly_chart(cmp_fig, width="stretch")
if ari_fig is not None:
    ec2.plotly_chart(ari_fig, width="stretch")
if not exps:
    st.info("No experiment files yet.")
for ex in exps:
    with st.container(border=True):
        top_l, top_r = st.columns([4, 1])
        top_l.markdown(f"**{ex['title']}** · `{ex['file']}` · {ex['kind']}")
        top_l.caption(ex.get("error") or ex["description"])
        if top_r.button("Run", key=f"run-{ex['name']}", width="stretch", disabled=ex["kind"] == "invalid"):
            with st.spinner(f"Running {ex['file']}..."):
                er.run_experiment(ex["name"])
        res = er.load_result(ex["name"])
        if res:
            if res.get("error"):
                st.error(f"Last run failed: {res['error']}")
            else:
                st.markdown(md_safe(res.get("summary", "")))
                if res.get("table"):
                    st.dataframe(pd.DataFrame(res["table"]), hide_index=True, width="stretch")
                if res.get("figure") and os.path.exists(res["figure"]):
                    st.image(res["figure"])
            st.caption(f"Last run {res.get('ran_at')} ({res.get('seconds')} s)"
                       + (" · the file has changed since; run it again" if ex.get("outdated") else ""))
        else:
            st.caption("Not run yet. Press Run, or ask the agent to run it.")

st.divider()

# ---------------------------------------------------------------------------
# PER-CYCLE DRILL-DOWN: gauges + live agent recommendation
# ---------------------------------------------------------------------------
st.subheader("⏱️ Scheduled Monitor")
st.caption("Results from scheduled_monitor.py, which runs the models on a timer (hourly by default) "
           "without the dashboard and sends the alerts. Start it in a second Terminal: "
           "python3 ../scheduled_monitor.py --every 60")
if os.path.exists("monitor_log.csv"):
    mlog = pd.read_csv("monitor_log.csv")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cycles checked", len(mlog))
    m2.metric("FAIL (maintenance required)", int((mlog["check"] == "FAIL").sum()))
    m3.metric("PASS", int((mlog["check"] == "PASS").sum()))
    m4.metric("Last run", str(mlog["time"].iloc[-1])[11:] if len(mlog) else "-")
    st.dataframe(mlog.iloc[::-1].head(50)[["time", "cycle", "check", "risk_level", "reasons",
                                            "notified", "work_order"]],
                 hide_index=True, width="stretch")
else:
    st.info("The scheduled monitor has not run yet.")

st.divider()
st.subheader("🔍 Inspect a Single Cycle")
shown = st.slider("Select a held-out cycle to inspect", 1, len(TEST_CYCLES), 1)
cycle_id = shown - 1   # tools count from 0; the dashboard shows cycles from 1
predictions = get_fault_predictions(cycle_id)
single_risk = assess_risk(cycle_id)
(st.error if single_risk["check"] == "FAIL" else st.success)(
    ("FAIL: maintenance required" if single_risk["check"] == "FAIL" else "PASS: no maintenance required")
    + f" (risk {single_risk['risk_level']}). {single_risk['recommended_action']}")

cols = st.columns(4)
for col, fault in zip(cols, fault_labels):
    info = predictions[fault]
    with col:
        if info["status"] == "not_available":
            st.markdown(f"**{fault_labels[fault]}**")
            st.info("No prediction. On unseen runs no model beat simple guessing, so the "
                    "accumulator pre-charge needs a manual check.")
            continue
        severity = info["severity_score"]
        color = "green" if severity == 0 else ("orange" if severity < 70 else "red")
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=severity, title={"text": fault_labels[fault]},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, 30], "color": "#d4f7d4"},
                             {"range": [30, 70], "color": "#fff3cd"},
                             {"range": [70, 100], "color": "#f8d7da"}]},
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.write(f"**{info['description']}**")
        if info["status"] == "uncertain":
            st.warning(f"Uncertain ({info['confidence']*100:.1f}% confidence): recommend manual inspection")
        else:
            st.caption(f"Model confidence: {info['confidence']*100:.1f}%")
        st.caption(trust_text(fault))

# Where this cycle sits among all held-out cycles, for the key sensors
st.plotly_chart(analytics.sensor_context_chart(shown), width="stretch")

# Why this prediction
st.markdown("#### 🔎 Why this prediction")
expl = explain_cycle(cycle_id, top_n=6)["faults"]
modelled = [f for f in fault_labels if f in expl]
default = max(modelled, key=lambda f: (predictions[f]["severity_score"], f != "cooler_condition"))
fault_pick = st.radio("Explain", modelled, index=modelled.index(default), horizontal=True,
                      format_func=fault_labels.get)
e = expl[fault_pick]
drivers = [d for d in e["drivers"] if d["effect"] > 0.001] or e["drivers"][:3]
names = [d["name"] for d in drivers][::-1]
effects = [d["effect"] for d in drivers][::-1]
hover = [f"{d['name']}<br>this cycle: {d['value']:.4g}<br>healthy cycles: {d['healthy_value']:.4g}"
         for d in drivers][::-1]
why_fig = go.Figure(go.Bar(x=effects, y=names, orientation="h", marker_color="#1f77b4",
                           text=[f"{v:.0%}" for v in effects], textposition="outside",
                           hovertext=hover, hoverinfo="text"))
why_fig.update_layout(
    title=f"{fault_labels[fault_pick]}: '{e['predicted']}' ({e['confidence']:.0%} confident)",
    height=60 + 45 * len(drivers), margin=dict(l=20, r=40, t=50, b=30),
    xaxis=dict(tickformat=".0%", range=[0, max(effects + [0.05]) * 1.25]))
st.plotly_chart(why_fig, width="stretch")
st.caption(e["method"] + ". Hover a bar to compare this cycle with healthy cycles."
           + ("" if e["validated"] else " The cooler model could not be validated on independent runs."))

st.divider()
st.subheader("🤖 Maintenance Advisor Agent")
st.write("Ask the agent to analyze the cycle selected above. (Runs on request, to save API quota; "
         "the live replay above calls it automatically when the risk level changes.)")

if not HAS_KEY:
    st.error("No agent backend: set GEMINI_API_KEY, or unset AGENT_BACKEND to allow the local "
             "Ollama model, then restart the dashboard.")
elif st.button("Get maintenance recommendation", type="primary"):
    with st.spinner(f"Agent is analyzing cycle {shown}..."):
        try:
            answer = recommendation_for(cycle_id)
            st.success(f"Recommendation for cycle {shown}")
            st.markdown(md_safe(answer))
        except Exception as err:
            st.error(f"Agent unavailable: {err}")

# ---------------------------------------------------------------------------
# ANALYTICS: fleet heatmap, cycle comparison and sensor explorer from Alain's
# analytics dashboard (dashboard1.py), plus the risk breakdown, raw signals and
# model charts. Charts live in analytics.py.
# ---------------------------------------------------------------------------
st.divider()
st.subheader("📊 Analytics")
st.caption(f"Data and model analysis across all {len(TEST_CYCLES)} held-out cycles. Charts for one cycle use "
           f"the cycle selected in 'Inspect a Single Cycle' above (now cycle {shown}). Heatmap, comparison "
           "and sensor explorer from Alain's analytics dashboard.")
analytics.render_risk_row()
analytics.render_heatmap(shown)
analytics.render_models()
st.markdown("#### Compare two cycles")
analytics.render_compare(shown)
tab_raw, tab_exp = st.tabs(["📈 Raw sensor signals", "🧭 Explore sensors"])
with tab_raw:
    analytics.render_raw(shown)
with tab_exp:
    analytics.render_explore(shown)
