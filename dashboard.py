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
import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from agent_tools import (get_fault_predictions, TEST_CYCLES, MODELS, SEVERITY_SCORE,
                         FEATURE_COLS, RELIABILITY, assess_risk, send_notification,
                         read_notifications, NOTIFICATIONS_FILE)

st.set_page_config(page_title="Hydraulic Systems Health Monitor", layout="wide")
st.title("🔧 Hydraulic Systems — Machine Health Monitor")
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
    return run_agent(f"Analyze cycle {cycle} and give me a maintenance recommendation.")


# The agent can run if there is a Gemini key, or if the local Ollama backend is allowed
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
    st.dataframe(pd.DataFrame({"cycle_id": worst.index, "combined_severity": worst.values}),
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
for key, default in {"live": False, "live_pos": 0, "live_last": 0.0, "live_sig": None,
                     "live_reco": None, "live_reco_cycle": None, "live_log": [],
                     "live_risk_sig": None, "live_seen_alerts": 0, "alert_hist": {}}.items():
    ss.setdefault(key, default)

c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
speed_label = c1.selectbox("Playback speed", list(SPEEDS), index=1)
sensor = c2.selectbox("Sensor to chart", list(SENSORS), format_func=SENSORS.get)
if c3.button("⏸ Pause" if ss.live else "▶ Start", width="stretch"):
    ss.live = not ss.live
    ss.live_last = time.time()
    st.rerun()
if c4.button("↺ Reset", width="stretch"):
    ss.update(live=False, live_pos=0, live_last=0.0, live_sig=None, live_reco=None,
              live_reco_cycle=None, live_log=[], live_risk_sig=None, live_seen_alerts=0,
              alert_hist={})
    open(NOTIFICATIONS_FILE, "w").close()   # start a fresh notification log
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


def sensor_chart(pos):
    lo = max(0, pos - WINDOW + 1)
    y = TEST_CYCLES[sensor].iloc[lo:pos + 1].values
    x = list(range(lo + 1, pos + 2))
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", marker=dict(size=4),
                               line=dict(color="#6f42c1", width=2), name=SENSORS[sensor]))
    if len(y) >= 10:   # rolling average, like a moving average on a stock chart
        fig.add_trace(go.Scatter(x=x, y=pd.Series(y).rolling(10).mean(), mode="lines",
                                 line=dict(color="gray", dash="dash"), name="10-cycle average"))
    fig.update_layout(title=f"{SENSORS[sensor]} per cycle", height=300,
                      margin=dict(l=20, r=20, t=40, b=20), xaxis_title="Cycle",
                      legend=dict(orientation="h", y=-0.3))
    return fig


def fallback_notification(cycle, risk):
    """Used when there is no API key: a template message instead of an agent-written one."""
    parts = [r for lv in ["HIGH", "MEDIUM", "LOW"] for r in risk["reasons"][lv]]
    send_notification(cycle, f"{risk['risk_level'].title()} risk on hydraulic rig, cycle {cycle + 1}",
                      "; ".join(parts) + ". " + risk["recommended_action"])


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
                + f" · Risk: {LEVEL_ICON[risk['risk_level']]} **{risk['risk_level']}**")

    cols = st.columns(4)
    for col, fault in zip(cols, fault_labels):
        info = preds[fault]
        with col:
            if info["status"] == "not_available":
                st.metric(fault_labels[fault], "No model")
                continue
            sev = info["severity_score"]
            prev = SEV[fault].iloc[cycle - 1] if cycle > 0 else sev
            icon = "🟢" if sev == 0 else ("🟠" if sev < 70 else "🔴")
            st.metric(fault_labels[fault], f"{icon} {sev:.0f}",
                      delta=None if sev == prev else f"{sev - prev:+.0f}", delta_color="inverse")
            st.caption(info["description"] + (" (uncertain)" if info["status"] == "uncertain" else ""))

    ch1, ch2 = st.columns(2)
    ch1.plotly_chart(history_chart(cycle), width="stretch")
    ch2.plotly_chart(sensor_chart(cycle), width="stretch")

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
    if level != "NONE" and not recent and ss.live_risk_sig != (cycle, level):
        ss.live_risk_sig = (cycle, level)
        ss.alert_hist[level] = cycle
        if HAS_KEY:
            with st.spinner(f"{level} risk detected. Agent is analyzing cycle {cycle + 1} and notifying..."):
                try:
                    from agent import run_agent
                    ss.live_reco = run_agent(
                        f"Analyze cycle {cycle} and give me a maintenance recommendation. "
                        "Then send the notification its risk level requires.", notify=True)
                except Exception as err:
                    ss.live_reco = f"Agent unavailable: {err}"
                    fallback_notification(cycle, risk)
        else:
            fallback_notification(cycle, risk)
        ss.live_reco_cycle = cycle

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
                st.write(ss.live_reco)
        elif not HAS_KEY:
            st.info("No GEMINI_API_KEY set: notifications use a fixed template instead of the agent.")
        if ss.live_log:
            with st.expander("Change log", expanded=False):
                st.dataframe(pd.DataFrame(ss.live_log[:30]), hide_index=True, width="stretch")
    with right:
        st.markdown("**🔔 Notifications sent**")
        if alerts:
            st.dataframe(pd.DataFrame([{
                "level": f"{LEVEL_ICON[a['level']]} {a['level']}",
                "cycle": a["cycle_id"] + 1,
                "to": ", ".join(a["recipients"]),
                "subject": a["subject"],
            } for a in alerts]), hide_index=True, width="stretch")
            with st.expander("Latest message"):
                st.write(alerts[0]["message"])
        else:
            st.caption("None yet.")


live_panel()

st.divider()

# ---------------------------------------------------------------------------
# PER-CYCLE DRILL-DOWN: gauges + live agent recommendation
# ---------------------------------------------------------------------------
st.subheader("🔍 Inspect a Single Cycle")
cycle_id = st.slider("Select a held-out cycle to inspect", 0, len(TEST_CYCLES) - 1, 0)
predictions = get_fault_predictions(cycle_id)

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

st.divider()
st.subheader("🤖 Maintenance Advisor Agent")
st.write("Ask the agent to analyze the cycle selected above. (Runs on request, to save API quota; "
         "the live replay above calls it automatically when the risk level changes.)")

if not HAS_KEY:
    st.error("No agent backend: set GEMINI_API_KEY, or unset AGENT_BACKEND to allow the local "
             "Ollama model, then restart the dashboard.")
elif st.button("Get maintenance recommendation", type="primary"):
    with st.spinner(f"Agent is analyzing cycle {cycle_id}..."):
        try:
            answer = recommendation_for(cycle_id)
            st.success(f"Recommendation for cycle {cycle_id}")
            st.write(answer)
        except Exception as err:
            st.error(f"Agent unavailable: {err}")
