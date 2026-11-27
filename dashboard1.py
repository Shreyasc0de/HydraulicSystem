"""
Hydraulic Systems Health Monitor: interactive Streamlit dashboard.

Run from the folder that contains hydraulic_models.joblib:
    streamlit run dashboard.py

Needs streamlit >= 1.35 (click-to-select on charts):  pip install -U streamlit
GEMINI_API_KEY is only needed for the optional AI advisor button.
All cycles shown are held-out cycles (never used for training).
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agent_tools import (get_fault_predictions, TEST_CYCLES, MODELS, SEVERITY_SCORE,
                         FEATURE_COLS, RELIABILITY)

st.set_page_config(page_title="Hydraulic Health Monitor", layout="wide")

FAULTS = {"cooler_condition": "Cooler", "valve_condition": "Valve",
          "pump_leakage": "Pump", "accumulator_pressure": "Accumulator"}
BAND_COLORS = {"Healthy": "#2ca02c", "Watch": "#ff9f1c", "Urgent": "#d62728"}
SENSORS = [c for c in FEATURE_COLS if c.endswith("_mean")]
KEY_SENSORS = [c for c in ["PS1_mean", "PS2_mean", "PS3_mean", "PS4_mean", "PS5_mean", "PS6_mean",
                           "EPS1_mean", "FS1_mean", "FS2_mean", "TS1_mean", "TS2_mean", "TS3_mean",
                           "TS4_mean", "VS1_mean", "CE_mean", "CP_mean", "SE_mean"] if c in TEST_CYCLES.columns]
TEST = TEST_CYCLES.reset_index(drop=True)
N = len(TEST)

st.markdown("""<style>
.block-container {padding-top: 1.2rem;}
div[data-testid="stMetric"] {background: rgba(128,128,128,0.08); border-radius: 10px; padding: 8px 14px;}
</style>""", unsafe_allow_html=True)


def band(score):
    return "Healthy" if score < 30 else ("Watch" if score < 70 else "Urgent")


def trust_badge(fault):
    r = RELIABILITY[fault]
    if r["validated_accuracy"] is not None:
        return f"{r['validated_accuracy']*100:.0f}% verified"
    return {"unvalidated": "unverified", "none": "no model"}[r["trust_level"]]


@st.cache_data(show_spinner="Scoring fleet...")
def fleet_severity():
    X = TEST[FEATURE_COLS]
    out = pd.DataFrame(index=TEST.index)
    for fault, model in MODELS.items():
        out[fault] = pd.Series(model.predict(X), index=X.index).map(SEVERITY_SCORE[fault]).fillna(0)
    return out


@st.cache_data(show_spinner=False)
def noise_accuracy(noise):
    """Fleet accuracy vs true labels when Gaussian noise (fraction of each feature's std) is added."""
    rng = np.random.default_rng(42)
    X = TEST[FEATURE_COLS]
    Xn = X + rng.normal(0, X.std().values * noise, size=X.shape) if noise > 0 else X
    return {f: float((m.predict(Xn) == TEST[f].values).mean()) for f, m in MODELS.items()}


SEV = fleet_severity().copy()

# ---- click-to-select: read the fleet scatter's selection BEFORE the slider exists ----
st.session_state.setdefault("cycle", int(SEV.sum(axis=1).values.argmax()))
try:
    pts = st.session_state["fleet_scatter"]["selection"]["points"]
    if pts and pts[0]["x"] != st.session_state.get("last_click"):
        st.session_state["last_click"] = pts[0]["x"]
        st.session_state["cycle"] = int(pts[0]["x"])
except (KeyError, TypeError):
    pass

# ---------------------------------------------------------------------------
# SIDEBAR: global controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Controls")
    shown = st.multiselect("Faults included", list(MODELS), default=list(MODELS),
                           format_func=lambda f: FAULTS[f])
    if not shown:
        st.warning("Pick at least one fault.")
        st.stop()
    min_sev = st.slider("Only flag cycles with severity ≥", 0, 200, 0, step=10)
    st.divider()
    st.subheader("Selected cycle")
    cycle_id = st.slider("Cycle", 0, N - 1, key="cycle")
    b1, b2, b3 = st.columns(3)
    b1.button("◀", use_container_width=True,
              on_click=lambda: st.session_state.update(cycle=max(0, st.session_state.cycle - 1)))
    b2.button("▶", use_container_width=True,
              on_click=lambda: st.session_state.update(cycle=min(N - 1, st.session_state.cycle + 1)))
    worst = int(SEV[shown].sum(axis=1).values.argmax())
    b3.button("🔥", use_container_width=True, help="Jump to worst cycle",
              on_click=lambda: st.session_state.update(cycle=worst))

SEV["combined"] = SEV[shown].sum(axis=1)
flagged = SEV["combined"] >= min_sev

st.title("🔧 Hydraulic Systems Health Monitor")
tab_fleet, tab_inspect, tab_compare, tab_whatif, tab_explore = st.tabs(
    ["📊 Fleet", "🔍 Inspect", "⚖️ Compare", "🎛️ What-if noise", "🧭 Explore"])

# ===========================================================================
# FLEET
# ===========================================================================
with tab_fleet:
    cols = st.columns(4)
    for col, (fault, label) in zip(cols, FAULTS.items()):
        with col:
            if fault in SEV.columns and fault in shown:
                st.metric(label, f"{(SEV[fault][flagged] >= 70).mean() * 100:.0f}% urgent",
                          trust_badge(fault), delta_color="off")
            else:
                st.metric(label, "n/a" if fault not in SEV.columns else "hidden",
                          trust_badge(fault), delta_color="off")

    left, right = st.columns([1, 2])
    with left:
        fig = go.Figure()
        pct = {b: [] for b in BAND_COLORS}
        for f in shown:
            bands = SEV[f][flagged].map(band).value_counts(normalize=True) * 100
            for b in BAND_COLORS:
                pct[b].append(bands.get(b, 0))
        for b, color in BAND_COLORS.items():
            fig.add_trace(go.Bar(name=b, y=[FAULTS[f] for f in shown], x=pct[b], orientation="h",
                                 marker_color=color, text=[f"{v:.0f}%" if v >= 6 else "" for v in pct[b]],
                                 textposition="inside"))
        fig.update_layout(barmode="stack", height=320, title="Fleet health mix",
                          xaxis=dict(range=[0, 100], ticksuffix="%"), margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=SEV.index[~flagged], y=SEV["combined"][~flagged], mode="markers",
                                marker=dict(size=5, color="#d0d5da"), hoverinfo="skip", name="below filter"))
        sc.add_trace(go.Scatter(x=SEV.index[flagged], y=SEV["combined"][flagged], mode="markers",
                                marker=dict(size=7, color=SEV["combined"][flagged], colorscale="RdYlGn_r",
                                            cmin=0, cmax=max(100, SEV["combined"].max()),
                                            colorbar=dict(title="Severity", thickness=10)),
                                hovertemplate="Cycle %{x}<br>Severity %{y}<extra></extra>", name="cycles"))
        sc.add_trace(go.Scatter(x=[cycle_id], y=[SEV["combined"].iloc[cycle_id]], mode="markers",
                                marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(width=3, color="#1f4e79")),
                                hoverinfo="skip", name="selected"))
        sc.update_layout(height=320, title="Click a dot to inspect that cycle", showlegend=False,
                         margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Cycle", yaxis_title="Combined severity")
        st.plotly_chart(sc, use_container_width=True, on_select="rerun",
                        selection_mode="points", key="fleet_scatter")

    heat = go.Figure(go.Heatmap(
        z=SEV[shown].T.values, y=[FAULTS[f] for f in shown], x=SEV.index,
        colorscale=[[0, "#2ca02c"], [0.3, "#ffd166"], [1, "#d62728"]], zmin=0, zmax=100,
        colorbar=dict(title="Severity", thickness=10)))
    heat.add_vline(x=cycle_id, line_color="#1f4e79", line_width=2)
    heat.update_layout(height=230, title="Severity by cycle", margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Cycle")
    st.plotly_chart(heat, use_container_width=True)

    with st.expander(f"Flagged cycles table ({int(flagged.sum())})"):
        table = SEV[flagged].rename(columns=FAULTS | {"combined": "Combined"}).sort_values("Combined", ascending=False)
        table.index.name = "Cycle"
        st.dataframe(table, use_container_width=True)
        st.download_button("⬇️ Download CSV", table.to_csv().encode(), "flagged_cycles.csv", "text/csv")

# ===========================================================================
# INSPECT
# ===========================================================================
with tab_inspect:
    preds = get_fault_predictions(cycle_id)
    g = make_subplots(rows=1, cols=4, specs=[[{"type": "indicator"}] * 4])
    for i, (fault, label) in enumerate(FAULTS.items(), start=1):
        info = preds[fault]
        if info["status"] == "not_available":
            g.add_trace(go.Indicator(mode="number", value=None, title={
                "text": f"{label}<br><span style='font-size:12px'>no model: inspect manually</span>"}), row=1, col=i)
            continue
        s = info["severity_score"]
        g.add_trace(go.Indicator(
            mode="gauge+number", value=s, title={"text": label + ("  ⚠️" if info["status"] == "uncertain" else "")},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": BAND_COLORS[band(s)], "thickness": 0.35},
                   "steps": [{"range": [0, 30], "color": "#e3f6e3"}, {"range": [30, 70], "color": "#fff1cf"},
                             {"range": [70, 100], "color": "#fadadd"}]}), row=1, col=i)
    g.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=0), title=f"Cycle {cycle_id}")
    st.plotly_chart(g, use_container_width=True)

    a, b = st.columns([1, 2])
    with a:
        conf = [(FAULTS[f], preds[f]["confidence"] * 100, preds[f]["status"]) for f in FAULTS
                if preds[f]["status"] != "not_available"]
        cf = go.Figure(go.Bar(x=[v for _, v, _ in conf], y=[l for l, _, _ in conf], orientation="h",
                              marker_color=["#ff9f1c" if s == "uncertain" else "#3b6ea5" for _, _, s in conf],
                              text=[f"{v:.0f}%" for _, v, _ in conf], textposition="inside"))
        cf.update_layout(height=320, title="Model confidence (orange = uncertain)",
                         xaxis=dict(range=[0, 100], ticksuffix="%"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(cf, use_container_width=True)
    with b:
        z = ((TEST.loc[cycle_id, KEY_SENSORS] - TEST[KEY_SENSORS].mean()) / TEST[KEY_SENSORS].std()).sort_values()
        zf = go.Figure(go.Bar(x=z.values, y=[s.replace("_mean", "") for s in z.index], orientation="h",
                              marker_color=["#d62728" if abs(v) > 2 else "#9aa7b4" for v in z.values]))
        zf.add_vline(x=0, line_color="gray")
        zf.update_layout(height=320, title="Sensors vs fleet (z-score; red = unusual)",
                         margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(zf, use_container_width=True)

    c1, c2 = st.columns(2)
    fault_pick = c1.selectbox("Fault", [f for f in FAULTS if f in TEST.columns], format_func=lambda f: FAULTS[f])
    sensor_pick = c2.selectbox("Sensor", SENSORS, index=SENSORS.index("TS1_mean") if "TS1_mean" in SENSORS else 0)
    bx = go.Figure()
    for lvl in sorted(TEST[fault_pick].unique()):
        bx.add_trace(go.Box(y=TEST.loc[TEST[fault_pick] == lvl, sensor_pick], name=str(lvl),
                            marker_color="#9aa7b4", boxpoints=False))
    bx.add_hline(y=TEST.loc[cycle_id, sensor_pick], line_color="#d62728", line_dash="dash",
                 annotation_text="this cycle", annotation_position="top left")
    bx.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=40, b=10),
                     title=f"{sensor_pick} by {FAULTS[fault_pick].lower()} level", xaxis_title="Level")
    st.plotly_chart(bx, use_container_width=True)

    @st.cache_data(show_spinner=False)
    def recommendation_for(cycle):
        from agent import run_agent
        return run_agent(f"Analyze cycle {cycle} and give me a maintenance recommendation.")

    with st.expander("🤖 AI maintenance advisor"):
        if not os.environ.get("GEMINI_API_KEY"):
            st.caption("Set GEMINI_API_KEY and restart to enable.")
        elif st.button(f"Generate recommendation for cycle {cycle_id}"):
            with st.spinner("Analyzing..."):
                st.write(recommendation_for(cycle_id))

# ===========================================================================
# COMPARE
# ===========================================================================
with tab_compare:
    c1, c2 = st.columns(2)
    cyc_a = c1.number_input("Cycle A", 0, N - 1, cycle_id)
    cyc_b = c2.number_input("Cycle B", 0, N - 1, min(N - 1, worst))
    x = [FAULTS[f] for f in shown]
    cmp_fig = go.Figure()
    cmp_fig.add_trace(go.Bar(name=f"Cycle {cyc_a}", x=x, y=[SEV.loc[cyc_a, f] for f in shown], marker_color="#3b6ea5"))
    cmp_fig.add_trace(go.Bar(name=f"Cycle {cyc_b}", x=x, y=[SEV.loc[cyc_b, f] for f in shown], marker_color="#d62728"))
    cmp_fig.update_layout(barmode="group", height=300, title="Severity by fault", yaxis_range=[0, 100],
                          margin=dict(l=10, r=10, t=40, b=10))

    zs = (TEST[KEY_SENSORS] - TEST[KEY_SENSORS].mean()) / TEST[KEY_SENSORS].std()
    radar = go.Figure()
    labels = [s.replace("_mean", "") for s in KEY_SENSORS]
    for cyc, color in [(cyc_a, "#3b6ea5"), (cyc_b, "#d62728")]:
        radar.add_trace(go.Scatterpolar(r=zs.loc[cyc].values, theta=labels, fill="toself", name=f"Cycle {cyc}",
                                        line_color=color, opacity=0.6))
    radar.update_layout(height=380, title="Sensor profile (z-score)", margin=dict(l=40, r=40, t=50, b=20))
    l, r = st.columns(2)
    l.plotly_chart(cmp_fig, use_container_width=True)
    r.plotly_chart(radar, use_container_width=True)

# ===========================================================================
# WHAT-IF NOISE
# ===========================================================================
with tab_whatif:
    noise = st.slider("Sensor noise (% of each feature's std. dev.)", 0, 100, 0, step=5) / 100
    left, right = st.columns(2)

    with left:
        levels = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
        curves = go.Figure()
        for f in MODELS:
            curves.add_trace(go.Scatter(x=[n * 100 for n in levels], y=[noise_accuracy(n)[f] for n in levels],
                                        mode="lines+markers", name=FAULTS[f] + (" (unverified)" if f == "cooler_condition" else "")))
        curves.add_vline(x=noise * 100, line_dash="dash", line_color="gray")
        curves.update_layout(height=340, title="Fleet accuracy vs noise", yaxis=dict(range=[0, 1.05], tickformat=".0%"),
                             xaxis_title="Noise (%)", margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(curves, use_container_width=True)

    with right:
        rng = np.random.default_rng(7)
        row = TEST.loc[[cycle_id], FEATURE_COLS]
        noisy = row + rng.normal(0, TEST[FEATURE_COLS].std().values * noise, size=row.shape)
        base_s, noisy_s = [], []
        for f, m in MODELS.items():
            base_s.append(SEVERITY_SCORE[f].get(m.predict(row)[0], 0))
            noisy_s.append(SEVERITY_SCORE[f].get(m.predict(noisy)[0], 0))
        wf = go.Figure()
        wf.add_trace(go.Bar(name="Clean", x=[FAULTS[f] for f in MODELS], y=base_s, marker_color="#3b6ea5"))
        wf.add_trace(go.Bar(name=f"Noisy ({noise*100:.0f}%)", x=[FAULTS[f] for f in MODELS], y=noisy_s,
                            marker_color="#ff9f1c"))
        wf.update_layout(barmode="group", height=340, title=f"Cycle {cycle_id}: does the diagnosis change?",
                         yaxis_range=[0, 100], margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(wf, use_container_width=True)

# ===========================================================================
# EXPLORE
# ===========================================================================
with tab_explore:
    c1, c2, c3 = st.columns(3)
    xs = c1.selectbox("X sensor", SENSORS, index=SENSORS.index("TS1_mean") if "TS1_mean" in SENSORS else 0)
    ys = c2.selectbox("Y sensor", SENSORS, index=SENSORS.index("PS2_mean") if "PS2_mean" in SENSORS else 1)
    color_by = c3.selectbox("Colour by", list(MODELS) + ["combined"],
                            format_func=lambda f: FAULTS.get(f, "Combined severity"))
    cvals = SEV[color_by]
    ex = go.Figure(go.Scatter(
        x=TEST[xs], y=TEST[ys], mode="markers",
        marker=dict(size=7, color=cvals, colorscale="RdYlGn_r", colorbar=dict(title="Severity", thickness=10), opacity=0.8),
        customdata=np.stack([TEST.index, cvals], axis=1),
        hovertemplate="Cycle %{customdata[0]}<br>Severity %{customdata[1]:.0f}<extra></extra>"))
    ex.add_trace(go.Scatter(x=[TEST.loc[cycle_id, xs]], y=[TEST.loc[cycle_id, ys]], mode="markers",
                            marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=3, color="#1f4e79")),
                            hoverinfo="skip"))
    ex.update_layout(height=520, showlegend=False, xaxis_title=xs, yaxis_title=ys, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(ex, use_container_width=True)
