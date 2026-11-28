"""
Hydraulic Systems Health Monitor: analytics dashboard (Streamlit).
Built by Alain Areeba Siddiqui; Models, Raw signals and the risk breakdown added by Shreya Silwal.

The main dashboard (dashboard.py) is for live monitoring, alerts and the agent.
This one is for exploring the data and the models.

Run from the repo folder or the data folder:
    streamlit run dashboard1.py --server.port 8503
    streamlit run ../dashboard1.py --server.port 8503

Needs streamlit >= 1.35 (click-to-select on charts):  pip install -U streamlit
GEMINI_API_KEY is only needed for the optional AI advisor button.
All cycles shown are held-out cycles (never used for training), numbered from 1
like the main dashboard and the agent.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "condition+monitoring+of+hydraulic+systems")
# The models and data live in the data folder; work from there wherever the app was started
if not os.path.exists("hydraulic_models.joblib") and os.path.exists(os.path.join(DATA_DIR, "hydraulic_models.joblib")):
    os.chdir(DATA_DIR)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from agent_tools import (get_fault_predictions, assess_risk, TEST_CYCLES, MODELS,  # noqa: E402
                         SEVERITY_SCORE, FEATURE_COLS, RELIABILITY, IMPORTANCE, nice_name)

st.set_page_config(page_title="Hydraulic Analytics", layout="wide")

FAULTS = {"cooler_condition": "Cooler", "valve_condition": "Valve",
          "pump_leakage": "Pump", "accumulator_pressure": "Accumulator"}
BAND_COLORS = {"Healthy": "#2ca02c", "Watch": "#ff9f1c", "Urgent": "#d62728"}
LEVEL_COLORS = {"HIGH": "#d62728", "MEDIUM": "#ff9f1c", "LOW": "#ffd166", "NONE": "#2ca02c"}
SENSORS = [c for c in FEATURE_COLS if c.endswith("_mean")]
KEY_SENSORS = [c for c in ["PS1_mean", "PS2_mean", "PS3_mean", "PS4_mean", "PS5_mean", "PS6_mean",
                           "EPS1_mean", "FS1_mean", "FS2_mean", "TS1_mean", "TS2_mean", "TS3_mean",
                           "TS4_mean", "VS1_mean", "CE_mean", "CP_mean", "SE_mean"] if c in TEST_CYCLES.columns]
TEST = TEST_CYCLES.reset_index(drop=True)
TEST.index = TEST.index + 1          # cycle numbers shown from 1; tools count from 0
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


@st.cache_data(show_spinner="Assessing risk for every cycle...")
def fleet_risk():
    rows = []
    for c in TEST.index:
        r = assess_risk(int(c) - 1)
        rows.append({"cycle": c, "risk_level": r["risk_level"], "check": r["check"],
                     "cost_at_risk_usd": r["cost_estimate"]["cost_at_risk_usd"]})
    return pd.DataFrame(rows).set_index("cycle")


@st.cache_data(show_spinner=False)
def noise_accuracy(noise):
    """Fleet accuracy vs true labels when Gaussian noise (fraction of each feature's std) is added."""
    rng = np.random.default_rng(42)
    X = TEST[FEATURE_COLS]
    Xn = X + rng.normal(0, X.std().values * noise, size=X.shape) if noise > 0 else X
    return {f: float((m.predict(Xn) == TEST[f].values).mean()) for f, m in MODELS.items()}


SEV = fleet_severity().copy()
RISK = fleet_risk()

# ---- click-to-select: read the fleet scatter's selection BEFORE the slider exists ----
st.session_state.setdefault("cycle", int(SEV.sum(axis=1).idxmax()))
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
    cycle_id = st.slider("Cycle", 1, N, key="cycle")
    b1, b2, b3 = st.columns(3)
    b1.button("◀", width="stretch",
              on_click=lambda: st.session_state.update(cycle=max(1, st.session_state.cycle - 1)))
    b2.button("▶", width="stretch",
              on_click=lambda: st.session_state.update(cycle=min(N, st.session_state.cycle + 1)))
    worst = int(SEV[shown].sum(axis=1).idxmax())
    b3.button("🔥", width="stretch", help="Jump to worst cycle",
              on_click=lambda: st.session_state.update(cycle=worst))
    r = RISK.loc[cycle_id]
    (st.error if r["check"] == "FAIL" else st.success)(
        f"Cycle {cycle_id}: {'FAIL, maintenance required' if r['check'] == 'FAIL' else 'PASS'} "
        f"(risk {r['risk_level']})")
    st.caption("Live monitoring, alerts and the agent are in the main dashboard (dashboard.py).")

SEV["combined"] = SEV[shown].sum(axis=1)
flagged = SEV["combined"] >= min_sev

st.title("🔧 Hydraulic Systems Analytics")
tab_fleet, tab_inspect, tab_raw, tab_models, tab_compare, tab_whatif, tab_explore = st.tabs(
    ["📊 Fleet", "🔍 Inspect", "📈 Raw signals", "🧠 Models", "⚖️ Compare", "🎛️ What-if noise", "🧭 Explore"])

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

    # Pass/fail and risk across all held-out cycles
    p1, p2, p3 = st.columns([1, 1, 1.4])
    with p1:
        counts = RISK["check"].value_counts()
        donut = go.Figure(go.Pie(labels=["FAIL", "PASS"], values=[counts.get("FAIL", 0), counts.get("PASS", 0)],
                                 hole=0.6, marker_colors=["#d62728", "#2ca02c"], sort=False,
                                 textinfo="label+percent"))
        donut.update_layout(height=280, title="Maintenance required?", showlegend=False,
                            margin=dict(l=10, r=10, t=40, b=10),
                            annotations=[dict(text=f"{N}<br>cycles", showarrow=False, font_size=14)])
        st.plotly_chart(donut, width="stretch")
    with p2:
        lv = RISK["risk_level"].value_counts().reindex(["HIGH", "MEDIUM", "LOW", "NONE"]).fillna(0)
        rb = go.Figure(go.Bar(x=lv.index, y=lv.values, marker_color=[LEVEL_COLORS[k] for k in lv.index],
                              text=[int(v) for v in lv.values], textposition="outside"))
        rb.update_layout(height=280, title="Cycles by risk level", margin=dict(l=10, r=10, t=40, b=10),
                         yaxis=dict(range=[0, lv.max() * 1.2]))
        st.plotly_chart(rb, width="stretch")
    with p3:
        cost = RISK["cost_at_risk_usd"]
        cf = go.Figure(go.Scatter(x=cost.index, y=cost.cumsum() / 1e6, mode="lines", line_color="#1f4e79",
                                  fill="tozeroy", hovertemplate="Cycle %{x}<br>$%{y:.2f}M<extra></extra>"))
        cf.update_layout(height=280, title=f"Cumulative downtime cost at risk (assumed rates): "
                                           f"${cost.sum() / 1e6:.1f}M",
                         xaxis_title="Cycle", yaxis_title="$ millions", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(cf, width="stretch")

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
        st.plotly_chart(fig, width="stretch")

    with right:
        sc = go.Figure()
        sc.add_trace(go.Scatter(x=SEV.index[~flagged], y=SEV["combined"][~flagged], mode="markers",
                                marker=dict(size=5, color="#d0d5da"), hoverinfo="skip", name="below filter"))
        sc.add_trace(go.Scatter(x=SEV.index[flagged], y=SEV["combined"][flagged], mode="markers",
                                marker=dict(size=7, color=SEV["combined"][flagged], colorscale="RdYlGn_r",
                                            cmin=0, cmax=max(100, SEV["combined"].max()),
                                            colorbar=dict(title="Severity", thickness=10)),
                                hovertemplate="Cycle %{x}<br>Severity %{y}<extra></extra>", name="cycles"))
        sc.add_trace(go.Scatter(x=[cycle_id], y=[SEV["combined"].loc[cycle_id]], mode="markers",
                                marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(width=3, color="#1f4e79")),
                                hoverinfo="skip", name="selected"))
        sc.update_layout(height=320, title="Click a dot to inspect that cycle", showlegend=False,
                         margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Cycle", yaxis_title="Combined severity")
        st.plotly_chart(sc, width="stretch", on_select="rerun", selection_mode="points", key="fleet_scatter")

    heat = go.Figure(go.Heatmap(
        z=SEV[shown].T.values, y=[FAULTS[f] for f in shown], x=SEV.index,
        colorscale=[[0, "#2ca02c"], [0.3, "#ffd166"], [1, "#d62728"]], zmin=0, zmax=100,
        colorbar=dict(title="Severity", thickness=10)))
    heat.add_vline(x=cycle_id, line_color="#1f4e79", line_width=2)
    heat.update_layout(height=230, title="Severity by cycle", margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Cycle")
    st.plotly_chart(heat, width="stretch")

    with st.expander(f"Flagged cycles table ({int(flagged.sum())})"):
        table = SEV[flagged].rename(columns=FAULTS | {"combined": "Combined"}).join(
            RISK[["check", "risk_level"]]).sort_values("Combined", ascending=False)
        table.index.name = "Cycle"
        st.dataframe(table, width="stretch")
        st.download_button("⬇️ Download CSV", table.to_csv().encode(), "flagged_cycles.csv", "text/csv")

# ===========================================================================
# INSPECT
# ===========================================================================
with tab_inspect:
    preds = get_fault_predictions(cycle_id - 1)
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
    st.plotly_chart(g, width="stretch")

    a, b = st.columns([1, 2])
    with a:
        conf = [(FAULTS[f], preds[f]["confidence"] * 100, preds[f]["status"]) for f in FAULTS
                if preds[f]["status"] != "not_available"]
        cf = go.Figure(go.Bar(x=[v for _, v, _ in conf], y=[l for l, _, _ in conf], orientation="h",
                              marker_color=["#ff9f1c" if s == "uncertain" else "#3b6ea5" for _, _, s in conf],
                              text=[f"{v:.0f}%" for _, v, _ in conf], textposition="inside"))
        cf.update_layout(height=320, title="Model confidence (orange = uncertain)",
                         xaxis=dict(range=[0, 100], ticksuffix="%"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(cf, width="stretch")
    with b:
        z = ((TEST.loc[cycle_id, KEY_SENSORS] - TEST[KEY_SENSORS].mean()) / TEST[KEY_SENSORS].std()).sort_values()
        zf = go.Figure(go.Bar(x=z.values, y=[s.replace("_mean", "") for s in z.index], orientation="h",
                              marker_color=["#d62728" if abs(v) > 2 else "#9aa7b4" for v in z.values]))
        zf.add_vline(x=0, line_color="gray")
        zf.update_layout(height=320, title="Sensors vs fleet (z-score; red = unusual)",
                         margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(zf, width="stretch")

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
    st.plotly_chart(bx, width="stretch")

    @st.cache_data(show_spinner=False)
    def recommendation_for(cycle):
        from agent import run_agent
        return run_agent(f"Analyze cycle_id {cycle - 1} (dashboard cycle {cycle}) "
                         "and give me a maintenance recommendation.")

    with st.expander("🤖 AI maintenance advisor"):
        if not os.environ.get("GEMINI_API_KEY"):
            st.caption("Set GEMINI_API_KEY and restart to enable.")
        elif st.button(f"Generate recommendation for cycle {cycle_id}"):
            with st.spinner("Analyzing..."):
                st.markdown(recommendation_for(cycle_id).replace("$", "\\$"))

# ===========================================================================
# RAW SIGNALS: the 60-second time series behind each cycle
# ===========================================================================
RAW_SENSORS = {"PS1": ("Pressure PS1", "bar"), "PS2": ("Pressure PS2", "bar"), "PS3": ("Pressure PS3", "bar"),
               "PS4": ("Pressure PS4", "bar"), "PS5": ("Pressure PS5", "bar"), "PS6": ("Pressure PS6", "bar"),
               "EPS1": ("Motor power EPS1", "W"), "FS1": ("Flow FS1", "l/min"), "FS2": ("Flow FS2", "l/min"),
               "TS1": ("Temperature TS1", "°C"), "TS2": ("Temperature TS2", "°C"), "TS3": ("Temperature TS3", "°C"),
               "TS4": ("Temperature TS4", "°C"), "VS1": ("Vibration VS1", "mm/s"), "CE": ("Cooling efficiency CE", "%"),
               "CP": ("Cooling power CP", "kW"), "SE": ("Efficiency factor SE", "%")}


@st.cache_data(show_spinner=False)
def original_rows():
    """Row of each held-out cycle in the raw files (the test file does not keep it), found by
    matching its features to hydraulic_features.csv, whose rows are in raw-file order."""
    from sklearn.neighbors import NearestNeighbors
    allf = pd.read_csv("hydraulic_features.csv")
    scale = allf[FEATURE_COLS].std().replace(0, 1)
    nn = NearestNeighbors(n_neighbors=1).fit(allf[FEATURE_COLS] / scale)
    _, idx = nn.kneighbors(TEST[FEATURE_COLS] / scale)
    return pd.Series(idx[:, 0], index=TEST.index)


@st.cache_resource(show_spinner="Loading raw sensor file (first time only)...")
def raw_signal(sensor):
    return pd.read_csv(f"{sensor}.txt", sep="\t", header=None, dtype="float32").values


def healthy_reference():
    h = TEST[(TEST["cooler_condition"] == 100) & (TEST["valve_condition"] == 100) & (TEST["pump_leakage"] == 0)]
    return int(h.index[0]) if len(h) else None


with tab_raw:
    available = [s for s in RAW_SENSORS if os.path.exists(f"{s}.txt")]
    st.caption("Each cycle is 60 seconds of raw sensor readings (pressure and motor power at 100 Hz, "
               "flow at 10 Hz, the rest at 1 Hz). The models use features summarised from these signals.")
    if not available:
        st.info("The raw sensor files (PS1.txt and so on, about 650 MB) are not in this folder. Download them "
                "from the UCI page into condition+monitoring+of+hydraulic+systems/ to see the signals.")
    else:
        ref = healthy_reference()
        c1, c2, c3 = st.columns([1.2, 1, 1])
        pick = c1.multiselect("Sensors", available, default=[s for s in ["PS1", "TS1", "FS1", "VS1"] if s in available][:4]
                              or available[:2], format_func=lambda s: RAW_SENSORS[s][0])
        ref_cycle = c2.number_input("Compare with cycle (default: a healthy one)", 1, N, ref or 1)
        c3.markdown(f"**Cycle {cycle_id}:** cooler {TEST.loc[cycle_id, 'cooler_condition']}, "
                    f"valve {TEST.loc[cycle_id, 'valve_condition']}, pump {TEST.loc[cycle_id, 'pump_leakage']}, "
                    f"accumulator {TEST.loc[cycle_id, 'accumulator_pressure']} (true conditions)  \n"
                    f"**Cycle {ref_cycle}:** cooler {TEST.loc[ref_cycle, 'cooler_condition']}, "
                    f"valve {TEST.loc[ref_cycle, 'valve_condition']}, pump {TEST.loc[ref_cycle, 'pump_leakage']}, "
                    f"accumulator {TEST.loc[ref_cycle, 'accumulator_pressure']}")
        if pick:
            rows = original_rows()
            fig = make_subplots(rows=len(pick), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                                subplot_titles=[f"{RAW_SENSORS[s][0]} ({RAW_SENSORS[s][1]})" for s in pick])
            for i, s in enumerate(pick, start=1):
                data = raw_signal(s)
                t = np.linspace(0, 60, data.shape[1], endpoint=False)
                fig.add_trace(go.Scatter(x=t, y=data[rows[ref_cycle]], name=f"Cycle {ref_cycle}",
                                         line=dict(color="#2ca02c", width=1.5), showlegend=(i == 1)), row=i, col=1)
                fig.add_trace(go.Scatter(x=t, y=data[rows[cycle_id]], name=f"Cycle {cycle_id} (selected)",
                                         line=dict(color="#d62728", width=1.5), showlegend=(i == 1)), row=i, col=1)
            fig.update_layout(height=max(320, 220 * len(pick)), margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", y=1.06))
            fig.update_xaxes(title_text="Seconds into the cycle", row=len(pick), col=1)
            st.plotly_chart(fig, width="stretch")

# ===========================================================================
# MODELS: how the models were chosen and how well they do
# ===========================================================================
with tab_models:
    results = pd.read_csv("model_results.csv") if os.path.exists("model_results.csv") else None
    if results is None:
        st.info("Run python3 ../model.py once to create model_results.csv for the first two charts.")
    else:
        res = results.set_index("target")
        st.markdown("#### Data leakage: a random split makes every model look perfect")
        st.caption("Consecutive cycles in the same run are nearly identical. With a random split the model sees "
                   "neighbours of every test cycle, so it scores about 99%. Testing on runs the model never saw "
                   "gives the honest number.")
        honest, labels = [], []
        for t in res.index:
            if not res.at[t, "validated"]:
                honest.append(None)
                labels.append("not testable")
            else:
                best = max(res.at[t, "logreg"], res.at[t, "random_forest"], res.at[t, "grad_boost"])
                honest.append(best)
                labels.append(f"{best:.1%}" + (" (worse than guessing)"
                                               if best <= res.at[t, "majority_baseline"] + 0.05 else ""))
        names = [FAULTS[t] for t in res.index]
        lk = go.Figure()
        lk.add_trace(go.Bar(name="Random split (leaky)", x=names, y=res["leaky_random_split_rf"],
                            marker_color="#c9ced6", text=[f"{v:.1%}" for v in res["leaky_random_split_rf"]],
                            textposition="outside", textfont_size=13))
        lk.add_trace(go.Bar(name="Unseen runs (honest, best model)", x=names, y=[h or 0 for h in honest],
                            marker_color="#1f4e79", text=labels, textposition="outside",
                            constraintext="none", textfont_size=13))
        lk.add_trace(go.Scatter(name="Always guess the most common level", x=names, y=res["majority_baseline"],
                                mode="markers", marker=dict(symbol="line-ew-open", size=40, line_width=3,
                                                            color="#d62728")))
        lk.update_layout(barmode="group", height=400, yaxis=dict(range=[0, 1.15], tickformat=".0%"),
                         margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(lk, width="stretch")

        st.markdown("#### Model comparison on unseen runs")
        m1, m2 = st.columns([2, 1])
        with m1:
            mc = go.Figure()
            for col, name, color in [("logreg", "Logistic regression", "#3b6ea5"),
                                     ("random_forest", "Random forest", "#9aa7b4"),
                                     ("grad_boost", "Gradient boosting", "#ff9f1c")]:
                vals = [res.at[t, col] for t in ["valve_condition", "pump_leakage"]]
                mc.add_trace(go.Bar(name=name, x=["Valve", "Pump leakage"], y=vals,
                                    text=[f"{v:.1%}" for v in vals], textposition="outside", marker_color=color))
            mc.update_layout(barmode="group", height=340, yaxis=dict(range=[0.5, 1.03], tickformat=".0%"),
                             margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(mc, width="stretch")
        with m2:
            st.markdown("**Chosen models**\n\n"
                        f"- **Valve:** gradient boosting, {res.at['valve_condition', 'grad_boost']:.1%}\n"
                        f"- **Pump leakage:** logistic regression, {res.at['pump_leakage', 'logreg']:.1%}\n"
                        "- **Cooler:** logistic regression, cannot be independently validated\n"
                        "- **Accumulator:** no model; every model scored below guessing\n\n"
                        "Scores are 5-fold cross-validation grouped by each fault's own runs.")

    st.markdown("#### Confusion matrices on the held-out cycles")
    st.caption("Rows are the true level, columns the model's prediction. Off-diagonal cells are mistakes. "
               "This is the single 70/30 split the agent's models were trained on, so the numbers differ "
               "from the 5-fold averages above (one split is a smaller, harder sample).")
    cm_cols = st.columns(2)
    for col, fault in zip(cm_cols, ["valve_condition", "pump_leakage"]):
        levels = sorted(TEST[fault].unique())
        pred = MODELS[fault].predict(TEST[FEATURE_COLS])
        cm = pd.crosstab(pd.Categorical(TEST[fault], levels), pd.Categorical(pred, levels), dropna=False)
        acc = (pred == TEST[fault].values).mean()
        names = {"valve_condition": {100: "100 optimal", 90: "90 slight", 80: "80 degraded", 73: "73 severe"},
                 "pump_leakage": {0: "0 none", 1: "1 weak", 2: "2 severe"}}[fault]
        title = {"valve_condition": "Valve (% opening)", "pump_leakage": "Pump leakage"}[fault]
        ticks = [names.get(l, str(l)) for l in levels]
        hm = go.Figure(go.Heatmap(z=cm.values, x=ticks, y=ticks,
                                  colorscale="Blues", text=cm.values, texttemplate="%{text}", showscale=False))
        hm.update_layout(height=340, title=f"{title}: {acc:.1%} correct",
                         xaxis_type="category", yaxis_type="category",
                         xaxis_title="Predicted", yaxis_title="True", yaxis_autorange="reversed",
                         margin=dict(l=10, r=10, t=40, b=10))
        col.plotly_chart(hm, width="stretch")

    st.markdown("#### Which sensors each model relies on")
    st.caption("Permutation importance on held-out cycles: how much accuracy drops when one feature is shuffled.")
    fi_cols = st.columns(3)
    for col, fault in zip(fi_cols, ["valve_condition", "pump_leakage", "cooler_condition"]):
        imp = pd.Series(IMPORTANCE.get(fault, {})).sort_values().tail(8)
        if imp.empty:
            continue
        fb = go.Figure(go.Bar(x=imp.values, y=[nice_name(f) for f in imp.index], orientation="h",
                              marker_color="#1f4e79"))
        fb.update_layout(height=340, title=FAULTS[fault] + (" (unvalidated)" if fault == "cooler_condition" else ""),
                         margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Accuracy drop")
        col.plotly_chart(fb, width="stretch")

# ===========================================================================
# COMPARE
# ===========================================================================
with tab_compare:
    c1, c2 = st.columns(2)
    cyc_a = c1.number_input("Cycle A", 1, N, cycle_id)
    cyc_b = c2.number_input("Cycle B", 1, N, worst)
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
    l.plotly_chart(cmp_fig, width="stretch")
    r.plotly_chart(radar, width="stretch")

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
        st.plotly_chart(curves, width="stretch")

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
        st.plotly_chart(wf, width="stretch")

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
    st.plotly_chart(ex, width="stretch")
