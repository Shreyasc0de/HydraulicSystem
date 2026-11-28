"""
Analytics charts shared by the main dashboard (dashboard.py, "Analytics" section) and
the analytics dashboard (dashboard1.py). The heatmap, cycle comparison and sensor
explorer come from Alain Areeba Siddiqui's dashboard; the risk breakdown, raw signals
and model charts were added by Shreya Silwal.

Every function takes cycle numbers as shown in the dashboards (from 1); the tools in
agent_tools.py count from 0. Run from the data folder, like the dashboards.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from agent_tools import (assess_risk, TEST_CYCLES, MODELS, SEVERITY_SCORE, FEATURE_COLS,
                         IMPORTANCE, nice_name)

FAULTS = {"cooler_condition": "Cooler", "valve_condition": "Valve",
          "pump_leakage": "Pump", "accumulator_pressure": "Accumulator"}
LEVEL_COLORS = {"HIGH": "#d62728", "MEDIUM": "#ff9f1c", "LOW": "#ffd166", "NONE": "#2ca02c"}
SENSORS = [c for c in FEATURE_COLS if c.endswith("_mean")]
KEY_SENSORS = [c for c in ["PS1_mean", "PS2_mean", "PS3_mean", "PS4_mean", "PS5_mean", "PS6_mean",
                           "EPS1_mean", "FS1_mean", "FS2_mean", "TS1_mean", "TS2_mean", "TS3_mean",
                           "TS4_mean", "VS1_mean", "CE_mean", "CP_mean", "SE_mean"] if c in TEST_CYCLES.columns]
TEST = TEST_CYCLES.reset_index(drop=True)
TEST.index = TEST.index + 1          # cycle numbers shown from 1
N = len(TEST)
M = dict(l=10, r=10, t=40, b=10)


@st.cache_data(show_spinner="Scoring fleet...")
def fleet_severity():
    X = TEST[FEATURE_COLS]
    out = pd.DataFrame(index=TEST.index)
    for fault, model in MODELS.items():
        out[fault] = pd.Series(model.predict(X), index=X.index).map(SEVERITY_SCORE[fault]).fillna(0)
    out["combined"] = out.sum(axis=1)
    return out


@st.cache_data(show_spinner="Assessing risk for every cycle...")
def fleet_risk():
    rows = []
    for c in TEST.index:
        r = assess_risk(int(c) - 1)
        rows.append({"cycle": c, "risk_level": r["risk_level"], "check": r["check"],
                     "cost_at_risk_usd": r["cost_estimate"]["cost_at_risk_usd"]})
    return pd.DataFrame(rows).set_index("cycle")


# ---------------------------------------------------------------------------
# Fleet: pass/fail, risk levels, cost, and the severity heatmap
# ---------------------------------------------------------------------------
def render_risk_row():
    risk = fleet_risk()
    p1, p2, p3 = st.columns([1, 1, 1.4])
    with p1:
        counts = risk["check"].value_counts()
        donut = go.Figure(go.Pie(labels=["FAIL", "PASS"], values=[counts.get("FAIL", 0), counts.get("PASS", 0)],
                                 hole=0.6, marker_colors=["#d62728", "#2ca02c"], sort=False,
                                 textinfo="label+percent"))
        donut.update_layout(height=280, title="Maintenance required?", showlegend=False, margin=M,
                            annotations=[dict(text=f"{N}<br>cycles", showarrow=False, font_size=14)])
        st.plotly_chart(donut, width="stretch")
    with p2:
        lv = risk["risk_level"].value_counts().reindex(["HIGH", "MEDIUM", "LOW", "NONE"]).fillna(0)
        rb = go.Figure(go.Bar(x=lv.index, y=lv.values, marker_color=[LEVEL_COLORS[k] for k in lv.index],
                              text=[int(v) for v in lv.values], textposition="outside"))
        rb.update_layout(height=280, title="Cycles by risk level", margin=M, yaxis=dict(range=[0, lv.max() * 1.2]))
        st.plotly_chart(rb, width="stretch")
    with p3:
        cost = risk["cost_at_risk_usd"]
        cf = go.Figure(go.Scatter(x=cost.index, y=cost.cumsum() / 1e6, mode="lines", line_color="#1f4e79",
                                  fill="tozeroy", hovertemplate="Cycle %{x}<br>$%{y:.2f}M<extra></extra>"))
        cf.update_layout(height=280, title=f"Cumulative downtime cost at risk (assumed rates): "
                                           f"${cost.sum() / 1e6:.1f}M",
                         xaxis_title="Cycle", yaxis_title="$ millions", margin=M)
        st.plotly_chart(cf, width="stretch")


def render_heatmap(cycle, faults=None):
    sev = fleet_severity()
    faults = faults or list(MODELS)
    heat = go.Figure(go.Heatmap(
        z=sev[faults].T.values, y=[FAULTS[f] for f in faults], x=sev.index,
        colorscale=[[0, "#2ca02c"], [0.3, "#ffd166"], [1, "#d62728"]], zmin=0, zmax=100,
        colorbar=dict(title="Severity", thickness=10)))
    heat.add_vline(x=cycle, line_color="#1f4e79", line_width=2)
    heat.update_layout(height=230, title="Severity of every held-out cycle (blue line = selected cycle)",
                       margin=M, xaxis_title="Cycle")
    st.plotly_chart(heat, width="stretch")


# ---------------------------------------------------------------------------
# Raw signals: the 60-second time series behind each cycle
# ---------------------------------------------------------------------------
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


def _conditions(c):
    t = TEST.loc[c]
    return (f"cooler {t['cooler_condition']}, valve {t['valve_condition']}, "
            f"pump {t['pump_leakage']}, accumulator {t['accumulator_pressure']}")


def render_raw(cycle, key="raw"):
    available = [s for s in RAW_SENSORS if os.path.exists(f"{s}.txt")]
    st.caption("Each cycle is 60 seconds of raw sensor readings (pressure and motor power at 100 Hz, "
               "flow at 10 Hz, the rest at 1 Hz). The models use 87 features summarised from these signals.")
    if not available:
        st.info("The raw sensor files (PS1.txt and so on, about 650 MB) are not in the data folder. Download "
                "them from the UCI page into condition+monitoring+of+hydraulic+systems/ to see the signals.")
        return
    healthy = TEST[(TEST["cooler_condition"] == 100) & (TEST["valve_condition"] == 100) & (TEST["pump_leakage"] == 0)]
    ref_default = int(healthy.index[0]) if len(healthy) else 1
    c1, c2 = st.columns([1.3, 1])
    pick = c1.multiselect("Sensors", available, key=f"{key}_sensors",
                          default=[s for s in ["PS1", "TS1", "FS1", "VS1"] if s in available] or available[:2],
                          format_func=lambda s: RAW_SENSORS[s][0])
    ref = c2.number_input("Compare with cycle (default: a healthy one)", 1, N, ref_default, key=f"{key}_ref")
    st.markdown(f"🔴 **Cycle {cycle}** (selected): {_conditions(cycle)}  \n"
                f"🟢 **Cycle {ref}**: {_conditions(ref)}  \n*(true conditions recorded on the rig)*")
    if not pick:
        return
    rows = original_rows()
    fig = make_subplots(rows=len(pick), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[f"{RAW_SENSORS[s][0]} ({RAW_SENSORS[s][1]})" for s in pick])
    for i, s in enumerate(pick, start=1):
        data = raw_signal(s)
        t = np.linspace(0, 60, data.shape[1], endpoint=False)
        fig.add_trace(go.Scatter(x=t, y=data[rows[ref]], name=f"Cycle {ref}",
                                 line=dict(color="#2ca02c", width=1.5), showlegend=(i == 1)), row=i, col=1)
        fig.add_trace(go.Scatter(x=t, y=data[rows[cycle]], name=f"Cycle {cycle} (selected)",
                                 line=dict(color="#d62728", width=1.5), showlegend=(i == 1)), row=i, col=1)
    fig.update_layout(height=max(320, 220 * len(pick)), margin=M, legend=dict(orientation="h", y=1.06))
    fig.update_xaxes(title_text="Seconds into the cycle", row=len(pick), col=1)
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Models: leakage, model choice, confusion matrices, sensor importance
# ---------------------------------------------------------------------------
def render_models():
    if not os.path.exists("model_results.csv"):
        st.info("Run python3 ../model.py once to create model_results.csv for the first two charts.")
    else:
        res = pd.read_csv("model_results.csv").set_index("target")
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
                         xaxis_title="Predicted", yaxis_title="True", yaxis_autorange="reversed", margin=M)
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
                         margin=M, xaxis_title="Accuracy drop")
        col.plotly_chart(fb, width="stretch")


# ---------------------------------------------------------------------------
# Compare two cycles, and explore any two sensors (from Alain's dashboard)
# ---------------------------------------------------------------------------
def render_compare(cycle, key="cmp"):
    sev = fleet_severity()
    worst = int(sev["combined"].idxmax())
    c1, c2 = st.columns(2)
    cyc_a = c1.number_input("Cycle A", 1, N, cycle, key=f"{key}_a")
    cyc_b = c2.number_input("Cycle B", 1, N, worst, key=f"{key}_b")
    faults = list(MODELS)
    x = [FAULTS[f] for f in faults]
    cmp_fig = go.Figure()
    cmp_fig.add_trace(go.Bar(name=f"Cycle {cyc_a}", x=x, y=[sev.loc[cyc_a, f] for f in faults], marker_color="#3b6ea5"))
    cmp_fig.add_trace(go.Bar(name=f"Cycle {cyc_b}", x=x, y=[sev.loc[cyc_b, f] for f in faults], marker_color="#d62728"))
    cmp_fig.update_layout(barmode="group", height=320, title="Severity by fault", yaxis_range=[0, 100], margin=M)
    zs = (TEST[KEY_SENSORS] - TEST[KEY_SENSORS].mean()) / TEST[KEY_SENSORS].std()
    radar = go.Figure()
    labels = [s.replace("_mean", "") for s in KEY_SENSORS]
    for cyc, color in [(cyc_a, "#3b6ea5"), (cyc_b, "#d62728")]:
        radar.add_trace(go.Scatterpolar(r=zs.loc[cyc].values, theta=labels, fill="toself", name=f"Cycle {cyc}",
                                        line_color=color, opacity=0.6))
    radar.update_layout(height=380, title="Sensor profile (z-score vs all held-out cycles)",
                        margin=dict(l=40, r=40, t=50, b=20))
    l, r = st.columns(2)
    l.plotly_chart(cmp_fig, width="stretch")
    r.plotly_chart(radar, width="stretch")


def render_explore(cycle, key="exp"):
    sev = fleet_severity()
    c1, c2, c3 = st.columns(3)
    xs = c1.selectbox("X sensor", SENSORS, key=f"{key}_x",
                      index=SENSORS.index("TS1_mean") if "TS1_mean" in SENSORS else 0)
    ys = c2.selectbox("Y sensor", SENSORS, key=f"{key}_y",
                      index=SENSORS.index("PS2_mean") if "PS2_mean" in SENSORS else 1)
    color_by = c3.selectbox("Colour by", list(MODELS) + ["combined"], key=f"{key}_c",
                            format_func=lambda f: FAULTS.get(f, "Combined severity"))
    cvals = sev[color_by]
    ex = go.Figure(go.Scatter(
        x=TEST[xs], y=TEST[ys], mode="markers",
        marker=dict(size=7, color=cvals, colorscale="RdYlGn_r", colorbar=dict(title="Severity", thickness=10), opacity=0.8),
        customdata=np.stack([TEST.index, cvals], axis=1),
        hovertemplate="Cycle %{customdata[0]}<br>Severity %{customdata[1]:.0f}<extra></extra>"))
    ex.add_trace(go.Scatter(x=[TEST.loc[cycle, xs]], y=[TEST.loc[cycle, ys]], mode="markers",
                            marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=3, color="#1f4e79")),
                            hoverinfo="skip"))
    ex.update_layout(height=500, showlegend=False, xaxis_title=xs, yaxis_title=ys, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(ex, width="stretch")


# ---------------------------------------------------------------------------
# Live data feed (terminal style): ticker, candlesticks per cycle, JSON response
# ---------------------------------------------------------------------------
SAMPLES = {"PS": 6000, "EPS": 6000, "FS": 600}          # readings per 60-second cycle; the rest 60
TICKER = [("PS1", "bar"), ("PS2", "bar"), ("EPS1", "W"), ("FS1", "l/min"), ("TS1", "°C"),
          ("VS1", "mm/s"), ("CE", "%"), ("SE", "%")]
READINGS_PER_CYCLE = sum(next((v for k, v in SAMPLES.items() if s.startswith(k)), 60) for s in RAW_SENSORS)

FEED_CSS = """<style>
.st-key-livefeed {background:#0d1117; border:1px solid #222a35; border-radius:14px; padding:0 0 10px 0;
                  overflow:hidden; gap:0.4rem;}
.st-key-livefeed label, .st-key-livefeed p {color:#9aa4b2 !important;}
.feed-bar {display:flex; align-items:center; gap:8px; padding:12px 18px; border-bottom:1px solid #222a35;
           font-family:ui-monospace,Menlo,monospace; color:#7d8590; font-size:14px;}
.feed-dot {width:12px; height:12px; border-radius:50%; display:inline-block;}
.feed-live {margin-left:auto; color:#3fb950;} .feed-paused {margin-left:auto; color:#d29922;}
.feed-ticker {overflow:hidden; white-space:nowrap; border-bottom:1px solid #222a35; padding:10px 0;
              font-family:ui-monospace,Menlo,monospace; font-size:16px;}
.feed-track {display:inline-block; animation:feedscroll 40s linear infinite;}
@keyframes feedscroll {from {transform:translateX(0);} to {transform:translateX(-50%);}}
.feed-item {margin:0 22px; color:#e6edf3;} .feed-name {color:#7d8590; margin-right:8px;}
.feed-up {color:#3fb950;} .feed-down {color:#f85149;} .feed-flat {color:#7d8590;}
.feed-req {padding:10px 18px; font-family:ui-monospace,Menlo,monospace; color:#e6edf3; font-size:14px;
           border-bottom:1px solid #222a35;}
.feed-req b {color:#3fb950; margin:0 10px;} .feed-req span {color:#7d8590;}
.feed-json {background:#161b22; border:1px solid #2d333b; border-radius:12px; padding:14px 16px;
            font-family:ui-monospace,Menlo,monospace; font-size:13px; line-height:1.55; color:#e6edf3;
            margin:8px 14px 0 0;}
.feed-json-head {display:flex; color:#7d8590; border-bottom:1px solid #2d333b; padding-bottom:8px; margin-bottom:8px;}
.feed-json-head .ok {margin-left:auto; color:#3fb950;} .feed-json-head .bad {margin-left:auto; color:#f85149;}
.jk {color:#a5d6ff;} .js {color:#7ee787;} .jn {color:#79c0ff;} .jb {color:#d2a8ff;}
.feed-foot {padding:6px 18px 0 18px; font-family:ui-monospace,Menlo,monospace; color:#7d8590; font-size:13px;}
.feed-foot b {color:#7ee787; font-weight:normal;} .feed-foot i {color:#e6edf3; font-style:normal; font-size:15px;}
</style>"""


@st.cache_data(show_spinner=False)
def cycle_ohlc(sensor):
    """Open, high, low and close of one sensor within every held-out cycle (like a daily candle).
    From the raw 60-second signal when the raw file is there, otherwise from the features
    (min, max, mean; the open is then the previous cycle's mean)."""
    if os.path.exists(f"{sensor}.txt"):
        data = raw_signal(sensor)[original_rows().values]
        return pd.DataFrame({"open": data[:, 0], "high": data.max(axis=1), "low": data.min(axis=1),
                             "close": data[:, -1]}, index=TEST.index), "raw signal"
    mean = TEST[f"{sensor}_mean"]
    return pd.DataFrame({"open": mean.shift(1).fillna(mean), "high": TEST[f"{sensor}_max"],
                         "low": TEST[f"{sensor}_min"], "close": mean}, index=TEST.index), "features"


def _fmt(v):
    return f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.0f}"


def feed_header(cycle, live):
    """Window bar, scrolling sensor ticker and the stream line. cycle is the dashboard number (from 1)."""
    prev = max(1, cycle - 1)
    items = []
    for s, unit in TICKER:
        col = f"{s}_mean"
        if col not in TEST.columns:
            continue
        v, d = TEST.at[cycle, col], TEST.at[cycle, col] - TEST.at[prev, col]
        cls = "feed-up" if d > 1e-9 else ("feed-down" if d < -1e-9 else "feed-flat")
        items.append(f"<span class='feed-item'><span class='feed-name'>{s}</span>{_fmt(v)} "
                     f"<span class='{cls}'>{d:+.2f}</span></span>")
    track = "".join(items) * 2          # repeated so the scroll loops seamlessly
    state = "<span class='feed-live'>● LIVE</span>" if live else "<span class='feed-paused'>❚❚ PAUSED</span>"
    rig_time = f"{(cycle - 1) // 60:02d}:{(cycle - 1) % 60:02d}:00"
    return (FEED_CSS +
            "<div class='feed-bar'><span class='feed-dot' style='background:#f85149'></span>"
            "<span class='feed-dot' style='background:#d29922'></span>"
            "<span class='feed-dot' style='background:#3fb950'></span>"
            f"&nbsp;&nbsp;hydraulic-rig-01 / sensor feed{state}</div>"
            f"<div class='feed-ticker'><div class='feed-track'>{track}</div></div>"
            f"<div class='feed-req'><span>STREAM</span><b>CYCLE {cycle}</b>"
            f"/rig-01/cycles/{cycle} <span>· rig time {rig_time} · 60 s · 17 sensors · "
            f"{READINGS_PER_CYCLE:,} readings</span></div>")


def candle_chart(sensor, label, cycle, window=60):
    ohlc, source = cycle_ohlc(sensor)
    lo = max(1, cycle - window + 1)
    d = ohlc.loc[lo:cycle]
    fig = go.Figure(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                   increasing=dict(line_color="#3fb950", fillcolor="#3fb950"),
                                   decreasing=dict(line_color="#f85149", fillcolor="#f85149"), name=label))
    last = d.iloc[-1]
    fig.add_trace(go.Scatter(x=[cycle], y=[last["close"]], mode="markers", hoverinfo="skip",
                             marker=dict(size=16, color="rgba(63,185,80,0.25)",
                                         line=dict(width=2, color="#7ee787"))))
    fig.update_layout(height=360, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", showlegend=False,
                      font=dict(family="Menlo, monospace", color="#7d8590"),
                      margin=dict(l=70, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                      xaxis=dict(gridcolor="#161b22", title="Cycle", range=[max(0.5, cycle - window + 0.5), max(window + 0.5, cycle + 1.5)],
                                 tickformat="d"),
                      yaxis=dict(gridcolor="#1c2128", griddash="dot", title=label))
    foot = (f"<div class='feed-foot'><b>{_fmt(d['low'].min())} – {_fmt(d['high'].max())}</b> · "
            f"{len(d)}-cycle range &nbsp;&nbsp; <i>{_fmt(last['close'])}</i> close &nbsp; "
            f"<span>(candles from the {source}: open, high, low and close within each 60-second cycle)</span></div>")
    return fig, foot


def json_panel(payload, ok=True):
    import html
    import json
    import re
    raw = json.dumps(payload, indent=2)
    # keep the innermost objects on one line, so the panel stays compact
    raw = re.sub(r"\{\n\s+([^{}]*?)\n\s+\}", lambda m: "{" + " ".join(x.strip() for x in m.group(1).split("\n")) + "}", raw)
    text = html.escape(raw)
    text = re.sub(r'(&quot;[^&]*?&quot;)(:)', r"<span class='jk'>\1</span>\2", text)
    text = re.sub(r'(: )(&quot;.*?&quot;)', r"\1<span class='js'>\2</span>", text)
    text = re.sub(r'(: )(-?\d[\d.e+-]*)', r"\1<span class='jn'>\2</span>", text)
    text = re.sub(r'(: )(true|false|null)', r"\1<span class='jb'>\2</span>", text)
    lines = [ln.replace("  ", "&nbsp;&nbsp;") for ln in text.split("\n")]   # markdown drops <pre> spacing
    text = "<br>".join(lines)
    status = "<span class='ok'>PASS</span>" if ok else "<span class='bad'>FAIL</span>"
    return (f"<div class='feed-json'><div class='feed-json-head'>MODEL RESPONSE{status}</div>"
            f"<div>{text}</div></div>")


# ---------------------------------------------------------------------------
# Animated live view: the 60-second signals stream in, then the pipeline runs
# (sensors -> features -> models -> risk rules -> agent -> action). Drawn in the
# browser with a canvas, so it moves smoothly without reloading the page.
# ---------------------------------------------------------------------------
LIVE_LANES = [("PS1", "Pressure PS1", "bar", "#58a6ff"), ("FS1", "Flow FS1", "l/min", "#3fb950"),
              ("TS1", "Temperature TS1", "°C", "#f0883e"), ("VS1", "Vibration VS1", "mm/s", "#d2a8ff"),
              ("EPS1", "Motor power EPS1", "W", "#ffa657"), ("CE", "Cooling efficiency CE", "%", "#79c0ff")]


def _downsample(arr, n=240):
    arr = np.asarray(arr, dtype=float)
    if len(arr) <= n:
        return [round(float(v), 4) for v in arr]
    idx = np.linspace(0, len(arr) - 1, n).astype(int)
    return [round(float(v), 4) for v in arr[idx]]


# ---------------------------------------------------------------------------
# Control room: dark KPI cards (health index, pass/fail strip, model output,
# cost), the agent's live tape, then the streaming signal and the pipeline.
# ---------------------------------------------------------------------------
def control_room_html(cycle, duration, live, stages, events, window=60):
    """cycle: dashboard number (from 1). events: list of (time/cycle label, text, color) for the agent tape."""
    import json
    sev = fleet_severity()
    risk = fleet_risk()
    lo = max(1, cycle - window + 1)
    idx = list(range(lo, cycle + 1))
    models = list(MODELS)
    health = [round(100 - float(sev.loc[c, models].mean()), 1) for c in idx]
    levels = [risk.at[c, "risk_level"] for c in idx]
    costs = [int(risk.at[c, "cost_at_risk_usd"]) for c in idx]
    from agent_tools import get_fault_predictions
    preds = get_fault_predictions(cycle - 1)
    rows = []
    for f in ["valve_condition", "pump_leakage", "cooler_condition", "accumulator_pressure"]:
        p = preds[f]
        if p["status"] == "not_available":
            rows.append({"name": FAULTS[f], "sev": 0, "desc": "no model: check manually", "conf": None, "na": True})
        else:
            rows.append({"name": FAULTS[f], "sev": float(p["severity_score"]), "conf": float(p["confidence"]),
                         "desc": p["description"].split(" (")[0] + (" (uncertain)" if p["status"] == "uncertain" else ""),
                         "na": False})
    lanes = []
    if os.path.exists("PS1.txt"):
        orow = original_rows()
        prev = max(1, cycle - 1)
        for s, name, unit, color in LIVE_LANES[:4]:
            if os.path.exists(f"{s}.txt"):
                data = raw_signal(s)
                lanes.append({"name": name, "unit": unit, "color": color,
                              "cur": _downsample(data[orow[cycle]]), "prev": _downsample(data[orow[prev]])})
    import html as _html
    # alert subjects can be written by the language model, so all text is escaped before display
    stages = [(_html.escape(str(t)), _html.escape(str(d)), c) for t, d, c in stages]
    events = [(_html.escape(str(t)), _html.escape(str(d)), c) for t, d, c in events]
    payload = {"cycle": int(cycle), "first": int(lo), "health": health, "levels": levels, "costs": costs,
               "rows": rows, "level": risk.at[cycle, "risk_level"], "check": risk.at[cycle, "check"],
               "lanes": lanes, "stages": stages, "events": events,
               "duration": max(2.0, float(duration)), "live": bool(live)}
    return CONTROL_ROOM_TEMPLATE.replace("__DATA__", json.dumps(payload))


CONTROL_ROOM_TEMPLATE = r"""
<div id="cr">
<style>
#cr {font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:#e6edf3;}
#cr * {box-sizing:border-box;}
#cr .grid {display:grid; grid-template-columns:1.25fr 1fr 1.15fr 1fr; gap:12px;}
#cr .card {background:radial-gradient(120% 90% at 0% 0%, #161b2e 0%, #0d1117 60%); border:1px solid #222a35;
           border-radius:16px; padding:14px 16px 10px 16px; position:relative; overflow:hidden; min-height:228px;}
#cr .lbl {font-size:11px; letter-spacing:.14em; color:#7d8590; display:flex; align-items:center;}
#cr .lbl .r {margin-left:auto;}
#cr .big {font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif; font-size:40px; font-weight:700;
          margin:6px 0 2px 0; letter-spacing:-.02em;}
#cr .pill {display:inline-block; font-size:11px; padding:2px 9px; border-radius:20px; border:1px solid; margin-left:8px;
           vertical-align:middle;}
#cr .sub {font-size:11.5px; color:#7d8590;}
#cr canvas {display:block; width:100%;}
#cr .live {color:#3fb950;} #cr .live::before {content:"● ";} #cr .paused {color:#d29922;}
#cr .row {display:grid; grid-template-columns:86px 1fr 46px; align-items:center; gap:8px; margin:9px 0 2px 0; font-size:12px;}
#cr .track {height:9px; background:#21262d; border-radius:6px; overflow:hidden;}
#cr .fill {height:100%; width:0; border-radius:6px; transition:width 1.1s cubic-bezier(.2,.8,.2,1);}
#cr .desc {font-size:10.5px; color:#7d8590; margin:0 0 0 94px;}
#cr .tape {margin-top:12px; background:#0d1117; border:1px solid #222a35; border-radius:14px; overflow:hidden;}
#cr .tapein {white-space:nowrap; padding:11px 0; font-size:13px;}
#cr .tapetrack {display:inline-block; animation:tape 45s linear infinite;}
@keyframes tape {from {transform:translateX(0);} to {transform:translateX(-50%);}}
#cr .ev {margin:0 26px;} #cr .ev i {font-style:normal; color:#7d8590; margin-right:8px;}
#cr .sig {margin-top:12px; background:#0d1117; border:1px solid #222a35; border-radius:16px; padding:14px 16px 12px 16px;}
#cr .top {display:flex; align-items:center; color:#7d8590; font-size:12px; margin-bottom:6px; letter-spacing:.06em;}
#cr .top b {color:#e6edf3; font-weight:normal;} #cr .clock {margin-left:auto; color:#3fb950;}
#cr .bar {height:3px; background:#21262d; border-radius:2px; margin:6px 0 14px 0; overflow:hidden;}
#cr .bar div {height:100%; width:0; background:linear-gradient(90deg,#238636,#3fb950);}
#cr .pipe {display:flex; align-items:stretch;}
#cr .node {flex:1; min-width:0; border:1px solid #30363d; border-radius:10px; padding:8px 10px; background:#161b22;
           opacity:.3; transition:all .35s ease;}
#cr .node.on {opacity:1; box-shadow:0 0 0 1px var(--c), 0 0 18px -4px var(--c);}
#cr .node.busy {opacity:1; animation:pulse 1s ease-in-out infinite;}
@keyframes pulse {0%,100% {box-shadow:0 0 0 1px var(--c), 0 0 4px -2px var(--c);} 50% {box-shadow:0 0 0 1px var(--c), 0 0 22px -2px var(--c);}}
#cr .node h4 {margin:0 0 4px 0; font-size:10.5px; letter-spacing:.08em; color:var(--c); font-weight:600;}
#cr .node p {margin:0; font-size:11px; line-height:1.4; color:#c9d1d9; word-wrap:break-word;}
#cr .link {width:24px; align-self:center; height:2px; background:#30363d; position:relative;}
#cr .link.on {background:#3fb950;}
#cr .link.on::after {content:""; position:absolute; top:-3px; left:0; width:8px; height:8px; border-radius:50%;
                     background:#7ee787; box-shadow:0 0 8px #7ee787; animation:flow .6s linear infinite;}
@keyframes flow {from {left:-4px;} to {left:20px;}}
</style>

<div class="grid">
  <div class="card"><div class="lbl">RIG HEALTH INDEX · LAST HOUR<span class="r" id="st"></span></div>
    <div class="big"><span id="hv">0</span><span style="font-size:20px;color:#7d8590">/100</span><span class="pill" id="hd"></span></div>
    <canvas id="c1" height="120"></canvas>
    <div class="sub">100 = every fault healthy · <span id="hrange"></span></div></div>
  <div class="card"><div class="lbl">MAINTENANCE CHECK<span class="r" id="lvl"></span></div>
    <div class="big" id="chk">-</div>
    <canvas id="c2" height="110"></canvas>
    <div class="sub" id="failn"></div></div>
  <div class="card"><div class="lbl">MODEL OUTPUT · CYCLE <span id="cy1" style="margin-left:6px"></span><span class="r">CONF.</span></div>
    <div id="rows"></div></div>
  <div class="card"><div class="lbl">COST AT RISK · LAST HOUR<span class="r">EST.</span></div>
    <div class="big" id="cost">$0</div>
    <canvas id="c4" height="120"></canvas>
    <div class="sub" id="costsub"></div></div>
</div>

<div class="tape"><div class="tapein"><div class="tapetrack" id="tape"></div></div></div>

<div class="sig">
  <div class="top"><span>▶ <b>LIVE SIGNAL</b> · CYCLE <b id="cy2"></b> STREAMING FROM THE RIG · PREVIOUS CYCLE IN GREY</span><span class="clock" id="clk"></span></div>
  <canvas id="cv"></canvas>
  <div class="bar"><div id="prog"></div></div>
  <div class="top"><span>⚙ <b>PIPELINE</b> · WHAT RUNS ON EVERY CYCLE</span></div>
  <div class="pipe" id="pipe"></div>
</div>
</div>

<script>
const D = __DATA__;
const LC = {HIGH:"#f85149", MEDIUM:"#f0883e", LOW:"#d29922", NONE:"#3fb950"};
const $ = id => document.getElementById(id);
$("cy1").textContent = D.cycle; $("cy2").textContent = D.cycle;
$("st").innerHTML = D.live ? "<span class='live'>LIVE</span>" : "<span class='paused'>❚❚ PAUSED</span>";

function setup(cv) { const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.height;
  cv.width = w * dpr; cv.height = h * dpr; cv.style.height = h + "px"; const c = cv.getContext("2d"); c.scale(dpr, dpr);
  return [c, w, h]; }
const ease = t => 1 - Math.pow(1 - t, 3);

// --- card 1: health index area chart
const H = D.health, n = H.length, cur = H[n - 1], prev = n > 1 ? H[n - 2] : cur, dlt = cur - prev;
$("hd").textContent = (dlt >= 0 ? "+" : "") + dlt.toFixed(1);
$("hd").style.color = dlt >= 0 ? "#3fb950" : "#f85149"; $("hd").style.borderColor = dlt >= 0 ? "#238636" : "#da3633";
$("hrange").textContent = "range " + Math.min(...H).toFixed(0) + " – " + Math.max(...H).toFixed(0);
const [x1, w1, h1] = setup($("c1"));
function drawHealth(t) {
  x1.clearRect(0, 0, w1, h1);
  const px = i => 4 + (w1 - 12) * (n === 1 ? 1 : i / (n - 1)), py = v => 8 + (h1 - 16) * (1 - v / 100);
  [25, 50, 75].forEach(g => { x1.strokeStyle = "#1c2128"; x1.setLineDash([2, 4]); x1.beginPath();
    x1.moveTo(0, py(g)); x1.lineTo(w1, py(g)); x1.stroke(); }); x1.setLineDash([]);
  const m = Math.max(1, Math.floor(ease(t) * (n - 1)));
  const grad = x1.createLinearGradient(0, 0, 0, h1); grad.addColorStop(0, "rgba(163,113,247,0.45)"); grad.addColorStop(1, "rgba(163,113,247,0)");
  x1.beginPath(); x1.moveTo(px(0), h1); for (let i = 0; i <= m; i++) x1.lineTo(px(i), py(H[i])); x1.lineTo(px(m), h1); x1.closePath();
  x1.fillStyle = grad; x1.fill();
  x1.beginPath(); for (let i = 0; i <= m; i++) i ? x1.lineTo(px(i), py(H[i])) : x1.moveTo(px(i), py(H[i]));
  x1.strokeStyle = "#a371f7"; x1.lineWidth = 2.2; x1.shadowColor = "#a371f7"; x1.shadowBlur = 8; x1.stroke(); x1.shadowBlur = 0;
  D.levels.forEach((lv, i) => { if (i <= m && (lv === "HIGH")) { x1.fillStyle = "rgba(248,81,73,0.85)"; x1.fillRect(px(i) - 1, h1 - 4, 2, 4); } });
  const hx = px(m), hy = py(H[m]); x1.fillStyle = "#d2a8ff"; x1.beginPath(); x1.arc(hx, hy, 4, 0, 7); x1.fill();
  x1.fillStyle = "rgba(210,168,255,0.18)"; x1.beginPath(); x1.arc(hx, hy, 10 + 3 * Math.sin(performance.now() / 250), 0, 7); x1.fill();
  $("hv").textContent = (H[m]).toFixed(0);
}

// --- card 2: pass/fail check and risk strip
$("chk").textContent = D.check; $("chk").style.color = D.check === "FAIL" ? "#f85149" : "#3fb950";
$("lvl").innerHTML = "<span style='color:" + LC[D.level] + "'>● " + D.level + " RISK</span>";
const fails = D.levels.filter(l => l === "HIGH" || l === "MEDIUM").length;
$("failn").textContent = fails + " of " + n + " cycles needed maintenance (cycles " + D.first + "–" + D.cycle + ")";
const [x2, w2, h2] = setup($("c2"));
const HT = {HIGH:1, MEDIUM:.72, LOW:.45, NONE:.22};
function drawStrip(t) {
  x2.clearRect(0, 0, w2, h2); const bw = (w2 - 4) / Math.max(n, 30);
  D.levels.forEach((lv, i) => { const k = Math.min(1, Math.max(0, ease(t) * n - i));
    const bh = (h2 - 8) * HT[lv] * k; x2.fillStyle = LC[lv]; x2.globalAlpha = i === n - 1 ? 1 : 0.75;
    x2.fillRect(2 + i * bw + 1, h2 - bh, Math.max(1, bw - 2), bh); });
  x2.globalAlpha = 1;
}

// --- card 3: model output bars
const rowsEl = $("rows");
D.rows.forEach((r, i) => {
  const col = r.na ? "#484f58" : (r.sev >= 70 ? "#f85149" : (r.sev >= 30 ? "#f0883e" : "#3fb950"));
  rowsEl.insertAdjacentHTML("beforeend",
    "<div class='row'><span>" + r.name + "</span><div class='track'><div class='fill' id='f" + i + "' style='background:" + col +
    ";box-shadow:0 0 10px " + col + "'></div></div><span style='text-align:right;color:" + (r.conf !== null && r.conf < .6 ? "#d29922" : "#c9d1d9") + "'>" +
    (r.conf === null ? "–" : Math.round(r.conf * 100) + "%") + "</span></div><div class='desc'>" + r.desc + "</div>");
});
setTimeout(() => D.rows.forEach((r, i) => { $("f" + i).style.width = (r.na ? 100 : Math.max(3, r.sev)) + "%";
  if (r.na) $("f" + i).style.background = "repeating-linear-gradient(45deg,#30363d 0 6px,#21262d 6px 12px)"; }), 60);

// --- card 4: cost bars and cumulative line
const C = D.costs, total = C.reduce((a, b) => a + b, 0), maxc = Math.max(1, ...C);
$("costsub").textContent = "this cycle $" + C[n - 1].toLocaleString() + " · bars per cycle, line = running total";
const [x4, w4, h4] = setup($("c4"));
function drawCost(t) {
  x4.clearRect(0, 0, w4, h4); const bw = (w4 - 4) / Math.max(n, 30); let run = 0; const pts = [];
  C.forEach((c, i) => { const k = Math.min(1, Math.max(0, ease(t) * n - i)); const bh = (h4 - 14) * 0.55 * c / maxc * k;
    const g = x4.createLinearGradient(0, h4 - bh, 0, h4); g.addColorStop(0, "rgba(88,166,255,0.9)"); g.addColorStop(1, "rgba(88,166,255,0.15)");
    x4.fillStyle = g; x4.fillRect(2 + i * bw + 1, h4 - bh, Math.max(1, bw - 2), bh);
    run += c * k; pts.push([2 + i * bw + bw / 2, run]); });
  x4.beginPath(); pts.forEach((p, i) => { const y = 8 + (h4 - 16) * (1 - p[1] / Math.max(1, total));
    i ? x4.lineTo(p[0], y) : x4.moveTo(p[0], y); });
  x4.strokeStyle = "#79c0ff"; x4.lineWidth = 2; x4.shadowColor = "#58a6ff"; x4.shadowBlur = 8; x4.stroke(); x4.shadowBlur = 0;
  const shown = Math.round(total * ease(t)); $("cost").textContent = "$" + (shown >= 1e6 ? (shown / 1e6).toFixed(2) + "M" : Math.round(shown / 1000) + "K");
}

// --- agent tape
const evs = D.events.length ? D.events : [["", "Agent idle: no new risk level yet", "#7d8590"]];
$("tape").innerHTML = evs.concat(evs).map(e => "<span class='ev'><i>" + e[0] + "</i><span style='color:" + e[2] + "'>" + e[1] + "</span></span>").join("");

// --- live signal lanes
const cv = $("cv"); let x5 = null, W5 = 0, H5 = 0; const laneH = 58;
if (D.lanes.length) { cv.height = D.lanes.length * laneH; [x5, W5, H5] = setup(cv); }
else cv.outerHTML = "<div style='color:#7d8590;font-size:12px;padding:14px 0'>Raw sensor files not found, so the 60-second signals cannot be streamed. The pipeline still runs.</div>";
const LABEL = 150, PAD = 6;
function drawLanes(frac) {
  x5.clearRect(0, 0, W5, H5);
  D.lanes.forEach((ln, k) => {
    const y0 = k * laneH, all = ln.cur.concat(ln.prev); let lo = Math.min(...all), hi = Math.max(...all);
    if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
    const px = i => LABEL + (W5 - LABEL - 72) * i / (ln.cur.length - 1), py = v => y0 + PAD + (laneH - 2 * PAD) * (1 - (v - lo) / (hi - lo));
    x5.strokeStyle = "#161b22"; x5.beginPath(); x5.moveTo(LABEL, y0 + laneH - .5); x5.lineTo(W5, y0 + laneH - .5); x5.stroke();
    x5.strokeStyle = "rgba(139,148,158,0.3)"; x5.lineWidth = 1.2; x5.beginPath();
    ln.prev.forEach((v, i) => i ? x5.lineTo(px(i), py(v)) : x5.moveTo(px(i), py(v))); x5.stroke();
    const m = Math.max(1, Math.floor(frac * (ln.cur.length - 1)));
    x5.strokeStyle = ln.color; x5.lineWidth = 2; x5.shadowColor = ln.color; x5.shadowBlur = 7; x5.beginPath();
    for (let i = 0; i <= m; i++) i ? x5.lineTo(px(i), py(ln.cur[i])) : x5.moveTo(px(i), py(ln.cur[i])); x5.stroke(); x5.shadowBlur = 0;
    const hx = px(m), hy = py(ln.cur[m]); x5.fillStyle = ln.color; x5.beginPath(); x5.arc(hx, hy, 4, 0, 7); x5.fill();
    x5.fillStyle = "rgba(255,255,255,0.14)"; x5.beginPath(); x5.arc(hx, hy, 9, 0, 7); x5.fill();
    x5.fillStyle = "#7d8590"; x5.font = "11px Menlo, monospace"; x5.fillText(ln.name, 0, y0 + 20);
    const v = ln.cur[m]; x5.fillStyle = "#e6edf3"; x5.font = "15px Menlo, monospace";
    x5.fillText((Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(2)) + " " + ln.unit, 0, y0 + 40);
    const d = ln.cur[m] - ln.prev[m]; x5.font = "12px Menlo, monospace"; x5.fillStyle = d >= 0 ? "#3fb950" : "#f85149";
    x5.fillText((d >= 0 ? "▲ " : "▼ ") + Math.abs(d).toFixed(2), W5 - 66, y0 + 34);
  });
}

// --- pipeline
const pipe = $("pipe");
D.stages.forEach((s, i) => {
  if (i) pipe.insertAdjacentHTML("beforeend", "<div class='link' id='l" + i + "'></div>");
  pipe.insertAdjacentHTML("beforeend", "<div class='node' id='n" + i + "' style='--c:" + s[2] + "'><h4>" + s[0] + "</h4><p>" + s[1] + "</p></div>");
});
function setStages(frac) {
  const k = D.stages.length, cut = 0.7;
  D.stages.forEach((s, i) => { let st;
    if (i === 0) st = frac < cut ? "busy" : "on";
    else { const a = cut + (1 - cut) * (i - 1) / (k - 1), b = cut + (1 - cut) * i / (k - 1); st = frac >= b ? "on" : (frac >= a ? "busy" : ""); }
    $("n" + i).className = "node " + st; const l = $("l" + i); if (l) l.className = "link " + (st ? "on" : ""); });
}

const t0 = performance.now(), dur = D.live ? D.duration * 950 : 1;
function frame(now) {
  const intro = Math.min(1, (now - t0) / 1100), frac = Math.min(1, (now - t0) / dur);
  drawHealth(intro); drawStrip(intro); drawCost(intro);
  if (x5) drawLanes(Math.min(1, frac / 0.7));
  setStages(frac); $("prog").style.width = (frac * 100) + "%";
  $("clk").textContent = D.live ? "t = " + (Math.min(1, frac / 0.7) * 60).toFixed(1) + " s / 60 s" : "paused · full cycle shown";
  requestAnimationFrame(frame);    // keeps the glow on the health line pulsing
}
requestAnimationFrame(frame);
</script>
"""


# ---------------------------------------------------------------------------
# Charts that replace text readouts: model confidence, what-if comparisons,
# experiment results and a cycle's sensor context
# ---------------------------------------------------------------------------
DARK = dict(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font=dict(family="Menlo, monospace", color="#7d8590"))


def confidence_chart(preds, risk):
    from agent_tools import CONFIDENCE_THRESHOLD
    order = [("cooler_condition", "Cooler"), ("pump_leakage", "Pump"), ("valve_condition", "Valve")]
    conf, colors, text = [], [], []
    for f, _ in order:
        p = preds[f]
        conf.append(p["confidence"] * 100)
        if p["status"] == "uncertain":
            colors.append("#d29922")
        else:
            colors.append("#f85149" if p["severity_score"] >= 70 else ("#f0883e" if p["severity_score"] >= 30 else "#3fb950"))
        text.append(p["description"].split(" (")[0] + ("  · uncertain" if p["status"] == "uncertain" else ""))
    fig = go.Figure(go.Bar(x=conf, y=[n for _, n in order], orientation="h", marker_color=colors,
                           text=[f"{c:.0f}%  {t}" for c, t in zip(conf, text)], textposition="inside",
                           insidetextanchor="start", textfont=dict(color="#0d1117", size=12)))
    fig.add_vline(x=CONFIDENCE_THRESHOLD * 100, line_dash="dash", line_color="#e6edf3", line_width=1,
                  annotation_text=f"{CONFIDENCE_THRESHOLD:.0%} threshold", annotation_font_color="#e6edf3",
                  annotation_position="top")
    lc = {"HIGH": "#f85149", "MEDIUM": "#f0883e", "LOW": "#d29922", "NONE": "#3fb950"}
    fig.update_layout(**DARK, height=360, margin=dict(l=70, r=10, t=56, b=30), showlegend=False,
                      title=dict(text=f"MODEL CONFIDENCE · <span style='color:{lc[risk['risk_level']]}'>"
                                      f"{risk['risk_level']} RISK → {risk['check']}</span>", font=dict(size=13)),
                      xaxis=dict(range=[0, 100], ticksuffix="%", gridcolor="#1c2128"),
                      yaxis=dict(tickfont=dict(color="#e6edf3", size=13), automargin=True))
    fig.add_annotation(text="Accumulator: no model, check manually", x=0, y=-0.13, xref="paper", yref="paper",
                       showarrow=False, xanchor="left", font=dict(size=11, color="#7d8590"))
    return fig


def whatif_feature_chart(base_vals, vals, key_feats, changed, limit=16):
    feats = list(key_feats) + [f for f in changed if f not in key_feats]
    feats = feats[:limit]
    mu, sd = TEST[feats].mean(), TEST[feats].std().replace(0, 1)
    zb = [(float(base_vals[f]) - mu[f]) / sd[f] for f in feats]
    ze = [(float(vals[f]) - mu[f]) / sd[f] for f in feats]
    names = [nice_name(f) for f in feats]
    fig = go.Figure()
    fig.add_vrect(x0=-2, x1=2, fillcolor="rgba(44,160,44,0.07)", line_width=0)
    for y, a, b in zip(names, zb, ze):
        fig.add_trace(go.Scatter(x=[a, b], y=[y, y], mode="lines", line=dict(color="#c9ced6", width=2),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=zb, y=names, mode="markers", name="Start",
                             marker=dict(size=9, color="#9aa7b4")))
    fig.add_trace(go.Scatter(x=ze, y=names, mode="markers", name="Edited",
                             marker=dict(size=11, color=["#d62728" if abs(z) > 2 else "#1f77b4" for z in ze],
                                         line=dict(width=1, color="white"))))
    fig.update_layout(height=60 + 26 * len(feats), margin=dict(l=10, r=10, t=50, b=30),
                      title="Feature values vs all held-out cycles (z-score; green band = typical)",
                      xaxis_title="Standard deviations from the average cycle",
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right"), yaxis=dict(autorange="reversed"))
    return fig


def whatif_probability_chart(base_vals, vals):
    from agent_tools import FAULT_DESCRIPTIONS
    faults = [("valve_condition", "Valve"), ("pump_leakage", "Pump leakage"), ("cooler_condition", "Cooler")]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[n for _, n in faults], horizontal_spacing=0.08)
    Xb = pd.DataFrame([base_vals])[FEATURE_COLS]
    Xe = pd.DataFrame([vals])[FEATURE_COLS]
    for i, (f, _) in enumerate(faults, start=1):
        m = MODELS[f]
        labels = [FAULT_DESCRIPTIONS[f].get(int(c), str(c)).split(" (")[0] for c in m.classes_]
        pb, pe = m.predict_proba(Xb)[0], m.predict_proba(Xe)[0]
        fig.add_trace(go.Bar(x=labels, y=pb, name="Start", marker_color="#c9ced6", showlegend=(i == 1)), row=1, col=i)
        fig.add_trace(go.Bar(x=labels, y=pe, name="Edited", marker_color="#1f77b4", showlegend=(i == 1),
                             text=[f"{v:.0%}" for v in pe], textposition="outside"), row=1, col=i)
        fig.update_yaxes(range=[0, 1.15], tickformat=".0%", row=1, col=i, showticklabels=(i == 1))
    fig.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=70, b=10),
                      title="How the predicted probabilities shift", legend=dict(orientation="h", y=1.2, x=0, xanchor="left"))
    fig.update_xaxes(tickangle=-30, tickfont=dict(size=10))
    return fig


def experiment_charts(exps, results):
    """Grouped accuracy bars (our models vs every model experiment vs guessing) and, if the
    clustering experiment has run, its adjusted Rand index per fault."""
    import experiments_runner as er
    faults = ["valve_condition", "pump_leakage"]
    names = [er.TARGET_NAMES[t] for t in faults]
    cmp_fig = go.Figure()
    cmp_fig.add_trace(go.Bar(name="Our models", x=names, y=[er.BASELINE[t]["accuracy"] for t in faults],
                             marker_color="#1f4e79", text=[f"{er.BASELINE[t]['accuracy']:.1%}" for t in faults],
                             textposition="outside"))
    palette = ["#ff9f1c", "#9aa7b4", "#2ca02c", "#d62728", "#9467bd"]
    k = 0
    ari_fig = None
    for ex in exps:
        res = results.get(ex["name"]) or {}
        table = pd.DataFrame(res.get("table") or [])
        if table.empty or res.get("error"):
            continue
        if {"fault", "accuracy"} <= set(table.columns):
            acc = table.set_index("fault")["accuracy"]
            ys = [float(acc.get(n, np.nan)) for n in names]
            cmp_fig.add_trace(go.Bar(name=ex["title"], x=names, y=ys, marker_color=palette[k % len(palette)],
                                     text=[f"{v:.1%}" for v in ys], textposition="outside"))
            k += 1
        elif {"fault", "adjusted_rand_index"} <= set(table.columns):
            t = table.sort_values("adjusted_rand_index")
            ari_fig = go.Figure(go.Bar(x=t["adjusted_rand_index"], y=t["fault"], orientation="h",
                                       marker_color=["#2ca02c" if v > 0.3 else "#9aa7b4" for v in t["adjusted_rand_index"]],
                                       text=[f"{v:.2f}" for v in t["adjusted_rand_index"]], textposition="outside"))
            ari_fig.update_layout(height=340, margin=dict(l=10, r=30, t=50, b=30),
                                  title=f"{ex['title']}: match with each fault (adjusted Rand index)",
                                  xaxis=dict(range=[0, 1], title="0 = random grouping, 1 = perfect match"))
    if os.path.exists("model_results.csv"):
        res = pd.read_csv("model_results.csv").set_index("target")
        cmp_fig.add_trace(go.Scatter(name="Always guess the most common level", x=names,
                                     y=[res.at[t, "majority_baseline"] for t in faults], mode="markers",
                                     marker=dict(symbol="line-ew-open", size=46, line_width=3, color="#d62728")))
    cmp_fig.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=50, b=10),
                          title="Accuracy on unseen runs: our models vs the experiments",
                          yaxis=dict(range=[0, 1.12], tickformat=".0%"), legend=dict(orientation="h", y=-0.12))
    return cmp_fig, ari_fig


def _ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


CONTEXT_SENSORS = ["PS1_mean", "PS2_mean", "EPS1_mean", "FS1_mean", "TS1_mean", "VS1_mean", "CE_mean", "SE_mean"]


def sensor_context_chart(cycle):
    feats = [f for f in CONTEXT_SENSORS if f in TEST.columns]
    vals = TEST.loc[cycle, feats]
    z = (vals - TEST[feats].mean()) / TEST[feats].std().replace(0, 1)
    pct = [(TEST[f] <= vals[f]).mean() * 100 for f in feats]
    names = [nice_name(f) for f in feats]
    colors = ["#d62728" if abs(v) > 2 else ("#ff9f1c" if abs(v) > 1 else "#1f77b4") for v in z]
    fig = go.Figure()
    fig.add_vrect(x0=-1, x1=1, fillcolor="rgba(44,160,44,0.08)", line_width=0)
    for n, v, c in zip(names, z, colors):
        fig.add_trace(go.Scatter(x=[0, v], y=[n, n], mode="lines", line=dict(color=c, width=3),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=z, y=names, mode="markers+text", marker=dict(size=13, color=colors),
                             text=[f"{_ordinal(round(p))} percentile" for p in pct],
                             textposition=["middle right" if v >= 0 else "middle left" for v in z],
                             hovertemplate="%{y}: z = %{x:.2f}<extra></extra>", showlegend=False))
    lim = max(3, float(np.abs(z).max()) + 1.2)
    fig.add_vline(x=0, line_color="#888")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=30),
                      title=f"Cycle {cycle} vs all {N} held-out cycles: where each key sensor sits "
                            "(green band = within 1 standard deviation)",
                      xaxis=dict(range=[-lim, lim], title="Standard deviations from the average cycle"),
                      yaxis=dict(autorange="reversed"))
    return fig
