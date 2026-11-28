"""
A graphic for every agent answer, used by the dashboard's chatbot and the agent app.

The chart is chosen from the question (and the tools the agent called) and drawn from the
models and tools, never from the language model's text, so its numbers are always real:

    a cycle or new row      -> model confidence per fault + the sensors behind the main prediction
    what to fix first       -> the most urgent cycles (or new rows) ranked by risk and cost
    how far to trust        -> each model's accuracy on unseen runs vs always guessing
    experiments             -> our models vs the experiment files
    uploaded data (group)   -> risk breakdown of the new rows + the most urgent ones
    anything else           -> the fleet's risk breakdown

Backgrounds are transparent so the charts suit a dark or a light page.
"""
import os
import re

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import agent_tools
from agent_tools import TEST_CYCLES, MODELS, RELIABILITY, CONFIDENCE_THRESHOLD

N = len(TEST_CYCLES)
LEVEL_COLOR = {"HIGH": "#f85149", "MEDIUM": "#f0883e", "LOW": "#d29922", "NONE": "#3fb950"}
SHORT = {"valve_condition": "Valve", "pump_leakage": "Pump", "cooler_condition": "Cooler",
         "accumulator_pressure": "Accumulator"}
_FLEET = {}


def _style(fig, height, title):
    fig.update_layout(height=height, title=dict(text=title, font=dict(size=13)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#8b949e", size=11), margin=dict(l=8, r=8, t=44, b=8),
                      showlegend=False)
    fig.update_xaxes(gridcolor="rgba(139,148,158,0.18)", zerolinecolor="rgba(139,148,158,0.3)")
    fig.update_yaxes(gridcolor="rgba(139,148,158,0.18)", zerolinecolor="rgba(139,148,158,0.3)")
    return fig


def _fleet():
    """Risk level and cost of every held-out cycle (computed once)."""
    if "df" not in _FLEET:
        rows = []
        for i in range(N):
            r = agent_tools.assess_risk(i)
            p = agent_tools.get_fault_predictions(i)
            rows.append({"cycle": i + 1, "risk": r["risk_level"], "check": r["check"],
                         "cost": r["cost_estimate"]["cost_at_risk_usd"],
                         "severity": sum(p[f]["severity_score"] for f in MODELS)})
        _FLEET["df"] = pd.DataFrame(rows)
    return _FLEET["df"]


# ---------------------------------------------------------------------------
# Choosing the chart
# ---------------------------------------------------------------------------
def pick(question, live_cycle=None, trace=None):
    """(mode, cycle_id) for a question as the user typed it. cycle_id counts from 0;
    new rows come after the held-out cycles, as in agent_tools."""
    q = question.lower()
    m = re.search(r"\bnew row\s+(\d+)", q)
    if m and 1 <= int(m.group(1)) <= len(agent_tools.NEW_ROWS):
        return "cycle", N + int(m.group(1)) - 1
    m = re.search(r"(?<!_)\bcycle\s+(\d+)", q)
    if m and 1 <= int(m.group(1)) <= N:
        return "cycle", int(m.group(1)) - 1
    if live_cycle is not None and re.search(r"\b(this|current|live|latest) cycle\b|\bright now\b", q):
        return "cycle", live_cycle
    if re.search(r"latest alert|last alert|just (got|raised|sent)", q):
        alerts = agent_tools.read_notifications(1)
        if alerts:
            return "cycle", alerts[0]["cycle_id"]
    new_data = re.search(r"new rows|uploaded|synthetic|my data|the file|new data", q) \
        and not agent_tools.NEW_ROWS.empty
    if re.search(r"fix first|most urgent|urgent|priorit|worst|rank|which .* first", q):
        return ("new_rows" if new_data else "ranking"), None
    if new_data:
        return "new_rows", None
    if re.search(r"experiment|decision tree|k-?means|cluster|other model|beat our", q):
        return "experiments", None
    if re.search(r"trust|reliab|accura|how good|validated|leakage", q):
        return "reliability", None
    for t in reversed(trace or []):          # the agent looked at one cycle: show that one
        cid = t.get("args", {}).get("cycle_id")
        if isinstance(cid, int) and 0 <= cid < N + len(agent_tools.NEW_ROWS):
            return "cycle", cid
    return "fleet", None


def chart(mode, cycle_id=None):
    """The figure for a mode from pick(); None if nothing sensible to draw."""
    try:
        if mode == "cycle" and cycle_id is not None:
            return evidence_chart(cycle_id)
        if mode == "ranking":
            return ranking_chart()
        if mode == "new_rows":
            return new_rows_chart()
        if mode == "experiments":
            return experiments_chart()
        if mode == "reliability":
            return reliability_chart()
        if mode == "fleet":
            return fleet_chart()
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# The charts
# ---------------------------------------------------------------------------
def evidence_chart(cycle_id):
    preds = agent_tools.get_fault_predictions(cycle_id)
    if "error" in preds:
        return None
    risk = agent_tools.assess_risk(cycle_id)
    expl = agent_tools.explain_cycle(cycle_id, top_n=4)["faults"]
    faults = ["valve_condition", "pump_leakage", "cooler_condition"]
    conf = [preds[f]["confidence"] * 100 for f in faults]
    color = ["#d29922" if preds[f]["status"] == "uncertain" else
             ("#3fb950" if preds[f]["severity_score"] == 0 else
              "#f0883e" if preds[f]["severity_score"] < 70 else "#f85149") for f in faults]
    label = [preds[f]["description"].split(" (")[0] for f in faults]
    focus = max(faults, key=lambda f: (preds[f]["severity_score"], f != "cooler_condition"))
    drivers = [d for d in expl[focus]["drivers"] if d["effect"] > 0.001][:3] or expl[focus]["drivers"][:3]
    drivers = drivers[::-1]
    name = agent_tools.cycle_label(cycle_id).capitalize()
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2, row_heights=[0.5, 0.5],
                        subplot_titles=["Model confidence (colour = severity)",
                                        f"Why {SHORT[focus].lower()}: this cycle vs healthy"])
    fig.add_trace(go.Bar(x=conf, y=[SHORT[f] for f in faults], orientation="h", marker_color=color,
                         text=[f"{c:.0f}% {t}" for c, t in zip(conf, label)], textposition="inside",
                         insidetextanchor="start", textfont=dict(color="#0d1117", size=11)), row=1, col=1)
    fig.add_vline(x=CONFIDENCE_THRESHOLD * 100, line_dash="dash", line_color="#8b949e", row=1, col=1)
    fig.add_trace(go.Bar(x=[d["effect"] * 100 for d in drivers],
                         y=[d["name"].replace(" pressure", "").replace(" efficiency", " eff.") for d in drivers],
                         orientation="h", marker_color="#58a6ff",
                         text=[f"{d['value']:.4g} vs {d['healthy_value']:.4g}" for d in drivers],
                         textposition="auto", textfont=dict(size=10)), row=2, col=1)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", row=1, col=1)
    fig.update_xaxes(ticksuffix="%", row=2, col=1)
    title = (f"{name} · <span style='color:{LEVEL_COLOR[risk['risk_level']]}'>"
             f"{risk['check']} · {risk['risk_level']} risk</span>"
             + (f" · ${risk['cost_estimate']['cost_at_risk_usd']:,} at risk"
                if risk["cost_estimate"]["cost_at_risk_usd"] else ""))
    _style(fig, 360, title)
    for a in fig.layout.annotations:
        a.font = dict(size=11, color="#8b949e")
    return fig


def ranking_chart(top=8):
    df = _fleet()
    df = df[df["risk"].isin(["HIGH", "MEDIUM"])].sort_values(["cost", "severity"], ascending=False).head(top)
    df = df.iloc[::-1]
    fig = go.Figure(go.Bar(x=df["cost"], y=[f"Cycle {c}" for c in df["cycle"]], orientation="h",
                           marker_color=[LEVEL_COLOR[r] for r in df["risk"]],
                           text=[f"${c:,.0f} · {r}" for c, r in zip(df["cost"], df["risk"])],
                           textposition="auto"))
    fig.update_xaxes(tickprefix="$")
    return _style(fig, 60 + 30 * len(df), "Fix first: most urgent held-out cycles (cost at risk)")


def new_rows_chart(top=6):
    scored = agent_tools.score_new_rows()
    counts = scored["risk"].value_counts().reindex(["HIGH", "MEDIUM", "LOW", "NONE"]).fillna(0)
    scored = scored.assign(rank=scored["risk"].map(agent_tools.RISK_RANK))
    best = scored.sort_values(["rank", "cost_at_risk_usd"], ascending=False).head(top).iloc[::-1]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], horizontal_spacing=0.18,
                        subplot_titles=[f"{len(scored)} new rows by risk", "Most urgent new rows"])
    fig.add_trace(go.Bar(x=counts.index, y=counts.values, marker_color=[LEVEL_COLOR[k] for k in counts.index],
                         text=[int(v) for v in counts.values], textposition="auto"), row=1, col=1)
    fig.add_trace(go.Bar(x=best["cost_at_risk_usd"], y=[f"Row {r}" for r in best["row"]], orientation="h",
                         marker_color=[LEVEL_COLOR[r] for r in best["risk"]],
                         text=[f"${c:,.0f}" for c in best["cost_at_risk_usd"]], textposition="auto"),
                  row=1, col=2)
    fig = _style(fig, 300, f"Uploaded data: {agent_tools.NEW_SOURCE[:60]}")
    for a in fig.layout.annotations:
        a.font = dict(size=11, color="#8b949e")
    return fig


def reliability_chart():
    faults = ["pump_leakage", "valve_condition", "cooler_condition", "accumulator_pressure"]
    base = {}
    if os.path.exists("model_results.csv"):
        res = pd.read_csv("model_results.csv").set_index("target")
        base = res["majority_baseline"].to_dict()
    acc = [RELIABILITY[f]["validated_accuracy"] for f in faults]
    text = [f"{a:.1%}" if a is not None else
            ("not testable" if RELIABILITY[f]["trust_level"] == "unvalidated" else "no model")
            for f, a in zip(faults, acc)]
    fig = go.Figure(go.Bar(x=[SHORT[f] for f in faults], y=[a or 0 for a in acc], text=text,
                           textposition="outside", marker_color=["#3fb950", "#f0883e", "#8b949e", "#8b949e"]))
    if base:
        fig.add_trace(go.Scatter(x=[SHORT[f] for f in faults], y=[base.get(f) for f in faults], mode="markers",
                                 marker=dict(symbol="line-ew-open", size=34, line_width=3, color="#f85149"),
                                 name="always guessing"))
    fig.update_yaxes(range=[0, 1.15], tickformat=".0%")
    return _style(fig, 300, "Accuracy on unseen runs (red = guessing)")


def experiments_chart():
    import experiments_runner as er
    exps = er.list_experiments()
    cmp_fig, _ = analytics_experiment_charts(exps, {e["name"]: er.load_result(e["name"]) for e in exps})
    if cmp_fig is None:
        return None
    cmp_fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#8b949e", size=11), margin=dict(l=8, r=8, t=44, b=8),
                          title=dict(text="Our models vs the experiments (unseen runs)", font=dict(size=13)),
                          legend=dict(orientation="h", y=-0.2, font=dict(size=10)))
    return cmp_fig


def analytics_experiment_charts(exps, results):
    import analytics
    return analytics.experiment_charts(exps, results)


def fleet_chart():
    df = _fleet()
    counts = df["risk"].value_counts().reindex(["HIGH", "MEDIUM", "LOW", "NONE"]).fillna(0)
    fails = int((df["check"] == "FAIL").sum())
    fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=[LEVEL_COLOR[k] for k in counts.index],
                           text=[int(v) for v in counts.values], textposition="outside"))
    fig.update_yaxes(range=[0, counts.max() * 1.25])
    return _style(fig, 280, f"All {N} held-out cycles: {fails} need maintenance (HIGH + MEDIUM)")
