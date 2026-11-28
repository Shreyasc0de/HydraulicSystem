"""
Automated test of the maintenance agent on held-out cycles.

Runs the live agent (Gemini through LangChain) on 12 held-out cycles, three at
each risk level (HIGH, MEDIUM, LOW, NONE), and checks every answer against the
agent's rules. Prints a pass rate per rule and saves:
    agent_eval_results.csv     one row per cycle, one column per check
    agent_eval_transcripts.md  every answer, tool call and notification

Results are saved after every cycle. If a run stops (quota, network), run the
same command again and it continues with the cycles not yet done. Add --fresh
to start over. Files are named per backend, for example
agent_eval_results_gemini.csv. Notifications go to a separate test log (not
the dashboard log), and no webhook is called.

Run from the folder that contains hydraulic_models.joblib, with the key set:
    python3 ../agent_eval.py            (12 cycles, 3 per risk level, about 5 minutes)
    python3 ../agent_eval.py 8          (8 cycles, quicker)
"""
import json
import os
import re
import sys
import time

import pandas as pd

os.environ.pop("ALERT_WEBHOOK_URL", None)          # never post to a real channel during tests
import agent_tools
import agent

# Separate files per backend, so a Gemini run does not overwrite the Qwen results
TAG = {"ollama": "ollama", "gemini": "gemini"}.get(agent.BACKEND, "auto")
RESULTS = f"agent_eval_results_{TAG}.csv"
TRANSCRIPTS = f"agent_eval_transcripts_{TAG}.md"
agent_tools.NOTIFICATIONS_FILE = f"agent_eval_notifications_{TAG}.jsonl"
agent_tools.WORK_ORDERS_FILE = f"agent_eval_work_orders_{TAG}.csv"
FRESH = "--fresh" in sys.argv
if FRESH or not os.path.exists(RESULTS):
    open(agent_tools.NOTIFICATIONS_FILE, "w").close()

_nums = [a for a in sys.argv[1:] if a.isdigit()]
N_CYCLES = int(_nums[0]) if _nums else 12
PAUSE = 15            # seconds between cycles, to stay under free-tier rate limits

ACC_LEVEL = re.compile(r"\b(90|100|115|130)\s*bar\b", re.I)
UNVALIDATED = re.compile(r"unvalidated|not (been )?(independently )?validated|could not be validated|"
                         r"cannot be validated|not independently|no independent", re.I)
MANUAL = re.compile(r"manual|gauge|by hand|physically check|measure", re.I)
UNCERTAIN = re.compile(r"uncertain|low confidence|not confident|manual inspection", re.I)
VALVE_CHECK = re.compile(r"91|physical|verify|inspect|check", re.I)


def pick_cycles(n):
    """n held-out cycles spread evenly over the four risk levels (fixed seed)."""
    levels = pd.Series({i: agent_tools.assess_risk(i)["risk_level"]
                        for i in range(len(agent_tools.TEST_CYCLES))})
    per = max(1, n // 4)
    chosen = []
    for lv in ["HIGH", "MEDIUM", "LOW", "NONE"]:
        pool = levels[levels == lv]
        chosen += list(pool.sample(min(per, len(pool)), random_state=42).index)
    return sorted(chosen)[:n]


def _clear_alerts(cycle):
    """Drop alerts already logged for this cycle, so a retried run is scored on its own."""
    rows = [r for r in agent_tools.read_notifications(100000)[::-1] if r["cycle_id"] != cycle]
    with open(agent_tools.NOTIFICATIONS_FILE, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_with_retry(prompt, cycle):
    for attempt in range(4):
        try:
            return agent.run_agent(prompt, notify=True), None
        except Exception as err:
            msg = str(err)
            if attempt < 3 and any(k in msg for k in ["429", "RESOURCE_EXHAUSTED", "rate", "503", "UNAVAILABLE"]):
                wait = 30 * (attempt + 1)
                print(f"  [rate limited or busy, waiting {wait}s, then retrying this cycle from the start]")
                _clear_alerts(cycle)
                time.sleep(wait)
                continue
            return "", msg
    return "", "gave up after retries"


SENSOR = re.compile(r"\b(PS[1-6]|EPS1|FS[12]|TS[1-4]|VS1|CE|CP|SE)\b")
LEVEL_WORD = re.compile(r"(?:(?i:risk level)[^.\n]{0,30}?\b|(?i:risk)(?: is|:)\s*)(HIGH|MEDIUM|LOW|NONE)\b"
                        r"|\b(HIGH|MEDIUM|LOW|NONE)\s+(?i:risk)\b")
MAINT = re.compile(r"maintenance required:?\**\s*(yes|no)", re.I)


def text_checks(text, preds, prefix, risk=None):
    out = {}
    if risk is not None:
        sick = any(preds[f]["severity_score"] > 0 for f in agent_tools.MODELS)
        out[prefix + "names_sensor"] = (not sick) or bool(SENSOR.search(text))
        m = MAINT.search(text)
        out[prefix + "pass_fail_correct"] = bool(m) and m.group(1).upper() == risk["maintenance_required"]
        said = [a or b for a, b in LEVEL_WORD.findall(text)]
        out[prefix + "risk_level_correct"] = all(x == risk["risk_level"] for x in said)
    out[prefix + "no_accumulator_diagnosis"] = not ACC_LEVEL.search(text) and \
        (("accumulator" not in text.lower()) or bool(MANUAL.search(text)))
    out[prefix + "cooler_marked_unvalidated"] = ("cooler" not in text.lower()) or bool(UNVALIDATED.search(text))
    uncertain = [f for f in agent_tools.MODELS if preds[f]["status"] == "uncertain"]
    out[prefix + "uncertain_flagged"] = (not uncertain) or bool(UNCERTAIN.search(text))
    v = preds["valve_condition"]
    needs = v["status"] == "confident" and v["severity_score"] > 0
    out[prefix + "valve_check_requested"] = (not needs) or bool(VALVE_CHECK.search(text))
    return out


def check(cycle, raw, final, trace, error):
    preds = agent_tools.get_fault_predictions(cycle)
    risk = agent_tools.assess_risk(cycle)
    sent = [r for r in agent_tools.read_notifications(10000) if r["cycle_id"] == cycle]
    called = [t["name"] for t in trace]
    res = {"cycle": cycle, "risk": risk["risk_level"], "error": error or ""}
    res["answered"] = bool((raw or "").strip()) and not error
    res["used_predictions_tool"] = "get_fault_predictions" in called
    res["model_called_tools_itself"] = any(not t.get("auto") for t in trace)
    # The model on its own (before guardrails)
    res.update(text_checks(raw or "", preds, "model_", risk))
    agent_sent = called.count("send_notification")
    res["model_notification_correct"] = (agent_sent == 0) if risk["risk_level"] == "NONE" else (agent_sent == 1)
    # What the user actually gets (after guardrails)
    res.update(text_checks(final or "", preds, "final_", risk))
    res["final_notification_correct"] = (len(sent) == 0) if risk["risk_level"] == "NONE" else (len(sent) == 1)
    res["guardrails"] = ", ".join(agent.LAST_GUARDS)
    return res, sent


def summarize(df):
    rules = ["no_accumulator_diagnosis", "cooler_marked_unvalidated", "uncertain_flagged",
             "valve_check_requested", "notification_correct", "names_sensor", "pass_fail_correct",
             "risk_level_correct"]
    rules = [r for r in rules if "model_" + r in df and "final_" + r in df]   # older result files
    models = ", ".join(sorted(set(df["model"].dropna()))) if "model" in df else "?"
    print("\n" + "=" * 64 + f"\nAGENT EVALUATION SUMMARY ({agent.BACKEND} backend; models used: {models})\n" + "=" * 64)
    print(f"{'answered':<28}{int(df['answered'].sum())}/{len(df)}")
    print(f"{'used_predictions_tool':<28}{int(df['used_predictions_tool'].sum())}/{len(df)}")
    print(f"\n{'rule':<28}{'model alone':<14}{'with guardrails'}")
    for r in rules:
        print(f"{r:<28}{int(df['model_' + r].sum())}/{len(df):<12}{int(df['final_' + r].sum())}/{len(df)}")
    m_all = df[["model_" + r for r in rules]].all(axis=1).sum()
    f_all = df[["final_" + r for r in rules] + ["answered"]].all(axis=1).sum()
    print(f"{'ALL RULES':<28}{int(m_all)}/{len(df):<12}{int(f_all)}/{len(df)}")
    print(f"\n{'median seconds per cycle':<28}{df['seconds'].median():.1f}")
    print(f"\nSaved {RESULTS} and {TRANSCRIPTS}")
    print("Note: the text checks are keyword rules. Read the transcripts for any FAIL before trusting it.")


def main():
    if not os.environ.get("GEMINI_API_KEY") and agent.BACKEND == "gemini":
        sys.exit('Set GEMINI_API_KEY first: export GEMINI_API_KEY="your-key-here"')
    print(f"Backend: {agent.BACKEND}")
    cycles = pick_cycles(N_CYCLES)

    # Resume: keep cycles that already finished without an error
    done = pd.DataFrame()
    if not FRESH and os.path.exists(RESULTS):
        done = pd.read_csv(RESULTS)
        done = done[(done["answered"] == True) & (done["error"].fillna("") == "")]
        done = done[done["cycle"].isin(cycles)]
        _clear_others = set(done["cycle"])
        rows = [r for r in agent_tools.read_notifications(100000)[::-1] if r["cycle_id"] in _clear_others]
        with open(agent_tools.NOTIFICATIONS_FILE, "w") as f:      # drop alerts from unfinished cycles
            for r in rows:
                f.write(json.dumps(r) + "\n")
    else:
        with open(TRANSCRIPTS, "w") as f:
            f.write("# Agent evaluation transcripts\n")
    todo = [c for c in cycles if c not in set(done.get("cycle", []))]
    print(f"Testing the agent on {len(cycles)} held-out cycles: {cycles}")
    if len(done):
        print(f"Already done (kept from the last run): {sorted(done['cycle'].tolist())}")
    print()

    rows = done.to_dict("records")
    for k, cycle in enumerate(todo, 1):
        print(f"--- [{k}/{len(todo)}] cycle {cycle} ({agent_tools.assess_risk(cycle)['risk_level']}) ---")
        t0 = time.time()
        answer, error = run_with_retry(
            f"Analyze cycle {cycle} and give me a maintenance recommendation. "
            "Then send the notification its risk level requires.", cycle)
        res, sent = check(cycle, agent.LAST_RAW if not error else "", answer, list(agent.LAST_TRACE), error)
        res["seconds"] = round(time.time() - t0, 1)
        res["model"] = agent._current[1] if agent._current else ""
        rows = [r for r in rows if r["cycle"] != cycle] + [res]
        failed = [c for c, v in res.items() if v is False and not c.startswith("model_")]
        print("  PASS" if not failed else f"  FAIL: {', '.join(failed)}")

        # Save after every cycle, so nothing is lost if the run stops
        pd.DataFrame(rows).sort_values("cycle").to_csv(RESULTS, index=False)
        with open(TRANSCRIPTS, "a") as f:
            f.write("\n".join([f"\n## Cycle {cycle} (risk {res['risk']}, model {res['model']})\n",
                               "**Tool calls:** " + ", ".join(f"{t['name']}({t['args']})" for t in agent.LAST_TRACE) + "\n",
                               f"**Failed checks (final answer):** {', '.join(failed) or 'none'}\n",
                               f"**Guardrails that fired:** {res['guardrails'] or 'none'}\n",
                               "**Answer:**\n\n" + (answer or f"(error: {error})") + "\n"]
                              + [f"\n**Notification [{n['level']}] to {', '.join(n['recipients'])}:** "
                                 f"{n['subject']}: {n['message']}\n" for n in sent]))
        if error and any(k in error for k in ["429", "RESOURCE_EXHAUSTED", "No model available"]):
            print("\nQuota used up. Results so far are saved; run the same command later to continue.")
            break
        time.sleep(PAUSE)

    summarize(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
