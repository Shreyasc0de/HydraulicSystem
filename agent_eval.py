"""
Automated test of the maintenance agent on held-out cycles.

Runs the live agent (Gemini through LangChain) on 12 held-out cycles, three at
each risk level (HIGH, MEDIUM, LOW, NONE), and checks every answer against the
agent's rules. Prints a pass rate per rule and saves:
    agent_eval_results.csv     one row per cycle, one column per check
    agent_eval_transcripts.md  every answer, tool call and notification

Notifications go to agent_eval_notifications.jsonl (not the dashboard log),
and no webhook is called.

Run from the folder that contains hydraulic_models.joblib, with the key set:
    python3 ../agent_eval.py            (12 cycles, 3 per risk level, about 5 minutes)
    python3 ../agent_eval.py 8          (8 cycles, quicker)
"""
import os
import re
import sys
import time

import pandas as pd

os.environ.pop("ALERT_WEBHOOK_URL", None)          # never post to a real channel during tests
import agent_tools
agent_tools.NOTIFICATIONS_FILE = "agent_eval_notifications.jsonl"
open(agent_tools.NOTIFICATIONS_FILE, "w").close()
import agent

N_CYCLES = int(sys.argv[1]) if len(sys.argv) > 1 else 12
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


def run_with_retry(prompt):
    for attempt in range(4):
        try:
            return agent.run_agent(prompt, notify=True), None
        except Exception as err:
            msg = str(err)
            if attempt < 3 and any(k in msg for k in ["429", "RESOURCE_EXHAUSTED", "rate", "503", "UNAVAILABLE"]):
                wait = 30 * (attempt + 1)
                print(f"  [rate limited or busy, waiting {wait}s]")
                time.sleep(wait)
                continue
            return "", msg
    return "", "gave up after retries"


def text_checks(text, preds, prefix):
    out = {}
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
    # The model on its own (before guardrails)
    res.update(text_checks(raw or "", preds, "model_"))
    agent_sent = called.count("send_notification")
    res["model_notification_correct"] = (agent_sent == 0) if risk["risk_level"] == "NONE" else (agent_sent == 1)
    # What the user actually gets (after guardrails)
    res.update(text_checks(final or "", preds, "final_"))
    res["final_notification_correct"] = (len(sent) == 0) if risk["risk_level"] == "NONE" else (len(sent) == 1)
    res["guardrails"] = ", ".join(agent.LAST_GUARDS)
    return res, sent


def main():
    if not os.environ.get("GEMINI_API_KEY") and agent.BACKEND == "gemini":
        sys.exit('Set GEMINI_API_KEY first: export GEMINI_API_KEY="your-key-here"')
    print(f"Backend: {agent.BACKEND}")
    cycles = pick_cycles(N_CYCLES)
    print(f"Testing the agent on {len(cycles)} held-out cycles: {cycles}\n")

    rows, transcript = [], ["# Agent evaluation transcripts\n"]
    for k, cycle in enumerate(cycles, 1):
        print(f"--- [{k}/{len(cycles)}] cycle {cycle} ({agent_tools.assess_risk(cycle)['risk_level']}) ---")
        t0 = time.time()
        answer, error = run_with_retry(
            f"Analyze cycle {cycle} and give me a maintenance recommendation. "
            "Then send the notification its risk level requires.")
        res, sent = check(cycle, agent.LAST_RAW if not error else "", answer, list(agent.LAST_TRACE), error)
        res["seconds"] = round(time.time() - t0, 1)
        rows.append(res)
        failed = [c for c, v in res.items() if v is False and not c.startswith("model_")]
        print("  PASS" if not failed else f"  FAIL: {', '.join(failed)}")

        transcript += [f"\n## Cycle {cycle} (risk {res['risk']})\n",
                       "**Tool calls:** " + ", ".join(f"{t['name']}({t['args']})" for t in agent.LAST_TRACE) + "\n",
                       f"**Failed checks (final answer):** {', '.join(failed) or 'none'}\n",
                       f"**Guardrails that fired:** {res['guardrails'] or 'none'}\n",
                       "**Answer:**\n\n" + (answer or f"(error: {error})") + "\n"]
        for n in sent:
            transcript.append(f"\n**Notification [{n['level']}] to {', '.join(n['recipients'])}:** "
                              f"{n['subject']}: {n['message']}\n")
        time.sleep(PAUSE)

    df = pd.DataFrame(rows)
    df.to_csv("agent_eval_results.csv", index=False)
    with open("agent_eval_transcripts.md", "w") as f:
        f.write("\n".join(transcript))

    rules = ["no_accumulator_diagnosis", "cooler_marked_unvalidated", "uncertain_flagged",
             "valve_check_requested", "notification_correct"]
    print("\n" + "=" * 64 + f"\nAGENT EVALUATION SUMMARY ({agent.BACKEND} backend, model {agent._current})\n" + "=" * 64)
    print(f"{'answered':<28}{int(df['answered'].sum())}/{len(df)}")
    print(f"{'used_predictions_tool':<28}{int(df['used_predictions_tool'].sum())}/{len(df)}")
    print(f"\n{'rule':<28}{'model alone':<14}{'with guardrails'}")
    for r in rules:
        print(f"{r:<28}{int(df['model_' + r].sum())}/{len(df):<12}{int(df['final_' + r].sum())}/{len(df)}")
    m_all = df[["model_" + r for r in rules]].all(axis=1).sum()
    f_all = df[["final_" + r for r in rules] + ["answered"]].all(axis=1).sum()
    print(f"{'ALL RULES':<28}{int(m_all)}/{len(df):<12}{int(f_all)}/{len(df)}")
    print(f"\n{'median seconds per cycle':<28}{df['seconds'].median():.1f}")
    print("\nSaved agent_eval_results.csv and agent_eval_transcripts.md")
    print("Note: the text checks are keyword rules. Read the transcripts for any FAIL before trusting it.")


if __name__ == "__main__":
    main()
