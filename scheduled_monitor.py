"""
Scheduled monitor: runs the models on a timer, with no dashboard open.

Every interval it takes the next cycle(s) from the held-out test set (standing in
for new sensor data arriving from the rig), runs the fault models, and gives a
pass/fail answer to "is maintenance required?":

    PASS = risk NONE or LOW   (no repair needed; LOW is a watch item)
    FAIL = risk MEDIUM or HIGH (maintenance required, work order created)

Whenever a cycle has any risk, a notification is sent. With --agent the LLM agent
writes it; otherwise a template message is used. Notifications are always logged
to notifications.jsonl and, if ALERT_WEBHOOK_URL is set, posted to that URL (for
example a Microsoft Power Automate flow that emails the maintenance team).

Run from the folder that contains hydraulic_features.csv:
    python3 ../scheduled_monitor.py                      # every hour, 1 cycle per run
    python3 ../scheduled_monitor.py --every 60           # every minute (demo)
    python3 ../scheduled_monitor.py --every 60 --agent   # agent writes the alerts
    python3 ../scheduled_monitor.py --once --cycles 10   # one run of 10 cycles, then stop
    python3 ../scheduled_monitor.py --reset              # start again from cycle 1
Stop it with Ctrl+C. It remembers where it stopped (monitor_state.json).
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_tools  # noqa: E402

STATE_FILE = "monitor_state.json"
LOG_FILE = "monitor_log.csv"
LOG_FIELDS = ["time", "cycle", "check", "maintenance_required", "risk_level",
              "reasons", "notified", "written_by", "work_order", "cost_at_risk_usd"]


def load_position():
    try:
        with open(STATE_FILE) as f:
            return int(json.load(f)["next_cycle"])
    except (OSError, ValueError, KeyError):
        return 0


def save_position(pos):
    with open(STATE_FILE, "w") as f:
        json.dump({"next_cycle": pos, "updated": datetime.now().isoformat(timespec="seconds")}, f)


def template_alert(cycle, risk):
    parts = [r for lv in ["HIGH", "MEDIUM", "LOW"] for r in risk["reasons"][lv]]
    subject = (f"Maintenance required: {risk['maintenance_required']} "
               f"({risk['risk_level'].title()} risk), cycle {cycle + 1}")
    return agent_tools.send_notification(cycle, subject, "; ".join(parts) + ". " + risk["recommended_action"])


def agent_alert(cycle):
    """The agent analyses the cycle and sends the alert itself. Its guardrails make
    sure the notification goes out at the level the rules require."""
    import agent  # imported only when needed, so the template mode needs no API key
    return agent.run_agent(f"Analyze cycle {cycle} and give me a maintenance recommendation. "
                           "Then send the notification its risk level requires.", notify=True)


def last_work_order(cycle):
    try:
        with open(agent_tools.WORK_ORDERS_FILE) as f:
            rows = [r for r in csv.DictReader(f) if r.get("cycle") == str(cycle + 1)]
        return rows[-1]["work_order"] if rows else ""
    except OSError:
        return ""


def check_cycle(cycle, use_agent):
    risk = agent_tools.assess_risk(cycle)
    notified, written_by = "no", ""
    if risk["risk_level"] != "NONE":
        if use_agent:
            try:
                agent_alert(cycle)
                notified, written_by = "yes", "agent"
            except Exception as err:          # quota, no key, model down: never miss the alert
                print(f"   agent unavailable ({str(err)[:80]}), sending the template alert instead")
                use_agent = False
        if not use_agent:
            result = template_alert(cycle, risk)
            notified, written_by = ("yes" if result.get("sent") else "no"), "template"
    reasons = "; ".join(r for lv in ["HIGH", "MEDIUM", "LOW"] for r in risk["reasons"][lv])
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cycle": cycle + 1,
        "check": risk["check"],
        "maintenance_required": risk["maintenance_required"],
        "risk_level": risk["risk_level"],
        "reasons": reasons or "all healthy",
        "notified": notified,
        "written_by": written_by,
        "work_order": last_work_order(cycle) if risk["check"] == "FAIL" else "",
        "cost_at_risk_usd": risk["cost_estimate"]["cost_at_risk_usd"],
    }
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    icon = {"FAIL": "FAIL", "PASS": "pass"}[row["check"]]
    extra = f"  -> alert sent ({written_by})" if notified == "yes" else ""
    if row["work_order"]:
        extra += f", {row['work_order']}"
    print(f"   cycle {row['cycle']:>4}  [{icon}]  maintenance required: {row['maintenance_required']:<3}  "
          f"risk {row['risk_level']:<6} {row['reasons'][:70]}{extra}")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=float, default=3600, help="seconds between runs (default 3600 = hourly)")
    ap.add_argument("--cycles", type=int, default=1, help="cycles checked per run (default 1)")
    ap.add_argument("--agent", action="store_true", help="let the LLM agent write the alerts")
    ap.add_argument("--once", action="store_true", help="do one run and stop")
    ap.add_argument("--reset", action="store_true", help="start again from the first cycle")
    args = ap.parse_args()

    total = len(agent_tools.TEST_CYCLES)
    pos = 0 if args.reset else load_position()
    hook = "on (alerts also go to ALERT_WEBHOOK_URL)" if os.environ.get("ALERT_WEBHOOK_URL") else "off (log only)"
    print(f"Scheduled monitor: every {args.every:g} s, {args.cycles} cycle(s) per run, "
          f"alerts written by {'agent' if args.agent else 'template'}, webhook {hook}.")
    print(f"Starting at cycle {pos + 1} of {total}. Log: {LOG_FILE}. Stop with Ctrl+C.\n")

    try:
        while pos < total:
            stamp = datetime.now().strftime("%H:%M:%S")
            batch = list(range(pos, min(pos + args.cycles, total)))
            print(f"[{stamp}] run: cycles {batch[0] + 1}-{batch[-1] + 1}")
            rows = [check_cycle(c, args.agent) for c in batch]
            pos = batch[-1] + 1
            save_position(pos)
            fails = sum(r["check"] == "FAIL" for r in rows)
            print(f"   summary: {fails} of {len(rows)} need maintenance\n")
            if args.once:
                break
            time.sleep(args.every)
        else:
            print("Reached the end of the test cycles. Use --reset to start over.")
    except KeyboardInterrupt:
        save_position(pos)
        print(f"\nStopped. Next run starts at cycle {pos + 1}.")


if __name__ == "__main__":
    main()
