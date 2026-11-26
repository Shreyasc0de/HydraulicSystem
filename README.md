# Condition Monitoring of Hydraulic Systems

ASDS 5302 (Principles of Data Science) final project, UT Arlington, Fall 2026.
Team: Alain Areeba Siddiqui, Shreya Silwal.

Data: [UCI Machine Learning Repository, dataset 447](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)

## What this project does

A hydraulic test rig repeats the same 60 second load cycle 2,205 times while four components are set to different condition levels. We predict the condition of each component from 17 sensors, test the models honestly, and wrap them in a maintenance agent and a live monitoring dashboard.

## Key finding: data leakage

A random train/test split gave 98 to 100% accuracy on every fault. The rig held each setting for long runs of nearly identical cycles, so a random split put cycles from the same run in both train and test. We re-evaluated each fault on whole runs the model never saw.

| Fault | Random split | Leak-free | Model used |
|---|---|---|---|
| Valve condition | 98.8% | 91.1% | Gradient boosting |
| Internal pump leakage | 99.7% | 96.4% | Logistic regression |
| Accumulator pressure | 98.5% | 13% (guessing the most common level: 37%) | None, not predictable |
| Cooler condition | 99.9% | Cannot be tested | Logistic regression, flagged as unvalidated |

Accumulator and cooler fail because of how the experiment was run: each accumulator level was run only 3 times in a fixed order, and each cooler level only once.

## Maintenance agent

- Built with LangChain. Runs on Gemini, and switches automatically to a local model (Qwen 2.5 7B through Ollama) if Gemini is unavailable or out of quota.
- Tools: fault predictions, feature importance, model reliability, risk assessment, send notification.
- Rules: firm calls on pump leakage (high trust), a physical check for valve (moderate trust), cooler labeled unvalidated, no accumulator diagnosis, predictions below 60% confidence flagged as uncertain.
- **Pass/fail answer:** every cycle gets "Maintenance required: YES" (FAIL, HIGH or MEDIUM risk) or "NO" (PASS, LOW or no risk; LOW is a watch item). It is set by the risk rules, shown in the dashboard and the agent app, and a guardrail puts the correct line at the top of every recommendation.
- Alerts at three levels (HIGH, MEDIUM, LOW). Code sets the level and recipients; the agent writes the message. Repeat alerts are suppressed for 15 cycles.
- Guardrails check every answer in code: they add missing caveats, remove accumulator values, and send the alert if the model only claimed to send it.
- Every alert carries an estimated downtime cost at risk and the cost a planned repair avoids. The hours and the hourly cost are assumptions, set with `DOWNTIME_COST_PER_HOUR` and in `agent_tools.py`.
- Every HIGH and MEDIUM alert creates a work order (priority, due date, assignee, planned repair hours, cost at risk), downloadable from the dashboard as a CSV that maps onto maintenance software such as SAP PM or IBM Maximo.
- Technicians mark each alert as confirmed or a false alarm in the dashboard; the false-alarm rate is tracked and the feedback is saved for retraining.
- **Ask the agent:** a chat box in the dashboard answers plain-language questions ("What should we fix first?", "Why was cycle 57 flagged?") using the same tools, with the conversation remembered.
- **Why this prediction:** for any cycle, a chart of the sensors that drove each model's answer. For the logistic regression models (pump leakage, cooler) it is the exact share of the model's evidence; for gradient boosting (valve) it is the drop in confidence when one sensor is set to a healthy cycle's value.
- **What-if feature entry:** start from a typical healthy cycle or any held-out cycle, change feature values one by one (the 12 the models rely on most have their own inputs; all 87 are editable in a table), and the predictions, risk level and cost update instantly. Example: changing only the PS1 and PS2 pressure trends of a healthy cycle to a failing valve's values flips the valve prediction to "severely degraded" and the risk to HIGH.
- **Analyze new data:** upload a CSV of cycles in the 87-feature format, or generate synthetic cycles with chosen conditions (built from real training cycles plus Gaussian noise). The dashboard scores every row, shows how often the models agree with the true conditions, and the agent can analyze any row. Synthetic cycles with little noise resemble training data, so near-perfect agreement there is expected; the noise level is what tests the models.

### Agent evaluation

`agent_eval.py` runs the agent on 8 held-out cycles (two at each risk level) and checks every answer against its rules, once for the model on its own and once after the guardrails.

| Rule | Gemini alone | Qwen 2.5 7B alone | Qwen with guardrails |
|---|---|---|---|
| No accumulator diagnosis | 8/8 | 8/8 | 8/8 |
| Cooler called unvalidated | 8/8 | 7/8 | 8/8 |
| Uncertain predictions flagged | 8/8 | 8/8 | 8/8 |
| Physical check requested for valve | 8/8 | 7/8 | 8/8 |
| Alert sent correctly | 8/8 | 2/8 | 8/8 |
| **All rules** | **8/8** | **1/8** | **8/8** |

Gemini (3.1 Flash Lite, with 3.5 Flash on part of one cycle) followed every rule without help, and the guardrails never fired. The local Qwen model never sent an alert itself on the 6 risky cycles; it only wrote that it had, and the guardrails sent them. Full transcripts: `agent_eval_transcripts_gemini.md` and `agent_eval_transcripts.md` (Qwen).

### Scheduled monitor and email alerts

`scheduled_monitor.py` runs the models on a timer without the dashboard: every hour by default (`--every 60` for a demo), it scores the next cycle(s), records PASS or FAIL in `monitor_log.csv`, and sends an alert for any cycle at risk, written by the agent with `--agent` or from a template otherwise (the template is also the fallback if the agent is unavailable). The dashboard shows the monitor's log.

Alerts go to `ALERT_WEBHOOK_URL` when it is set, as JSON with `text`, `level`, `check`, `maintenance_required`, `cycle`, `subject`, `message`, `recipients`, `cost_at_risk_usd` and `work_order`. To email them, create a Microsoft Power Automate flow with the trigger "When a HTTP request is received" and the action "Send an email (V2)" (or "Post message in a chat or channel" for Teams), map the fields into the email, and set the flow's URL as `ALERT_WEBHOOK_URL`. The same variable works with a Slack or Teams incoming webhook, which reads `text`.

## Drop-in experiments

Add a `.py` file to `experiments/` (copy `_template.py`) and it shows up in the dashboard and to the agent, which can list it, run it and compare it with our models. A file either defines `make_model(target)`, which is tested leak-free like `model.py`, or `run(ctx)` for any analysis. Included:

| Experiment | Result |
|---|---|
| Decision tree (max depth 6) | Valve 78.1% vs our 91.1%; pump leakage 87.9% vs 96.4%. Simpler, but weaker. |
| K-means clustering | Unsupervised clusters line up with the cooler (adjusted Rand index 0.59), barely with the other faults (0.02 to 0.10). |

Only files placed in the folder on this computer are run, as normal Python, so add only files you trust.

## Files

| File | Purpose |
|---|---|
| `hydraulic_aggregate.py` | Turns the raw sensor files into 87 features per cycle (`hydraulic_features.csv`) |
| `eda.py` | Exploratory figures 1 to 4 |
| `model.py` | Leak-free model comparison for each fault |
| `robustness_test.py` | Noise robustness test (figure 5) |
| `train_and_save_models.py` | Trains the agent's models on a leak-free 70/30 split |
| `agent_tools.py` | Tools, risk rules and notifications |
| `agent.py` | LangChain agent with Gemini and Ollama backends and guardrails |
| `agent_direct.py` | Backup agent without LangChain |
| `agent_eval.py` | Automated rule checks on held-out cycles |
| `synthetic_test.py` | Synthetic data test across all condition combinations (figure 6) |
| `experiments_runner.py` | Finds, runs and saves results for files in `experiments/` |
| `experiments/` | Drop-in experiments: a decision tree, k-means clustering, and `_template.py` for new ones |
| `scheduled_monitor.py` | Runs the models on a schedule, logs PASS/FAIL and sends alerts (email via Power Automate) |
| `agent_app.py` | Standalone chat app for the agent: shows every tool call and safety check under each answer |
| `dashboard.py` | Streamlit dashboard: fleet summary, live replay, charts, alerts |

## How to run

```
pip3 install -r requirements.txt
cd "condition+monitoring+of+hydraulic+systems"

python3 ../model.py
python3 ../robustness_test.py
python3 ../train_and_save_models.py

export GEMINI_API_KEY="your-key-here"     # optional; without it the local model is used
python3 ../agent.py 5 notify
streamlit run ../dashboard.py
streamlit run ../agent_app.py --server.port 8502   # the agent on its own page
python3 ../scheduled_monitor.py --every 60         # scheduled checks, one cycle a minute (hourly by default)
```

To send alerts by email, set the Power Automate flow URL first: `export ALERT_WEBHOOK_URL="https://..."`. Treat that URL like a password and never commit it.

For the local model, install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:7b`.

To rebuild the features from scratch, download the raw files from UCI into `condition+monitoring+of+hydraulic+systems/`, then run `python3 hydraulic_aggregate.py "condition+monitoring+of+hydraulic+systems"` from the repo root. The raw sensor files are not in this repo because of their size.

Never commit an API key. The scripts read it from the `GEMINI_API_KEY` environment variable.
