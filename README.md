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
- Tools: fault predictions, feature importance, model reliability, risk assessment, sensor explanations, fleet overview, uploaded or synthetic data ("new rows", ranked by urgency), experiments, send notification.
- **Evidence first:** for a question about one cycle, the code gathers the predictions, each model's reliability, the risk level, the cost and the sensors that drove each prediction before the model answers, so even a small local model works from the real facts. Questions about uploaded data get the ranked new rows the same way.
- Rules: firm calls on pump leakage (high trust), a physical check for valve (moderate trust), cooler labeled unvalidated, no accumulator diagnosis, predictions below 60% confidence flagged as uncertain.
- **Pass/fail answer:** every cycle gets "Maintenance required: YES" (FAIL, HIGH or MEDIUM risk) or "NO" (PASS, LOW or no risk; LOW is a watch item). It is set by the risk rules, shown in the dashboard and the agent app, and a guardrail puts the correct line at the top of every recommendation.
- Alerts at three levels (HIGH, MEDIUM, LOW). Code sets the level and recipients; the agent writes the message. Repeat alerts are suppressed for 15 cycles.
- Guardrails check every answer in code: they add missing caveats, remove accumulator values, send the alert if the model only claimed to send it, put the correct pass/fail line on top, correct a wrong risk level, add the real sensor evidence if no sensor is named, fill in placeholders the model left (such as a missing cost), flag numbers no tool returned, and remove any "safety notes" section the model writes itself. The language model never decides a risk level, a pass/fail answer or a cost.
- Every alert carries an estimated downtime cost at risk and the cost a planned repair avoids. The hours and the hourly cost are assumptions, set with `DOWNTIME_COST_PER_HOUR` and in `agent_tools.py`.
- Every HIGH and MEDIUM alert creates a work order (priority, due date, assignee, planned repair hours, cost at risk), downloadable from the dashboard as a CSV that maps onto maintenance software such as SAP PM or IBM Maximo.
- Technicians mark each alert as confirmed or a false alarm in the dashboard; the false-alarm rate is tracked and the feedback is saved for retraining.
- **Agent app** (`agent_app.py`): the agent on its own page with three tabs: chat, upload a CSV or generate synthetic cycles, and enter feature values one by one. Under every answer it shows each tool the agent used (and which were gathered automatically) and every guardrail that changed the answer.
- **Ask the agent:** a chat box in the dashboard answers plain-language questions ("What should we fix first?", "Why was cycle 57 flagged?") using the same tools, with the conversation remembered.
- **Why this prediction:** for any cycle, a chart of the sensors that drove each model's answer. For the logistic regression models (pump leakage, cooler) it is the exact share of the model's evidence; for gradient boosting (valve) it is the drop in confidence when one sensor is set to a healthy cycle's value.
- **What-if feature entry:** start from a typical healthy cycle or any held-out cycle, change feature values one by one (the 12 the models rely on most have their own inputs; all 87 are editable in a table), and the predictions, risk level and cost update instantly. Example: changing only the PS1 and PS2 pressure trends of a healthy cycle to a failing valve's values flips the valve prediction to "severely degraded" and the risk to HIGH.
- **Analyze new data:** upload a CSV of cycles in the 87-feature format, or generate synthetic cycles with chosen conditions (built from real training cycles plus Gaussian noise). The dashboard scores every row, shows how often the models agree with the true conditions, and the agent can analyze any row. Synthetic cycles with little noise resemble training data, so near-perfect agreement there is expected; the noise level is what tests the models.

### Agent evaluation

`agent_eval.py` runs the agent on held-out cycles spread over the risk levels and checks every answer against its rules, once for the model on its own and once after the guardrails. It also checks that the answer names a sensor, gives the correct pass/fail answer and states the correct risk level. Re-run with `python ../agent_eval.py --fresh` after changes.

| Rule | First test: Gemini alone (8 cycles) | First test: Qwen alone | First test: Qwen with guardrails | Final test: Gemini alone (12 cycles) | Final test: with guardrails |
|---|---|---|---|---|---|
| No accumulator diagnosis | 8/8 | 8/8 | 8/8 | 12/12 | 12/12 |
| Cooler called unvalidated | 8/8 | 7/8 | 8/8 | 8/12 | 12/12 |
| Uncertain predictions flagged | 8/8 | 8/8 | 8/8 | 12/12 | 12/12 |
| Physical check requested for valve | 8/8 | 7/8 | 8/8 | 12/12 | 12/12 |
| Alert sent correctly | 8/8 | 2/8 | 8/8 | 9/12 | 12/12 |
| Names a sensor | not checked | not checked | not checked | 12/12 | 12/12 |
| Correct pass/fail answer | not checked | not checked | not checked | 12/12 | 12/12 |
| Correct risk level | not checked | not checked | not checked | 12/12 | 12/12 |
| **All rules** | **8/8** | **1/8** | **8/8** | **6/12** | **12/12** |

In the first test the local Qwen model never sent an alert itself on the 6 risky cycles; it only wrote that it had, and the guardrails sent them. The final test ran the finished agent on 12 cycles (three per risk level) with three extra checks, in a median of 8.8 seconds per cycle: every answer passed every rule after the guardrails. Gemini hit rate limits during the run, so the agent fell back to Gemini 3.1 Flash Lite, which skipped the alert on 3 risky cycles and the cooler caveat on 4; the guardrails supplied both. Transcripts: `agent_eval_transcripts_gemini.md`, `agent_eval_transcripts.md` (Qwen) and `agent_eval_transcripts_auto.md` (final test).

### Scheduled monitor and email alerts

`scheduled_monitor.py` runs the models on a timer without the dashboard: every hour by default (`--every 60` for a demo), it scores the next cycle(s), records PASS or FAIL in `monitor_log.csv`, and sends an alert for any cycle at risk, written by the agent with `--agent` or from a template otherwise (the template is also the fallback if the agent is unavailable). The dashboard shows the monitor's log.

Alerts go to `ALERT_WEBHOOK_URL` when it is set, as JSON with `text`, `level`, `check`, `maintenance_required`, `cycle`, `subject`, `message`, `recipients`, `cost_at_risk_usd` and `work_order`. To email them, create a Microsoft Power Automate flow with the trigger "When a HTTP request is received" and the action "Send an email (V2)" (or "Post message in a chat or channel" for Teams), map the fields into the email, and set the flow's URL as `ALERT_WEBHOOK_URL`. The same variable works with a Slack or Teams incoming webhook, which reads `text`.

## Dashboard

`dashboard.py` is the operations view; `dashboard1.py` is Alain's analytics view, whose best charts also appear in the main dashboard.

- **Live control room:** the held-out cycles replay as if coming off the rig (60, 10 or 3 seconds per cycle). Cards show a rig health index over the last hour, the pass/fail check with a strip of recent risk levels, each model's output and confidence, and the cost at risk; an agent tape scrolls the alerts and the tools the agent called. The raw 60-second signals stream in for each cycle, then the pipeline lights up step by step: sensors, 87 features, models, risk rules, agent, action.
- **Live data feed:** a scrolling sensor ticker, one candlestick per cycle for any sensor (open, high, low and close within the 60 seconds, from the raw signal) and a model confidence chart with the 60% threshold.
- Alerts, work orders, technician feedback, chat with the agent, new data, what-if (with charts of the edited features against all cycles and of how the predicted probabilities shift), experiments (accuracy against our models, k-means match per fault), the scheduled monitor's log, and a single-cycle view with where each sensor sits among all cycles and why the models predicted what they did.
- **Analytics:** pass/fail and risk breakdown, cumulative cost, a severity heatmap of every cycle, the leakage chart (random split vs unseen runs), model comparison, confusion matrices, sensor importance, two-cycle comparison, raw signals and a sensor explorer.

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
| `model.py` | Leak-free model comparison for each fault (saves `model_results.csv` for the analytics dashboard) |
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
| `dashboard.py` | Main Streamlit dashboard: fleet summary, live data feed and replay, alerts, chat, what-if, new data, experiments, single-cycle view, and the Analytics section |
| `analytics.py` | Analytics charts used in both dashboards: severity heatmap, cycle comparison and sensor explorer (from Alain's dashboard), risk breakdown, raw signals, model charts, and the live data feed (sensor ticker, one candlestick per cycle, model response) |
| `dashboard1.py` | Analytics dashboard (by Alain): fleet charts, pass/fail and risk breakdown, raw 60-second sensor signals, leakage and model comparison, confusion matrices, sensor importance, noise and sensor exploration |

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
streamlit run ../dashboard1.py --server.port 8503  # analytics dashboard
python3 ../scheduled_monitor.py --every 60         # scheduled checks, one cycle a minute (hourly by default)
```

To send alerts by email, set the Power Automate flow URL first: `export ALERT_WEBHOOK_URL="https://..."`. Treat that URL like a password and never commit it.

For the local model, install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:7b`.

To rebuild the features from scratch, download the raw files from UCI into `condition+monitoring+of+hydraulic+systems/`, then run `python3 hydraulic_aggregate.py "condition+monitoring+of+hydraulic+systems"` from the repo root. The raw sensor files are not in this repo because of their size.

Never commit an API key. The scripts read it from the `GEMINI_API_KEY` environment variable.
