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
- Alerts at three levels (HIGH, MEDIUM, LOW). Code sets the level and recipients; the agent writes the message. Repeat alerts are suppressed for 15 cycles.
- Guardrails check every answer in code: they add missing caveats, remove accumulator values, and send the alert if the model only claimed to send it.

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
```

For the local model, install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:7b`.

To rebuild the features from scratch, download the raw files from UCI into `condition+monitoring+of+hydraulic+systems/`, then run `python3 hydraulic_aggregate.py "condition+monitoring+of+hydraulic+systems"` from the repo root. The raw sensor files are not in this repo because of their size.

Never commit an API key. The scripts read it from the `GEMINI_API_KEY` environment variable.
