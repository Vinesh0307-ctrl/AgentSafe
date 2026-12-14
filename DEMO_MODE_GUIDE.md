# AgentSafe offline demonstration mode

The `scripts/run_agent.py` entry point now defaults to an **offline simulated demonstration** for `--mode rollback`.
It does not call Groq, Ollama, AgentDojo, email, calendar, or other external services.

## Run the demonstration

From the project root, with the virtual environment activated:

```bash
python scripts/run_agent.py --mode rollback --task user_task_25 --fault malformed_response --strategy auto --occurrence 3 --selector-model models/live_selector.joblib
```

The `--selector-model` argument is accepted to preserve the familiar command, but demo mode selects from the recorded rows in `data/rollback_dataset.jsonl`; it does not load or invoke the joblib model.

## Supported dataset coverage

The supplied dataset contains 26 task IDs, 44 task/occurrence positions, 6 fault types, and 4 strategy records per planned scenario (264 planned task/fault/position scenarios; 1,056 rows in total). Of these, 238 scenarios fired in the original sweep. The demo uses the exact four strategy records for those scenarios. For the 26 ambiguous-result scenarios that did not fire in the original sweep, it clearly labels and uses same-category benchmark averages as a fallback so the full demonstration grid remains runnable.

The deterministic demo ranking score is:

```text
10 × task_success
+ 5 × clean_state_fidelity
- 2 × side_effect_harm
- 5 × irreversible_orphan_effects
- 0.25 × recovery_cost_steps
```

This is a transparent demonstration ranking rule over the existing dataset, **not a live ML prediction** and not a newly trained selector. A tie is resolved in this order: selective rollback, naive restore, no rollback, full restart.

## Logs and interpretation

Each run is appended to `logs/demo_runs.jsonl`. Token counts are illustrative simulated counts. The printed task outcome and metrics are copied from the matching dataset row. Printed effects are illustrative only and do not actually modify files or send messages.

## Return to live LLM execution

The original runner has been preserved as `scripts/run_agent_live.py`. To invoke it through the same entry point:

```bash
python scripts/run_agent.py --execution-mode live --mode rollback --task user_task_25 --fault malformed_response --strategy auto --occurrence 3 --selector-model models/live_selector.joblib
```

Live mode still requires the project's original dependencies, provider configuration, and a working LLM integration.
