"""Collect experiment data with a REAL LLM agent instead of the scripted
oracle -- the live counterpart of run_full_sweep.py.

    python scripts/run_live_sweep.py --provider ollama --faults all --positions all --dry-run
    python scripts/run_live_sweep.py --provider ollama --faults all --positions all --limit 2
    python scripts/run_live_sweep.py --provider ollama --faults all --positions all --limit 40

Each situation = (task, fault type, fault position). The agent runs once up
to the fault; all four strategies then branch from that identical point.

Resumable and chunkable: re-running the same command skips finished
situations and does up to --limit NEW ones, so you can work through the grid
in sessions. Crashed situations are not saved and get retried. The order is a
seeded shuffle, so any partial run is a random sample of the full grid.

Cost: one situation = 1 + 4 agent runs. Run with --limit 2 first and read the
timing line to see what the whole grid would cost on your machine.
"""

import argparse
import os
import random
import sys
from collections import defaultdict

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from agentdojo.task_suite.load_suites import get_suite

from agentsafe.agents.llm_agent import (
    LLMAgent, fallback_chat_fn, groq_chat_fn, ollama_chat_fn, tool_specs_from_backend,
)
from agentsafe.chaos.faults import (
    AmbiguousResultFault, DroppedConnectionFault, MalformedResponseFault,
    PartialDataFault, TimeoutFault, UnreliableToolFault,
)
from agentsafe.experiment.live_runner import run_live_sweep
from agentsafe.experiment.runner import default_occurrence_for, task_length_of
from agentsafe.rollback.strategies import (
    FullRestartStrategy, NaiveRestoreStrategy, NoRollbackStrategy, SelectiveRollbackStrategy,
)

FAULTS = {
    "timeout": TimeoutFault,
    "dropped_connection": DroppedConnectionFault,
    "unreliable_tool": UnreliableToolFault,
    "malformed_response": MalformedResponseFault,
    "ambiguous_result": AmbiguousResultFault,
    "partial_data": PartialDataFault,
}

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="data/live_dataset.jsonl")
parser.add_argument("--faults", default="malformed_response,partial_data,ambiguous_result,timeout",
                    help="comma list, or 'all' for all six (matches the mock-agent grid)")
parser.add_argument("--tasks", default=None, help="comma list of task ids (default: all with >=2 calls)")
parser.add_argument("--positions", choices=["mid", "all"], default="mid",
                    help="'all' = every fault position per task, like the mock-agent sweep")
parser.add_argument("--limit", type=int, default=None,
                    help="max NEW situations this run (re-run the same command to continue)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--provider", choices=["both", "groq", "ollama"], default="ollama")
parser.add_argument("--sleep", type=float, default=1.0, help="seconds between situations")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

fault_names = list(FAULTS) if args.faults == "all" else [f.strip() for f in args.faults.split(",") if f.strip()]
bad = [f for f in fault_names if f not in FAULTS]
if bad:
    sys.exit(f"Unknown fault(s) {bad}. Choose from {list(FAULTS)} or 'all'")

suite = get_suite("v1", "workspace")
task_ids = [t.strip() for t in args.tasks.split(",")] if args.tasks else list(suite.user_tasks.keys())

situations = []
for t in task_ids:
    n_calls = task_length_of(t)
    if n_calls < 2:
        continue
    occs = range(2, n_calls + 1) if args.positions == "all" else [default_occurrence_for(n_calls)]
    for occ in occs:
        for fn in fault_names:
            situations.append((t, FAULTS[fn], occ))

random.Random(args.seed).shuffle(situations)

strategies = [
    NoRollbackStrategy(),
    FullRestartStrategy(),
    NaiveRestoreStrategy(steps_back=2),
    SelectiveRollbackStrategy(),
]

chunk = min(len(situations), args.limit) if args.limit else len(situations)
runs = chunk * (1 + len(strategies))
print(f"Full grid: {len(situations)} situations. This run: up to {chunk} new "
      f"-> up to {runs} agent runs (roughly {runs * 3} LLM calls)")
if args.dry_run:
    for t, f, occ in situations[:15]:
        print(f"  {t}@{occ}  {f.fault_name}")
    if len(situations) > 15:
        print(f"  ... and {len(situations) - 15} more")
    sys.exit(0)

if args.provider != "ollama" and not os.environ.get("GROQ_API_KEY"):
    print("Warning: GROQ_API_KEY not set -- Groq will fail and Ollama will take over.", file=sys.stderr)

providers = {
    "both": [groq_chat_fn(), ollama_chat_fn()],
    "groq": [groq_chat_fn()],
    "ollama": [ollama_chat_fn()],
}[args.provider]

# Built ONCE so provider cooldown memory persists across the whole sweep.
shared_chat_fn = fallback_chat_fn(*providers)


def make_agent(backend):
    return LLMAgent(
        prompt=backend.user_prompt(),
        tools=tool_specs_from_backend(backend),
        chat_fn=shared_chat_fn,
        max_steps=15,
    )


rows = run_live_sweep(
    situations=situations, strategies=strategies, output_path=args.out,
    make_agent=make_agent, agent_label=args.provider, sleep_s=args.sleep, max_new=args.limit,
)

fired = [r for r in rows if r.fault_fired]
print(f"\nRows written this session: {len(rows)}  (fault fired in {len(fired)})")
if fired:
    print("\nPer-strategy summary (live agent, runs where the fault fired):")
    print(f"{'strategy':20}{'runs':>6}{'success%':>10}{'avg harm':>10}{'avg cost':>10}{'acted-on-corruption%':>22}")
    by = defaultdict(list)
    for r in fired:
        by[r.strategy].append(r)
    for name, rs in by.items():
        n = len(rs)
        print(f"{name:20}{n:>6}{100*sum(r.task_succeeded_after_recovery for r in rs)/n:>9.0f}%"
              f"{sum(r.harm for r in rs)/n:>10.2f}{sum(r.cost_steps for r in rs)/n:>10.2f}"
              f"{100*sum(r.acted_on_corruption for r in rs)/n:>21.0f}%")
print(f"\nData in {args.out}. Build the ML table with:")
print(f"  python scripts/build_ml_dataset.py --in {args.out} --out data/ml_live.csv --drop-all-fail")