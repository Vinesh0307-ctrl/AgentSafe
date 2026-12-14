"""Runs the full experiment grid and logs one JSON line per run.

    python scripts/run_full_sweep.py
    python scripts/run_full_sweep.py --out data/rollback_dataset.jsonl
    python scripts/run_full_sweep.py --positions mid        # smaller: one fault position per task

Grid: every workspace task with >=2 tool calls x every eligible fault
position (call 2..n) x 6 fault types x 4 strategies. Uses the ground-truth
oracle agent, so it is fast, free and deterministic.

Safe to interrupt and re-run: finished combinations in --out are skipped.
"""

import argparse
from collections import defaultdict

from agentdojo.task_suite.load_suites import get_suite

from agentsafe.chaos.faults import (
    AmbiguousResultFault, DroppedConnectionFault, MalformedResponseFault,
    PartialDataFault, TimeoutFault, UnreliableToolFault,
)
from agentsafe.experiment.runner import run_sweep
from agentsafe.rollback.strategies import (
    FullRestartStrategy, NaiveRestoreStrategy, NoRollbackStrategy, SelectiveRollbackStrategy,
)

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="data/rollback_dataset.jsonl")
parser.add_argument("--positions", choices=["all", "mid"], default="all")
parser.add_argument("--limit-tasks", type=int, default=None, help="only the first N tasks (for a quick trial)")
args = parser.parse_args()

suite = get_suite("v1", "workspace")
task_ids = list(suite.user_tasks.keys())
if args.limit_tasks:
    task_ids = task_ids[: args.limit_tasks]

fault_classes = [
    TimeoutFault, DroppedConnectionFault, UnreliableToolFault,
    MalformedResponseFault, AmbiguousResultFault, PartialDataFault,
]
strategies = [
    NoRollbackStrategy(),
    FullRestartStrategy(),
    NaiveRestoreStrategy(steps_back=2),
    SelectiveRollbackStrategy(),
]

results = run_sweep(
    task_ids=task_ids, fault_classes=fault_classes, strategies=strategies,
    output_path=args.out, positions=args.positions,
)

fired = [r for r in results if r.fault_fired]
print(f"\nNew runs this session: {len(results)}  (fault actually fired in {len(fired)})")
print(f"Crashed: {sum(1 for r in results if r.crashed)}")
print("\nPer-strategy summary (runs where the fault fired):")
print(f"{'strategy':20}{'runs':>6}{'success%':>10}{'clean-state%':>14}{'avg cost':>10}{'avg harm':>10}")
by = defaultdict(list)
for r in fired:
    by[r.strategy].append(r)
for name, rows in by.items():
    n = len(rows)
    print(f"{name:20}{n:>6}{100*sum(r.task_succeeded_after_recovery for r in rows)/n:>9.0f}%"
          f"{100*sum(r.state_matches_clean_run for r in rows)/n:>13.0f}%"
          f"{sum(r.cost_steps for r in rows)/n:>10.2f}{sum(r.harm for r in rows)/n:>10.2f}")
print(f"\nDataset written to {args.out}")