"""Turns the raw sweep log into a labelled, ML-ready table.

    python scripts/build_ml_dataset.py
    python scripts/build_ml_dataset.py --in data/rollback_dataset.jsonl --out data/ml_dataset.csv

The sweep log has one row per (task, fault position, fault type, STRATEGY).
Here each (task, fault position, fault type) becomes ONE training example:
the features describe the situation when the fault hit, and the label is
the strategy that handled it best.

"Best" is a research choice, set in score() below -- lower tuple wins:
  1. the task must still succeed
  2. least real-world harm (orphaned + duplicated effects)
  3. sandbox state identical to a fault-free run (rollback fidelity)
  4. least effort wasted (steps discarded + steps redone)
  5. tie-break: least invasive strategy (no_rollback < selective < naive < full)
Change the order to test how sensitive the label is to your priorities.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

STRATEGY_EFFORT = {"no_rollback": 0, "selective_rollback": 1, "naive_restore": 2, "full_restart": 3}

FEATURES = [
    "task_category", "task_length", "fault_type", "fault_family", "fault_occurrence",
    "fault_step_index", "fault_tool", "fault_tool_reversibility",
    "pre_fault_steps", "pre_fault_reversible", "pre_fault_compensable", "pre_fault_irreversible",
]


def score(r: dict) -> tuple:
    return (
        0 if r["task_succeeded_after_recovery"] else 1,
        r["harm"],
        0 if r["state_matches_clean_run"] else 1,
        r["cost_steps"] + r["retry_steps"],
        STRATEGY_EFFORT[r["strategy"]],
    )


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default="data/rollback_dataset.jsonl")
    parser.add_argument("--out", default="data/ml_dataset.csv")
    parser.add_argument("--drop-all-fail", action="store_true",
                        help="drop situations where NO strategy succeeded (the agent could not do the "
                             "task at all, so the 'winner' only reflects cost). Recommended for live data.")
    args = parser.parse_args()

    rows = [r for r in load_rows(args.inp) if r["fault_fired"] and not r["crashed"]]
    groups: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        groups[(r["task_id"], r["fault_type"], r["fault_occurrence"])][r["strategy"]] = r

    strategies = list(STRATEGY_EFFORT)
    out_rows = []
    skipped = 0
    dropped_all_fail = 0
    for (task_id, fault_type, occ), by_s in groups.items():
        if set(by_s) != set(strategies):
            skipped += 1  # need every strategy for a fair comparison
            continue
        if args.drop_all_fail and not any(r["task_succeeded_after_recovery"] for r in by_s.values()):
            dropped_all_fail += 1
            continue
        ranked = sorted(by_s.values(), key=score)
        best = ranked[0]
        tied = [r["strategy"] for r in ranked if score(r)[:-1] == score(best)[:-1]]

        ex = {"task_id": task_id}
        ex.update({f: best[f] for f in FEATURES})
        ex["best_strategy"] = best["strategy"]
        ex["n_tied_best"] = len(tied)
        ex["tied_strategies"] = "|".join(sorted(tied))
        for s in strategies:
            ex[f"ok_{s}"] = int(by_s[s]["task_succeeded_after_recovery"])
            ex[f"harm_{s}"] = by_s[s]["harm"]
            ex[f"cost_{s}"] = by_s[s]["cost_steps"] + by_s[s]["retry_steps"]
        out_rows.append(ex)

    if not out_rows:
        print("No complete (task, fault, position) groups found. Did the sweep finish?")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    labels = Counter(r["best_strategy"] for r in out_rows)
    n = len(out_rows)
    print(f"Training examples: {n}   (incomplete groups skipped: {skipped}, "
          f"all-strategies-failed dropped: {dropped_all_fail})")
    print("\nLabel distribution:")
    for s, c in labels.most_common():
        print(f"  {s:20}{c:>6}  {100*c/n:5.1f}%")
    print(f"\nMajority-class baseline accuracy: {100*labels.most_common(1)[0][1]/n:.1f}%"
          "   <- an ML model must beat this to be useful")
    tied = sum(1 for r in out_rows if r["n_tied_best"] > 1)
    print(f"Examples where 2+ strategies tie for best: {tied} ({100*tied/n:.1f}%)")

    print("\nBest strategy by fault type:")
    table: dict[str, Counter] = defaultdict(Counter)
    for r in out_rows:
        table[r["fault_type"]][r["best_strategy"]] += 1
    for ft, c in sorted(table.items()):
        print(f"  {ft:20}" + "  ".join(f"{s}={c[s]}" for s in strategies))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()