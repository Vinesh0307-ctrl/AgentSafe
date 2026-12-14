"""Train and honestly evaluate the rollback auto-selector.

    pip install scikit-learn
    python scripts/train_selector.py
    python scripts/train_selector.py --data data/ml_live.csv --model-out models/live_selector.joblib

Evaluation is LEAVE-ONE-TASK-OUT: the model is tested on tasks it never saw
(every task contributes many rows, so a random split would leak and flatter
the model). Besides label accuracy, each method is scored on what following
its advice would have PRODUCED: task success, real-world harm and wasted
effort of the strategy it picked, taken from the logged runs.

The baselines matter as much as the model. If the model does not beat
"just use the majority label for this fault family", it has learned nothing
beyond a one-line rule -- a legitimate result, and worth reporting as such.
"""

import argparse
import csv
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from agentsafe.selector import CATEGORICAL, NUMERIC, StrategySelector

STRATEGIES = ["no_rollback", "selective_rollback", "naive_restore", "full_restart"]


def load_rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def to_features(r: dict) -> dict:
    d = {k: r[k] for k in CATEGORICAL}
    d.update({k: int(r[k]) for k in NUMERIC})
    return d


def majority(labels: list[str]) -> str:
    return Counter(labels).most_common(1)[0][0]


def make_tree():
    return make_pipeline(
        DictVectorizer(sparse=False),
        DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=0),
    )


def make_forest():
    return make_pipeline(
        DictVectorizer(sparse=False),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=0),
    )


def evaluate(rows: list[dict], picks: list[str]) -> dict:
    n = len(rows)
    return {
        "exact": sum(p == r["best_strategy"] for r, p in zip(rows, picks)) / n,
        "tie_aware": sum(p in r["tied_strategies"].split("|") for r, p in zip(rows, picks)) / n,
        "success": sum(int(r[f"ok_{p}"]) for r, p in zip(rows, picks)) / n,
        "harm": sum(int(r[f"harm_{p}"]) for r, p in zip(rows, picks)) / n,
        "cost": sum(int(r[f"cost_{p}"]) for r, p in zip(rows, picks)) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/ml_dataset.csv")
    parser.add_argument("--model-out", default="models/strategy_selector.joblib")
    args = parser.parse_args()

    rows = load_rows(args.data)
    n = len(rows)
    X = [to_features(r) for r in rows]
    y = [r["best_strategy"] for r in rows]
    groups = [r["task_id"] for r in rows]
    n_tasks = len(set(groups))
    print(f"{n} examples from {n_tasks} tasks")
    if n < 100 or n_tasks < 8:
        print("WARNING: very little data -- treat every number below as a rough indication only.")

    method_names = ["family_majority", "fault_type_majority", "decision_tree", "random_forest"]
    picks = {m: [None] * n for m in method_names}

    for train_idx, test_idx in LeaveOneGroupOut().split(np.arange(n), y, groups):
        y_tr = [y[i] for i in train_idx]
        overall = majority(y_tr)
        by_family, by_type = defaultdict(list), defaultdict(list)
        for i in train_idx:
            by_family[rows[i]["fault_family"]].append(y[i])
            by_type[rows[i]["fault_type"]].append(y[i])

        tree = make_tree().fit([X[i] for i in train_idx], y_tr)
        forest = make_forest().fit([X[i] for i in train_idx], y_tr)
        tree_p = tree.predict([X[i] for i in test_idx])
        forest_p = forest.predict([X[i] for i in test_idx])

        for k, i in enumerate(test_idx):
            fam, ft = rows[i]["fault_family"], rows[i]["fault_type"]
            picks["family_majority"][i] = majority(by_family[fam]) if by_family[fam] else overall
            picks["fault_type_majority"][i] = majority(by_type[ft]) if by_type[ft] else overall
            picks["decision_tree"][i] = tree_p[k]
            picks["random_forest"][i] = forest_p[k]

    table = {"oracle (best label, upper bound)": [r["best_strategy"] for r in rows]}
    for s in STRATEGIES:
        table[f"always {s}"] = [s] * n
    table.update(picks)

    print(f"\n{'method':36}{'exact':>7}{'tie-ok':>8}{'success':>9}{'harm':>7}{'cost':>7}")
    for name, p in table.items():
        m = evaluate(rows, p)
        print(f"{name:36}{100*m['exact']:>6.1f}%{100*m['tie_aware']:>7.1f}%"
              f"{100*m['success']:>8.1f}%{m['harm']:>7.2f}{m['cost']:>7.2f}")
    print("\nexact = matches the single best label | tie-ok = matches any strategy tied for best")
    print("success/harm/cost = what the picked strategy actually produced in the logged runs")

    # ---- final model on all data ----
    selector = StrategySelector.train(X, y)
    selector.save(args.model_out)
    print(f"\nSaved selector -> {args.model_out}")

    names = selector.pipeline.named_steps["dictvectorizer"].get_feature_names_out()
    imp = selector.pipeline.named_steps["randomforestclassifier"].feature_importances_
    print("\nTop features (random forest):")
    for name, v in sorted(zip(names, imp), key=lambda t: -t[1])[:10]:
        print(f"  {name:45}{v:.3f}")

    tree = make_tree().fit(X, y)
    print("\nDecision tree rules (human-readable, depth 4):")
    print(export_text(
        tree.named_steps["decisiontreeclassifier"],
        feature_names=list(tree.named_steps["dictvectorizer"].get_feature_names_out()),
    ))


if __name__ == "__main__":
    main()