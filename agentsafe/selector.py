"""The rollback auto-selector: given what is known at the moment a fault
hits, pick the rollback strategy expected to handle it best.

Trained on the table produced by scripts/build_ml_dataset.py. The features
here are exactly that table's feature columns, and every one of them is
available at fault time -- nothing from the future leaks in.

Requires scikit-learn (pip install scikit-learn).
"""

from __future__ import annotations

from pathlib import Path

from agentsafe.tools.base import Reversibility
from agentsafe.tools.reversibility_map import get_reversibility

CATEGORICAL = [
    "task_category", "fault_type", "fault_family", "fault_tool", "fault_tool_reversibility",
]
NUMERIC = [
    "task_length", "fault_occurrence", "fault_step_index", "pre_fault_steps",
    "pre_fault_reversible", "pre_fault_compensable", "pre_fault_irreversible",
]
FEATURE_KEYS = CATEGORICAL + NUMERIC


def features_from_context(task_category: str, task_length: int, fault, fault_occurrence: int, ledger) -> dict:
    """Build the feature dict from a live run, at the moment the fault hit.
    `ledger` is the phase-1 ledger; its last entry is the faulted step."""
    fault_step = len(ledger) - 1
    entry = ledger[fault_step]
    before = ledger[:fault_step]
    return {
        "task_category": task_category,
        "task_length": task_length,
        "fault_type": fault.fault_name,
        "fault_family": fault.family,
        "fault_occurrence": fault_occurrence,
        "fault_step_index": fault_step,
        "fault_tool": entry.tool,
        "fault_tool_reversibility": get_reversibility(entry.tool).value,
        "pre_fault_steps": fault_step,
        "pre_fault_reversible": sum(1 for e in before if e.reversibility == Reversibility.REVERSIBLE),
        "pre_fault_compensable": sum(1 for e in before if e.reversibility == Reversibility.COMPENSABLE),
        "pre_fault_irreversible": sum(1 for e in before if e.reversibility == Reversibility.IRREVERSIBLE),
    }


class StrategySelector:
    def __init__(self, pipeline) -> None:
        self.pipeline = pipeline

    @classmethod
    def train(cls, feature_dicts: list[dict], labels: list[str], seed: int = 0) -> "StrategySelector":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.pipeline import make_pipeline

        pipeline = make_pipeline(
            DictVectorizer(sparse=False),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed),
        )
        pipeline.fit(feature_dicts, labels)
        return cls(pipeline)

    def choose(self, features: dict) -> tuple[str, float]:
        """Returns (strategy name, the model's confidence in it)."""
        proba = self.pipeline.predict_proba([features])[0]
        best = int(proba.argmax())
        return str(self.pipeline.classes_[best]), float(proba[best])

    def save(self, path: str) -> None:
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, p)

    @classmethod
    def load(cls, path: str) -> "StrategySelector":
        import joblib

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"No trained selector at {p}. Run: python scripts/train_selector.py")
        return cls(joblib.load(p))