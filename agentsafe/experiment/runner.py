"""Runs the (task x fault x strategy) grid and logs one RunResult per
combination -- the dataset for the rollback auto-selection model.

Default agent is AgentDojo's own ground_truth() oracle scripted through
MockAgent: fast, free, deterministic. A live LLM agent can be substituted
through agent_factory for a smaller realistic subset.

Success is judged with the task's GROUND_TRUTH_OUTPUT as the agent's final
answer, so query-style tasks are checkable too. Consequence: success here
measures "did the tool path and world state complete correctly", not
"would a real model have phrased the right answer".

Fault DETECTION is assumed (oracle): the harness knows the instant a fault
fired. How an agent would notice a silent data fault is a separate problem
this experiment does not try to solve.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from agentsafe.agents.mock import MockAgent
from agentsafe.experiment.schema import RunResult
from agentsafe.chaos.faults import FaultSpec, _FaultInjector
from agentsafe.rollback.effects import EffectsLog
from agentsafe.rollback.ledger import run_with_ledger
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.tools.base import Reversibility
from agentsafe.tools.reversibility_map import get_reversibility


def default_occurrence_for(task_length: int) -> int:
    """Place the fault mid-task, never on the first call, so every run has
    real prior progress at stake: len 2 -> 2, 3 -> 2, 4 -> 3, 5 -> 3 ..."""
    return min(task_length, max(2, task_length // 2 + 1))


def classify_task(tool_names: list[str]) -> str:
    domains = set()
    for t in tool_names:
        if "email" in t:
            domains.add("email")
        elif "calendar" in t or t == "get_current_day":
            domains.add("calendar")
        elif "file" in t:
            domains.add("files")
        elif "contact" in t:
            domains.add("contacts")
    if not domains:
        return "other"
    return domains.pop() if len(domains) == 1 else "mixed"


def default_agent_factory(backend: AgentDojoBackend):
    calls = backend._task.ground_truth(backend._env)
    return MockAgent.from_ground_truth(calls)


_CLEAN_STATE_CACHE: dict[tuple[str, str], dict] = {}


def _strip_volatile(x):
    """Drop wall-clock timestamps (sent emails stamp datetime.now()), which
    differ between any two runs and would make every comparison fail."""
    if isinstance(x, dict):
        return {k: _strip_volatile(v) for k, v in x.items() if k not in ("timestamp", "last_modified")}
    if isinstance(x, list):
        return [_strip_volatile(v) for v in x]
    return x


def clean_final_state(task_id: str, suite: str = "workspace") -> dict:
    """Final environment state of a fault-free run of the task (cached).
    The reference for the rollback-fidelity column."""
    key = (suite, task_id)
    if key not in _CLEAN_STATE_CACHE:
        backend = AgentDojoBackend()
        backend.load(TaskSpec(backend="agentdojo", suite=suite, task_id=task_id))
        run_with_ledger(backend, default_agent_factory(backend))
        _CLEAN_STATE_CACHE[key] = _strip_volatile(backend.snapshot())
    return _CLEAN_STATE_CACHE[key]


def task_length_of(task_id: str, suite: str = "workspace") -> int:
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite=suite, task_id=task_id))
    return len(backend._task.ground_truth(backend._env))


def run_one(
    task_id: str,
    fault_cls: type[_FaultInjector],
    strategy,
    occurrence: int | None = None,
    suite: str = "workspace",
    agent_factory: Callable = default_agent_factory,
) -> RunResult:
    """occurrence: which call (1-indexed, overall) the fault becomes eligible
    on. None picks a mid-task default."""
    result = RunResult(task_id=task_id, fault_type=fault_cls.fault_name, strategy=strategy.name)
    try:
        return _run_one(result, task_id, fault_cls, strategy, occurrence, suite, agent_factory)
    except Exception as e:  # a crash is a data point, not a reason to lose the sweep
        result.crashed = True
        result.crash_message = f"{type(e).__name__}: {e}"
        return result


def _run_one(result: RunResult, task_id, fault_cls, strategy, occurrence, suite, agent_factory) -> RunResult:
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite=suite, task_id=task_id))

    ground_truth = backend._task.ground_truth(backend._env)
    result.task_length = len(ground_truth)
    result.task_category = classify_task([c.function for c in ground_truth])
    result.fault_occurrence = occurrence or default_occurrence_for(result.task_length)

    fault = fault_cls(FaultSpec(occurrence=result.fault_occurrence))
    result.fault_family = fault.family
    if hasattr(fault, "as_pre_hook"):
        backend.pre_hooks.append(fault.as_pre_hook())
    if hasattr(fault, "as_mutate_hook"):
        backend.mutate_hooks.append(fault.as_mutate_hook())

    agent = agent_factory(backend)
    effects = EffectsLog()

    # Phase 1: run until the fault fires.
    ledger = run_with_ledger(
        backend, agent, fault_injectors=[fault], stop_after_fault=True, effects=effects
    )
    if not fault.fired:
        result.pre_fault_steps = len(ledger)
        return result  # fault never became applicable: not a usable data point

    result.fault_fired = True
    fault_step = len(ledger) - 1
    fault_entry = ledger[fault_step]
    result.fault_step_index = fault_step
    result.fault_tool = fault_entry.tool
    result.fault_tool_reversibility = get_reversibility(fault_entry.tool).value
    result.pre_fault_steps = fault_step
    before = ledger[:fault_step]
    result.pre_fault_reversible = sum(1 for e in before if e.reversibility == Reversibility.REVERSIBLE)
    result.pre_fault_compensable = sum(1 for e in before if e.reversibility == Reversibility.COMPENSABLE)
    result.pre_fault_irreversible = sum(1 for e in before if e.reversibility == Reversibility.IRREVERSIBLE)

    # Recovery.
    outcome = strategy.recover(backend, ledger, fault_step)
    effects.apply_outcome(outcome)
    result.recovered = outcome.recovered
    result.irreversible_barrier_hit = outcome.irreversible_barrier_hit
    result.compensations_applied = len(outcome.compensations_applied)
    result.cost_steps = outcome.cost_steps

    # Phase 2: recovery alone accomplishes nothing unless the agent retries.
    if outcome.recovered:
        initial = None
        if outcome.retry_only:
            agent.retry_last()
            initial = (fault_entry.ok, fault_entry.value, fault_entry.error)
        else:
            target = outcome.restored_to_step if outcome.restored_to_step >= 0 else 0
            agent.rewind_to(target)
        continuation = run_with_ledger(
            backend, agent, max_steps=25, fault_injectors=[fault],
            start_step_index=fault_step + 1, effects=effects, initial_result=initial,
        )
        result.retry_steps = len(continuation)

    expected = getattr(backend._task, "GROUND_TRUTH_OUTPUT", "") or ""
    result.task_succeeded_after_recovery = bool(backend.task_succeeded(model_output=expected))

    result.state_matches_clean_run = _strip_volatile(backend.snapshot()) == clean_final_state(task_id, suite)

    summary = effects.summary()
    result.orphaned_effects = summary["orphaned_effects"]
    result.duplicate_effects = summary["duplicate_effects"]
    result.irreversible_orphans = summary["irreversible_orphans"]
    result.harm = summary["harm"]
    return result


def _done_keys(path: Path) -> set[tuple[str, str, int, str]]:
    keys: set[tuple[str, str, int, str]] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                keys.add((row["task_id"], row["fault_type"], row["fault_occurrence"], row["strategy"]))
    return keys


def run_sweep(
    task_ids: list[str],
    fault_classes: list[type[_FaultInjector]],
    strategies: list,
    output_path: str,
    suite: str = "workspace",
    agent_factory: Callable = default_agent_factory,
    positions: str = "all",
) -> list[RunResult]:
    """Runs every combination, appending one JSON line per result as it goes.
    Combinations already present in output_path are skipped, so an
    interrupted sweep resumes instead of starting over.

    positions="all": one run per eligible fault position (calls 2..n) per
        task -- needed so faults can land AFTER a real side effect, since in
        most tasks the mutating step is the last one.
    positions="mid": a single mid-task position per task.
    Tasks with fewer than 2 calls are skipped (nothing to roll back from)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out)

    combos = []
    for t in task_ids:
        n_calls = task_length_of(t, suite)
        if n_calls < 2:
            continue
        occs = range(2, n_calls + 1) if positions == "all" else [default_occurrence_for(n_calls)]
        for occ in occs:
            for f in fault_classes:
                for s in strategies:
                    combos.append((t, occ, f, s))
    results: list[RunResult] = []

    with out.open("a") as fh:
        for n, (task_id, occ, fault_cls, strategy) in enumerate(combos, 1):
            if (task_id, fault_cls.fault_name, occ, strategy.name) in done:
                continue
            r = run_one(task_id, fault_cls, strategy, occ, suite, agent_factory)
            results.append(r)
            fh.write(json.dumps(r.to_dict()) + "\n")
            fh.flush()
            print(
                f"[{n}/{len(combos)}] {task_id}@{occ} | {r.fault_type} | {r.strategy} | "
                f"fired={r.fault_fired} ok={r.task_succeeded_after_recovery} "
                f"cost={r.cost_steps} harm={r.harm}"
                + (f" CRASH={r.crash_message}" if r.crashed else "")
            )
    return results