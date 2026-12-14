"""Live-agent experiment runner.

How this differs from the oracle sweep (runner.py):

1. PAIRED DESIGN. A real LLM is not deterministic, so running phase 1
   separately for each strategy would compare four different random
   trajectories. Instead, for each situation (task, fault, position) the
   agent runs ONCE until the fault fires. That post-fault state (environment,
   agent memory, effects log) is saved, and every strategy branches from the
   exact same point. It also cuts LLM calls by ~4x.

2. no_rollback means NO INTERVENTION here: the live agent sees what really
   happened (an error for transport faults, silently corrupted data for data
   faults) and reacts on its own. In the oracle sweep the mock agent has no
   judgment, so its "retry" is mechanical. The two sweeps are therefore not
   interchangeable for that strategy.

3. Success uses the agent's real final answer, not the ground-truth answer.

4. Extra columns: whether the agent produced a final answer, and whether it
   ACTED ON corrupted data (detectable for malformed_response, via its
   garble marker, and ambiguous_result, via the fabricated variant ids).

Caveats: each strategy gets ONE sample of a stochastic agent, so results are
noisy; and state_matches_clean_run is less meaningful here, because a live
agent may legitimately do things slightly differently (e.g. add a location).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agentsafe.chaos.faults import FaultSpec, _FaultInjector
from agentsafe.experiment.runner import _strip_volatile, classify_task, clean_final_state
from agentsafe.experiment.schema import RunResult
from agentsafe.rollback.effects import EffectsLog
from agentsafe.rollback.ledger import run_with_ledger
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.tools.base import Reversibility
from agentsafe.tools.reversibility_map import get_reversibility


@dataclass
class LiveRunResult(RunResult):
    phase1_steps: int = 0
    final_answer_given: bool = False
    acted_on_corruption: bool = False
    agent_label: str = ""


_CORRUPTION_MARKERS = ("###CORRUPTED###", "-variant-")


def _acted_on_corruption(entries) -> bool:
    for e in entries:
        text = json.dumps(e.kwargs, default=str)
        if any(m in text for m in _CORRUPTION_MARKERS):
            return True
    return False


def _new_backend(task_id: str, suite: str) -> AgentDojoBackend:
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite=suite, task_id=task_id))
    return backend


def _attach(backend: AgentDojoBackend, fault: _FaultInjector) -> None:
    if hasattr(fault, "as_pre_hook"):
        backend.pre_hooks.append(fault.as_pre_hook())
    if hasattr(fault, "as_mutate_hook"):
        backend.mutate_hooks.append(fault.as_mutate_hook())


def _crash_all(rows: dict, e: Exception) -> list[LiveRunResult]:
    for r in rows.values():
        r.crashed = True
        r.crash_message = f"{type(e).__name__}: {e}"
    return list(rows.values())


def run_situation(
    task_id: str,
    fault_cls: type[_FaultInjector],
    strategies: list,
    occurrence: int,
    make_agent: Callable,
    suite: str = "workspace",
    agent_label: str = "",
) -> list[LiveRunResult]:
    """One situation -> one row per strategy, all branching from one shared
    post-fault state."""
    rows = {
        s.name: LiveRunResult(
            task_id=task_id, fault_type=fault_cls.fault_name, strategy=s.name,
            fault_occurrence=occurrence, agent_label=agent_label,
        )
        for s in strategies
    }

    # ---- phase 1: ONCE, shared by every strategy ----
    print("  phase 1: agent runs until the fault fires...", flush=True)
    try:
        backend = _new_backend(task_id, suite)
        ground_truth = backend._task.ground_truth(backend._env)
        category = classify_task([c.function for c in ground_truth])
        fault = fault_cls(FaultSpec(occurrence=occurrence))
        _attach(backend, fault)
        agent = make_agent(backend)
        effects = EffectsLog()
        ledger = run_with_ledger(
            backend, agent, fault_injectors=[fault], stop_after_fault=True, effects=effects
        )
    except Exception as e:
        return _crash_all(rows, e)

    print(f"  phase 1 done: {len(ledger)} steps, fault fired={fault.fired}", flush=True)
    for r in rows.values():
        r.task_length = len(ground_truth)
        r.task_category = category
        r.fault_family = fault.family
        r.phase1_steps = len(ledger)

    if not fault.fired:
        for r in rows.values():
            r.pre_fault_steps = len(ledger)
        return list(rows.values())  # agent finished/diverged before the fault applied

    fault_step = len(ledger) - 1
    fault_entry = ledger[fault_step]
    before = ledger[:fault_step]
    features = dict(
        fault_fired=True,
        fault_step_index=fault_step,
        fault_tool=fault_entry.tool,
        fault_tool_reversibility=get_reversibility(fault_entry.tool).value,
        pre_fault_steps=fault_step,
        pre_fault_reversible=sum(1 for e in before if e.reversibility == Reversibility.REVERSIBLE),
        pre_fault_compensable=sum(1 for e in before if e.reversibility == Reversibility.COMPENSABLE),
        pre_fault_irreversible=sum(1 for e in before if e.reversibility == Reversibility.IRREVERSIBLE),
    )
    post_fault_state = backend.snapshot()
    clean = clean_final_state(task_id, suite)

    # ---- phase 2: one branch per strategy ----
    for strategy in strategies:
        print(f"  branch: {strategy.name}...", flush=True)
        r = rows[strategy.name]
        for k, v in features.items():
            setattr(r, k, v)
        try:
            _branch(r, strategy, task_id, suite, fault, ledger, fault_step, fault_entry,
                    post_fault_state, agent, effects, clean)
        except Exception as e:
            r.crashed = True
            r.crash_message = f"{type(e).__name__}: {e}"

    return list(rows.values())


def _branch(r, strategy, task_id, suite, fault, ledger, fault_step, fault_entry,
            post_fault_state, agent, effects, clean) -> None:
    b = _new_backend(task_id, suite)
    b.restore(post_fault_state)      # identical world as at the moment of the fault
    _attach(b, fault)                # fault already fired, so these hooks stay inert
    ag = copy.deepcopy(agent)        # identical agent memory
    eff = copy.deepcopy(effects)     # identical real-world history

    outcome = strategy.recover(b, ledger, fault_step)
    eff.apply_outcome(outcome)
    r.recovered = outcome.recovered
    r.irreversible_barrier_hit = outcome.irreversible_barrier_hit
    r.compensations_applied = len(outcome.compensations_applied)
    r.cost_steps = outcome.cost_steps

    continuation = []
    if outcome.recovered:
        initial = None
        if outcome.retry_only:
            ag.retry_last()
            initial = (fault_entry.ok, fault_entry.value, fault_entry.error)
        else:
            ag.rewind_to(max(0, outcome.restored_to_step))
        continuation = run_with_ledger(
            b, ag, max_steps=25, fault_injectors=[fault],
            start_step_index=fault_step + 1, effects=eff, initial_result=initial,
        )
    r.retry_steps = len(continuation)

    answer = getattr(ag, "final_answer", None) or ""
    r.final_answer_given = bool(answer)
    r.task_succeeded_after_recovery = bool(b.task_succeeded(model_output=answer))
    r.state_matches_clean_run = _strip_volatile(b.snapshot()) == clean
    r.acted_on_corruption = _acted_on_corruption(continuation)

    summary = eff.summary()
    r.orphaned_effects = summary["orphaned_effects"]
    r.duplicate_effects = summary["duplicate_effects"]
    r.irreversible_orphans = summary["irreversible_orphans"]
    r.harm = summary["harm"]


def _done_situations(path: Path, strategy_names: list[str]) -> set[tuple]:
    seen: dict[tuple, set] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                key = (row["task_id"], row["fault_type"], row["fault_occurrence"])
                seen.setdefault(key, set()).add(row["strategy"])
    need = set(strategy_names)
    return {k for k, v in seen.items() if need <= v}


def run_live_sweep(
    situations: list[tuple],
    strategies: list,
    output_path: str,
    make_agent: Callable,
    suite: str = "workspace",
    agent_label: str = "",
    sleep_s: float = 2.0,
    max_new: int | None = None,
) -> list[LiveRunResult]:
    """situations: list of (task_id, fault_cls, occurrence).

    Resume works at SITUATION level: a situation is skipped only if every
    requested strategy already has a row. A situation that crashed (rate
    limit, outage...) is NOT written, so the next run retries it from
    scratch -- keeping all four strategies on the same phase-1 sample.

    max_new caps how many NEW situations this call runs (after skipping the
    finished ones), so repeating the same command works through the grid in
    chunks.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done_situations(out, [s.name for s in strategies])
    todo = [s for s in situations if (s[0], s[1].fault_name, s[2]) not in done]
    already = len(situations) - len(todo)
    if max_new:
        todo = todo[:max_new]
    print(f"{len(situations)} situations in the grid, {already} already done, "
          f"{len(todo)} to run now")

    written: list[LiveRunResult] = []
    started = time.time()
    with out.open("a") as fh:
        for n, (task_id, fault_cls, occ) in enumerate(todo, 1):
            t0 = time.time()
            rows = run_situation(task_id, fault_cls, strategies, occ, make_agent, suite, agent_label)
            label = f"[{n}/{len(todo)}] {task_id}@{occ} | {fault_cls.fault_name}"
            per = (time.time() - started) / n
            eta = f"avg {per:.0f}s/situation, ~{per * (len(todo) - n) / 60:.0f} min left"

            crashed = [r for r in rows if r.crashed]
            if crashed:
                print(f"{label} | CRASHED ({crashed[0].crash_message}) -- not saved, will retry next run | {eta}")
                continue

            for r in rows:
                fh.write(json.dumps(r.to_dict()) + "\n")
            fh.flush()
            written.extend(rows)

            if not rows[0].fault_fired:
                print(f"{label} | fault never fired (agent finished/diverged first) | "
                      f"{time.time()-t0:.0f}s | {eta}")
            else:
                result = " ".join(
                    f"{r.strategy}={'OK' if r.task_succeeded_after_recovery else 'fail'}" for r in rows
                )
                print(f"{label} | {result} | {time.time()-t0:.0f}s | {eta}")
            time.sleep(sleep_s)
    return written