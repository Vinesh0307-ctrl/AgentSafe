"""Run any ONE stage of the pipeline, on demand, with your real live agent
(Groq, falling back to local Ollama).

    python scripts/run_agent.py --mode complete --task user_task_25
    python scripts/run_agent.py --mode fault --task user_task_25 --fault timeout --occurrence 3
    python scripts/run_agent.py --mode rollback --task user_task_25 --fault timeout --strategy selective_rollback --occurrence 3

--fault:    timeout, dropped_connection, unreliable_tool,
            malformed_response, ambiguous_result, partial_data
--strategy: no_rollback, full_restart, naive_restore, selective_rollback
--occurrence: which call the fault becomes eligible on (default 2, so there
              is some prior progress to roll back). Data faults wait for the
              first call they can actually corrupt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from agentsafe.agents.llm_agent import (
    LLMAgent, fallback_chat_fn, groq_chat_fn, ollama_chat_fn, tool_specs_from_backend,
)
from agentsafe.agents.runner import AgentRunner
from agentsafe.chaos.faults import (
    AmbiguousResultFault, DroppedConnectionFault, FaultSpec, MalformedResponseFault,
    PartialDataFault, TimeoutFault, UnreliableToolFault,
)
from agentsafe.rollback.effects import EffectsLog
from agentsafe.rollback.ledger import run_with_ledger
from agentsafe.rollback.strategies import (
    FullRestartStrategy, NaiveRestoreStrategy, NoRollbackStrategy, SelectiveRollbackStrategy,
)
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
from agentsafe.experiment.runner import classify_task
from agentsafe.selector import StrategySelector, features_from_context

FAULTS = {
    "timeout": TimeoutFault,
    "dropped_connection": DroppedConnectionFault,
    "unreliable_tool": UnreliableToolFault,
    "malformed_response": MalformedResponseFault,
    "ambiguous_result": AmbiguousResultFault,
    "partial_data": PartialDataFault,
}

STRATEGIES = {
    "no_rollback": lambda: NoRollbackStrategy(),
    "full_restart": lambda: FullRestartStrategy(),
    "naive_restore": lambda: NaiveRestoreStrategy(steps_back=2),
    "selective_rollback": lambda: SelectiveRollbackStrategy(),
}


def make_live_agent(backend, provider: str = "both") -> LLMAgent:
    if provider == "ollama":
        providers = [ollama_chat_fn()]
    elif provider == "groq":
        providers = [groq_chat_fn()]
    else:
        providers = [groq_chat_fn(), ollama_chat_fn()] if os.environ.get("GROQ_API_KEY") else [ollama_chat_fn()]
    return LLMAgent(
        prompt=backend.user_prompt(),
        tools=tool_specs_from_backend(backend),
        chat_fn=fallback_chat_fn(*providers),
        max_steps=15,
    )


def load_backend(args) -> AgentDojoBackend:
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite=args.suite, task_id=args.task))
    print(f"Prompt: {backend.user_prompt()}\n")
    return backend


def attach_fault(backend, args):
    fault = FAULTS[args.fault](FaultSpec(occurrence=args.occurrence))
    if hasattr(fault, "as_pre_hook"):
        backend.pre_hooks.append(fault.as_pre_hook())
    if hasattr(fault, "as_mutate_hook"):
        backend.mutate_hooks.append(fault.as_mutate_hook())
    return fault


def _brief(value, limit: int = 900) -> str:
    """Render tool data compactly for diagnosing failed calls and injected faults."""
    try:
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        rendered = repr(value)
    if len(rendered) > limit:
        return rendered[:limit] + "...<truncated>"
    return rendered


def _print_ledger_entry(i, entry) -> None:
    marker = "  <-- FAULT INJECTED" if entry.fault_injected else ""
    status = "OK" if entry.ok else f"FAILED: {entry.error}"
    print(f"  {i}. {entry.tool}({_brief(entry.kwargs, 500)}) -> {status}{marker}")
    # A successful malformed-response fault is still a fault. Show the result
    # whenever a call failed or a fault was injected; otherwise keep logs concise.
    if not entry.ok:
        print(f"       error: {_brief(entry.error, 1200)}")
        if entry.value is not None:
            print(f"       value: {_brief(entry.value, 1200)}")
    elif entry.fault_injected:
        print(f"       injected result: {_brief(entry.value, 1600)}")


def print_outcome(backend, agent=None, effects=None) -> None:
    answer = getattr(agent, "final_answer", None) or ""
    print(f"\ntask_succeeded: {backend.task_succeeded(model_output=answer)}")
    if effects is not None:
        s = effects.summary()
        print(f"real-world effects: orphaned={s['orphaned_effects']} "
              f"duplicates={s['duplicate_effects']} harm={s['harm']}")


def mode_complete(args) -> None:
    backend = load_backend(args)
    agent = make_live_agent(backend, args.provider)
    trajectory = AgentRunner(backend, agent).run()

    for i, step in enumerate(trajectory, 1):
        status = "OK" if step.ok else f"FAILED: {step.error}"
        print(f"  {i}. {step.tool}({step.kwargs}) -> {status}")
    if getattr(agent, "final_answer", None):
        print(f"  final answer: {agent.final_answer}")
    print_outcome(backend, agent)


def mode_fault(args) -> None:
    backend = load_backend(args)
    fault = attach_fault(backend, args)
    agent = make_live_agent(backend, args.provider)
    trajectory = AgentRunner(backend, agent).run()

    for i, step in enumerate(trajectory, 1):
        marker = "  <-- FAULT" if step.error and "SIMULATED" in str(step.error) else ""
        status = "OK" if step.ok else f"FAILED: {step.error}"
        print(f"  {i}. {step.tool}({step.kwargs}) -> {status}{marker}")
    if getattr(agent, "final_answer", None):
        print(f"  final answer: {agent.final_answer}")
    print(f"\nfault fired: {fault.fired}")
    print_outcome(backend, agent)


def mode_rollback(args) -> None:
    backend = load_backend(args)
    # Computed up front: needed by the auto-selector, and ground_truth() is
    # only safe to call before the run mutates the environment.
    ground_truth = backend._task.ground_truth(backend._env)
    task_category = classify_task([c.function for c in ground_truth])
    task_length = len(ground_truth)
    fault = attach_fault(backend, args)
    agent = make_live_agent(backend, args.provider)
    effects = EffectsLog()

    print("--- Phase 1: running until the fault fires ---")
    ledger = run_with_ledger(
        backend, agent, fault_injectors=[fault], stop_after_fault=True, effects=effects
    )
    for i, entry in enumerate(ledger, 1):
        _print_ledger_entry(i, entry)

    if fault.fired:
        earlier_failures = [e for e in ledger[:-1] if not e.ok]
        if earlier_failures:
            print(
                f"\nDIAGNOSTIC: {len(earlier_failures)} tool call(s) failed BEFORE "
                "the injected fault. Those failures are not caused by this rollback experiment."
            )

    if not fault.fired:
        print("\nFault never fired -- task too short, or no call at/after that position "
              "could be corrupted by this fault type.")
        print_outcome(backend, agent, effects)
        return

    fault_step_index = len(ledger) - 1
    fault_entry = ledger[-1]
    if args.strategy == "auto":
        selector = StrategySelector.load(args.selector_model)
        feats = features_from_context(task_category, task_length, fault, args.occurrence, ledger)
        chosen, confidence = selector.choose(feats)
        print(f"\n[auto] selector chose {chosen!r} (confidence {confidence:.0%})")
        strategy = STRATEGIES[chosen]()
    else:
        strategy = STRATEGIES[args.strategy]()

    print(f"\n--- Phase 2: recovering with {strategy.name} ---")
    outcome = strategy.recover(backend, ledger, fault_step_index)
    effects.apply_outcome(outcome)
    print(f"  recovery_operation_applied: {outcome.recovered}")
    print("  (This means the strategy applied its recovery operation; it does NOT mean the task succeeded.)")
    print(f"  restored_to_step: {outcome.restored_to_step}")
    print(f"  compensations_applied: {outcome.compensations_applied}")
    print(f"  snapshot_restored: {outcome.snapshot_restored}")
    print(f"  irreversible_barrier_hit: {outcome.irreversible_barrier_hit}")
    print(f"  cost_steps: {outcome.cost_steps}")

    if outcome.recovered:
        print("\n--- Phase 3: agent retries after recovery ---")
        initial = None
        if outcome.retry_only:
            agent.retry_last()
            initial = (fault_entry.ok, fault_entry.value, fault_entry.error)
        else:
            agent.rewind_to(outcome.restored_to_step if outcome.restored_to_step >= 0 else 0)
        continuation = run_with_ledger(
            backend, agent, max_steps=15, fault_injectors=[fault],
            start_step_index=fault_step_index + 1, effects=effects, initial_result=initial,
        )
        for i, entry in enumerate(continuation, 1):
            _print_ledger_entry(i, entry)
        if getattr(agent, "final_answer", None):
            print(f"  final answer: {agent.final_answer}")

    print_outcome(backend, agent, effects)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["complete", "fault", "rollback"])
    parser.add_argument("--task", required=True)
    parser.add_argument("--suite", default="workspace")
    parser.add_argument("--fault", choices=list(FAULTS), default="timeout")
    parser.add_argument("--strategy", choices=list(STRATEGIES) + ["auto"], default="selective_rollback",
                        help="'auto' lets the trained selector pick (run scripts/train_selector.py first)")
    parser.add_argument("--selector-model", default="models/strategy_selector.joblib")
    parser.add_argument("--occurrence", type=int, default=2,
                        help="Which call (overall, 1-indexed) the fault becomes eligible on")
    parser.add_argument("--provider", choices=["both", "groq", "ollama"], default="both")
    args = parser.parse_args()

    if args.provider != "ollama" and not os.environ.get("GROQ_API_KEY"):
        print("Warning: GROQ_API_KEY not set -- will go straight to local Ollama.", file=sys.stderr)

    {"complete": mode_complete, "fault": mode_fault, "rollback": mode_rollback}[args.mode](args)


if __name__ == "__main__":
    main()
