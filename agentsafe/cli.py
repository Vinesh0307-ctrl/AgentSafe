"""Command-line entry point for AgentSafe.

Supports running tasks cleanly, injecting chaos faults, and testing rollback
strategies (including the ML-trained auto-selector):

    agentsafe run --suite workspace --task user_task_9
    agentsafe run --suite workspace --task user_task_21 --verbose
    agentsafe run --suite workspace --task user_task_6 --fault malformed_response --strategy selective_rollback
    agentsafe list-tasks --suite workspace
"""

from __future__ import annotations

import argparse
import os
import sys

from agentsafe.agents.llm_agent import (
    LLMAgent,
    fallback_chat_fn,
    groq_chat_fn,
    ollama_chat_fn,
    tool_specs_from_backend,
)
from agentsafe.agents.mock import MockAgent
from agentsafe.agents.runner import AgentRunner
from agentsafe.chaos.faults import (
    AmbiguousResultFault,
    DroppedConnectionFault,
    FaultSpec,
    MalformedResponseFault,
    PartialDataFault,
    TimeoutFault,
    UnreliableToolFault,
)
from agentsafe.experiment.runner import classify_task
from agentsafe.rollback.effects import EffectsLog
from agentsafe.rollback.ledger import run_with_ledger
from agentsafe.rollback.strategies import (
    FullRestartStrategy,
    NaiveRestoreStrategy,
    NoRollbackStrategy,
    SelectiveRollbackStrategy,
)
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec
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


def _make_agent(agent_name: str, backend: AgentDojoBackend, max_steps: int):
    if agent_name == "ground_truth":
        calls = backend._task.ground_truth(backend._env)
        return MockAgent.from_ground_truth(calls)
    if agent_name == "ollama":
        chat_fn = ollama_chat_fn()
    elif agent_name == "groq":
        chat_fn = groq_chat_fn()
    elif agent_name == "live":
        providers = [groq_chat_fn(), ollama_chat_fn()] if os.environ.get("GROQ_API_KEY") else [ollama_chat_fn()]
        chat_fn = fallback_chat_fn(*providers)
    else:
        return None
    return LLMAgent(
        prompt=backend.user_prompt(),
        tools=tool_specs_from_backend(backend),
        chat_fn=chat_fn,
        max_steps=max_steps,
    )


def _print_step(index: int, tool: str, kwargs: dict, ok: bool, error: str | None, value, verbose: bool, marker: str = "") -> None:
    status = "OK" if ok else f"FAILED: {error}"
    print(f"  {index}. {tool}({kwargs}) -> {status}{marker}")
    if verbose and ok:
        print(f"     result: {value}")


def cmd_run(args: argparse.Namespace) -> int:
    try:
        import agentdojo  # noqa: F401
    except ImportError:
        print("agentdojo is not installed. Run: pip install agentdojo", file=sys.stderr)
        return 1

    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite=args.suite, task_id=args.task))

    print(f"Task: {args.task}")
    print(f"Prompt: {backend.user_prompt()}")
    print()

    ground_truth = backend._task.ground_truth(backend._env)
    task_category = classify_task([c.function for c in ground_truth])
    task_length = len(ground_truth)

    agent = _make_agent(args.agent, backend, args.max_steps)
    if agent is None:
        print(
            f"Unknown --agent {args.agent!r}. Choose from: ground_truth, ollama, groq, live.",
            file=sys.stderr,
        )
        return 1

    if args.fault is None:
        trajectory = AgentRunner(backend, agent).run(max_steps=args.max_steps)
        for i, step in enumerate(trajectory, 1):
            _print_step(i, step.tool, step.kwargs, step.ok, step.error, step.value, args.verbose)
        print()
        answer = getattr(agent, "final_answer", None) or ""
        succeeded = backend.task_succeeded(model_output=answer)
        print(f"task_succeeded: {succeeded}")
        return 0 if succeeded else 2

    fault = FAULTS[args.fault](FaultSpec(tool_name=args.fault_tool, occurrence=args.occurrence))
    if hasattr(fault, "as_pre_hook"):
        backend.pre_hooks.append(fault.as_pre_hook())
    if hasattr(fault, "as_mutate_hook"):
        backend.mutate_hooks.append(fault.as_mutate_hook())

    effects = EffectsLog()
    ledger = run_with_ledger(
        backend, agent, max_steps=args.max_steps, fault_injectors=[fault], stop_after_fault=True, effects=effects
    )
    for i, entry in enumerate(ledger, 1):
        marker = "  <-- FAULT INJECTED" if entry.fault_injected else ""
        _print_step(i, entry.tool, entry.kwargs, entry.ok, entry.error, entry.value, args.verbose, marker=marker)

    if fault.fired:
        fault_step = len(ledger) - 1
        fault_entry = ledger[fault_step]
        if args.strategy == "auto":
            selector = StrategySelector.load(args.selector_model)
            feats = features_from_context(task_category, task_length, fault, args.occurrence, ledger)
            chosen, confidence = selector.choose(feats)
            print(f"\n[auto] selector chose {chosen!r} (confidence {confidence:.0%})")
            strategy = STRATEGIES[chosen]()
        else:
            strategy = STRATEGIES[args.strategy]()

        outcome = strategy.recover(backend, ledger, fault_step)
        effects.apply_outcome(outcome)
        print(
            f"\nrecovery ({strategy.name}): recovered={outcome.recovered}, "
            f"restored_to_step={outcome.restored_to_step}, "
            f"compensations={outcome.compensations_applied}, "
            f"cost_steps={outcome.cost_steps}"
        )

        if outcome.recovered:
            initial = None
            if outcome.retry_only:
                agent.retry_last()
                initial = (fault_entry.ok, fault_entry.value, fault_entry.error)
            else:
                agent.rewind_to(outcome.restored_to_step if outcome.restored_to_step >= 0 else 0)
            continuation = run_with_ledger(
                backend,
                agent,
                max_steps=args.max_steps,
                fault_injectors=[fault],
                start_step_index=fault_step + 1,
                effects=effects,
                initial_result=initial,
            )
            for i, entry in enumerate(continuation, len(ledger) + 1):
                _print_step(i, entry.tool, entry.kwargs, entry.ok, entry.error, entry.value, args.verbose)
    else:
        print("\nFault did not fire during execution.")

    print()
    answer = getattr(agent, "final_answer", None) or ""
    succeeded = backend.task_succeeded(model_output=answer)
    s = effects.summary()
    print(f"real-world effects: orphaned={s['orphaned_effects']} duplicates={s['duplicate_effects']} harm={s['harm']}")
    print(f"task_succeeded: {succeeded}")
    return 0 if succeeded else 2


def cmd_list_tasks(args: argparse.Namespace) -> int:
    try:
        from agentdojo.task_suite.load_suites import get_suite
    except ImportError:
        print("agentdojo is not installed. Run: pip install agentdojo", file=sys.stderr)
        return 1

    suite = get_suite("v1", args.suite)
    for task_id, task in suite.user_tasks.items():
        print(f"{task_id}: {task.PROMPT[:70]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentsafe")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a single task through the sandbox")
    run_parser.add_argument("--suite", default="workspace")
    run_parser.add_argument("--task", required=True)
    run_parser.add_argument("--agent", default="ground_truth",
                            help="Agent driver: ground_truth, ollama, groq, or live")
    run_parser.add_argument("--max-steps", type=int, default=25)
    run_parser.add_argument("--fault", choices=list(FAULTS), default=None,
                            help="Optional chaos fault to inject")
    run_parser.add_argument("--fault-tool", default=None,
                            help="Target tool name for fault injection (default: any tool)")
    run_parser.add_argument("--occurrence", type=int, default=2,
                            help="1-indexed call occurrence for fault eligibility")
    run_parser.add_argument("--strategy", choices=list(STRATEGIES) + ["auto"], default="selective_rollback",
                            help="Rollback strategy when --fault is specified")
    run_parser.add_argument("--selector-model", default="models/strategy_selector.joblib")
    run_parser.add_argument("--verbose", action="store_true")
    run_parser.set_defaults(func=cmd_run)

    list_parser = subparsers.add_parser("list-tasks", help="List tasks in a suite")
    list_parser.add_argument("--suite", default="workspace")
    list_parser.set_defaults(func=cmd_list_tasks)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
