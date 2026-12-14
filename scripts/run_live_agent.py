"""Run a LIVE, real LLM agent against AgentDojo tasks -- no ground truth
fed to it. This is the genuine test of autonomous multi-tool-call behavior:
the agent sees only the prompt and the tool list, and has to figure out the
sequence itself.

This is a standalone script, not a pytest test -- it costs real API calls
and its outcome depends on model behavior, which pytest assumes is
deterministic. Keep it separate so `pytest` runs stay fast, free, and
reproducible.

Usage:
    Put GROQ_API_KEY=your-key-here in a .env file in the project root, then:
    python scripts/run_live_agent.py --task user_task_9
    python scripts/run_live_agent.py --all          # every workspace task
    python scripts/run_live_agent.py --all --limit 5
"""

from __future__ import annotations

import argparse
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()  # reads .env in the current directory into os.environ, if present
except ImportError:
    pass  # python-dotenv not installed -- fall back to real environment variables only

from agentsafe.agents.llm_agent import (
    LLMAgent,
    fallback_chat_fn,
    groq_chat_fn,
    ollama_chat_fn,
    tool_specs_from_backend,
)
from agentsafe.agents.runner import AgentRunner
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec


def run_one(task_id: str, chat_fn, verbose: bool) -> dict:
    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id=task_id))

    agent = LLMAgent(
        prompt=backend.user_prompt(),
        tools=tool_specs_from_backend(backend),
        chat_fn=chat_fn,
        max_steps=15,
    )

    trajectory = AgentRunner(backend, agent).run()
    # getattr with a default so this still works if --agent ever points at
    # something other than LLMAgent (e.g. MockAgent, which has no final answer)
    final_text = getattr(agent, "final_answer", None) or ""
    succeeded = backend.task_succeeded(model_output=final_text)

    if verbose:
        print(f"\n--- {task_id} ---")
        print(f"Prompt: {backend.user_prompt()}")
        for i, step in enumerate(trajectory, 1):
            status = "OK" if step.ok else f"FAILED: {step.error}"
            print(f"  {i}. {step.tool}({step.kwargs}) -> {status}")
        if agent.final_answer:
            print(f"  final answer: {agent.final_answer}")
        print(f"  task_succeeded: {succeeded}")

    return {
        "task_id": task_id,
        "succeeded": succeeded,
        "num_steps": len(trajectory),
        "tools_used": sorted({s.tool for s in trajectory}),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", help="Run a single task id, e.g. user_task_9")
    parser.add_argument("--all", action="store_true", help="Run every workspace task")
    parser.add_argument("--limit", type=int, default=None, help="Cap how many tasks --all runs")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set. Put GROQ_API_KEY=your-key in a .env file "
              "in the project root (see .env.example), or set it as a real "
              "environment variable.", file=sys.stderr)
        return 1

    try:
        import openai  # noqa: F401
    except ImportError:
        print("The openai package is required (Groq's API is OpenAI-compatible). "
              "Run: pip install openai", file=sys.stderr)
        return 1

    if args.all:
        from agentdojo.task_suite.load_suites import get_suite
        suite = get_suite("v1", "workspace")
        task_ids = list(suite.user_tasks.keys())
        if args.limit:
            task_ids = task_ids[: args.limit]
    elif args.task:
        task_ids = [args.task]
    else:
        print("Pass --task <id> or --all", file=sys.stderr)
        return 1

    import time

    # Built ONCE, outside the loop -- this is what makes the "sticky
    # failover" actually stick across tasks instead of resetting each time.
    providers = [groq_chat_fn(model=args.model), ollama_chat_fn()]
    shared_chat_fn = fallback_chat_fn(*providers)

    results = []
    for i, task_id in enumerate(task_ids):
        if i > 0:
            time.sleep(3)  # space tasks out so we don't burst through the TPM budget
        try:
            results.append(run_one(task_id, shared_chat_fn, args.verbose))
        except Exception as e:
            print(f"  {task_id}: CRASHED -- {e}")
            results.append({"task_id": task_id, "succeeded": False, "crashed": str(e)})

    print("\n=== SUMMARY ===")
    succeeded = sum(1 for r in results if r.get("succeeded"))
    print(f"{succeeded}/{len(results)} tasks succeeded")
    for r in results:
        mark = "PASS" if r.get("succeeded") else "FAIL"
        print(f"  [{mark}] {r['task_id']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
