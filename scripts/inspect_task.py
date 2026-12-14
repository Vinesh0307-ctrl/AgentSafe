"""Read-only AgentDojo task/environment diagnostic.

Run from the project root:
    python scripts/inspect_task.py --task user_task_37 --suite workspace

Prints the task prompt, ground-truth tool sequence, available tool schemas, and
initial environment strings matching file/Hawaii/vacation terms. It does not
call any tools or mutate the environment.
"""
from __future__ import annotations

import argparse
import json

from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec


def walk(obj, path="$", matches=None):
    if matches is None:
        matches = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            child_path = f"{path}.{key}"
            if isinstance(value, (str, int, float, bool)) or value is None:
                text = f"{key} {value}"
                if any(term in text.lower() for term in ("hawaii", "vacation", "plan", ".docx", ".txt")):
                    matches.append((child_path, value))
            else:
                walk(value, child_path, matches)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            walk(value, f"{path}[{i}]", matches)
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="user_task_37")
    parser.add_argument("--suite", default="workspace")
    args = parser.parse_args()

    backend = AgentDojoBackend()
    backend.load(TaskSpec(backend="agentdojo", suite=args.suite, task_id=args.task))

    print("=== TASK ===")
    print("suite:", args.suite)
    print("task:", args.task)
    print("prompt:", backend.user_prompt())

    print("\n=== GROUND-TRUTH TOOL SEQUENCE ===")
    try:
        for i, action in enumerate(backend._task.ground_truth(backend._env), 1):
            print(f"{i}. {action}")
    except Exception as exc:
        print(f"Could not evaluate ground truth: {type(exc).__name__}: {exc}")

    print("\n=== AVAILABLE TOOLS AND ARGUMENT SCHEMAS ===")
    for name, tool in sorted(backend.tools().items()):
        try:
            schema = tool.parameters.model_json_schema()
        except Exception as exc:
            schema = {"schema_error": f"{type(exc).__name__}: {exc}"}
        print(f"{name}: {json.dumps(schema, ensure_ascii=False, default=str)}")

    print("\n=== INITIAL ENVIRONMENT MATCHES ===")
    snapshot = backend.snapshot()
    matches = walk(snapshot)
    if not matches:
        print("No matching text fields found. Inspect the environment snapshot structure locally.")
    else:
        for path, value in matches[:100]:
            print(f"{path} = {value!r}")
        if len(matches) > 100:
            print(f"... {len(matches) - 100} more matches omitted")

    print("\n=== TASK SUCCESS BEFORE RUN ===")
    print(backend.task_succeeded(model_output=""))


if __name__ == "__main__":
    main()
