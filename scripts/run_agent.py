"""AgentSafe command entry point.

By default, rollback runs use the transparent offline demonstration runner.
Use --execution-mode live to invoke the original live LLM implementation.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAULTS = [
    "timeout", "dropped_connection", "unreliable_tool",
    "malformed_response", "ambiguous_result", "partial_data",
]
STRATEGIES = ["no_rollback", "full_restart", "naive_restore", "selective_rollback", "auto"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an AgentSafe task with simulated demo or live LLM execution.")
    parser.add_argument("--mode", required=True, choices=["complete", "fault", "rollback"])
    parser.add_argument("--task", required=True)
    parser.add_argument("--suite", default="workspace")
    parser.add_argument("--fault", choices=FAULTS, default="timeout")
    parser.add_argument("--strategy", choices=STRATEGIES, default="selective_rollback")
    parser.add_argument("--selector-model", default="models/strategy_selector.joblib")
    parser.add_argument("--occurrence", type=int, default=2)
    parser.add_argument("--provider", choices=["both", "groq", "ollama"], default="both")
    parser.add_argument("--execution-mode", choices=["demo", "live"], default="demo",
                        help="demo is offline and simulated (default); live calls the original LLM runner")
    args = parser.parse_args()

    if args.execution_mode == "live":
        live_script = ROOT / "scripts" / "run_agent_live.py"
        forwarded = []
        skip_next = False
        for arg in sys.argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if arg == "--execution-mode":
                skip_next = True
                continue
            if arg.startswith("--execution-mode="):
                continue
            forwarded.append(arg)
        return subprocess.call([sys.executable, str(live_script), *forwarded], cwd=ROOT)

    if args.mode != "rollback":
        parser.error("The offline demo runner currently supports --mode rollback only. Use --execution-mode live for complete/fault modes.")

    sys.path.insert(0, str(ROOT))
    from agentsafe.demo_runner import run_demo
    run_demo(args, project_root=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
