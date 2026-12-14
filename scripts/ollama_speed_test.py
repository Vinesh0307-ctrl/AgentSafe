"""How fast is your Ollama for the calls the sweep actually makes?

    python scripts/ollama_speed_test.py
    python scripts/ollama_speed_test.py --also-thinking     # also time thinking ON (slow!)

Uses the same native endpoint and the same prompt + all 24 tool schemas as
the sweep. Two calls per mode: the first may include loading the model, the
second shows the warm speed.

What to look at: 'reply tok'. A tool-call decision needs ~50-100. If it is
in the hundreds or thousands, the model is still thinking.
"""

import argparse
import time

import httpx

from agentsafe.agents.llm_agent import tool_specs_from_backend
from agentsafe.sandbox.agentdojo_backend import AgentDojoBackend
from agentsafe.sandbox.base import TaskSpec

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="qwen3:4b")
parser.add_argument("--host", default="http://localhost:11434")
parser.add_argument("--num-ctx", type=int, default=6144)
parser.add_argument("--also-thinking", action="store_true")
args = parser.parse_args()

backend = AgentDojoBackend()
backend.load(TaskSpec(backend="agentdojo", suite="workspace", task_id="user_task_9"))
tools = [
    {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
    for t in tool_specs_from_backend(backend)
]

modes = [("think=False", False)]
if args.also_thinking:
    modes.append(("think=True", True))

for label, think in modes:
    for attempt in (1, 2):
        print(f"[{label}] call {attempt} starting...", flush=True)
        t0 = time.time()
        r = httpx.post(
            f"{args.host.rstrip('/')}/api/chat",
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": backend.user_prompt()}],
                "tools": tools,
                "stream": False,
                "think": think,
                "options": {"temperature": 0, "seed": 0, "num_ctx": args.num_ctx},
            },
            timeout=900.0,
        )
        r.raise_for_status()
        d = r.json()
        dt = time.time() - t0
        m = d.get("message", {}) or {}
        calls = m.get("tool_calls") or []
        decided = calls[0]["function"]["name"] if calls else "final answer"
        reply_tok = d.get("eval_count", 0)
        print(f"[{label}] call {attempt}: {dt:.0f}s | prompt {d.get('prompt_eval_count', '?')} tok, "
              f"reply {reply_tok} tok -> {decided}")
        if not think and isinstance(reply_tok, int) and reply_tok > 400:
            print("   WARNING: long reply with think=False -- thinking is probably still on. "
                  "Send me this output and your `ollama --version`.")