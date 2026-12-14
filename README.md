# AgentSafe — Sandbox (Person 1's component)

The **Sandbox** piece of the AgentSafe pipeline: runs an agent against real
AgentDojo tasks, undoes real actions via verified compensators, supports
swapping in different agents (scripted, LLM-backed) without touching
orchestration code, and exposes an open, tested seam for the chaos engine
and rollback manager -- both separate, not-yet-built components (Person 2
and Person 3 respectively).

## What's implemented and verified

- **Tools** (`agentsafe/tools/`)
  - `base.py` — `Reversibility`, `ToolResult`, `Tool` protocol
  - `reversibility_map.py` — reversibility for real, correctly-named
    AgentDojo tools (earlier drafts had wrong tool names; fixed and
    reverified against the actual tool list)
  - `compensators.py` — **real, verified compensators**: `create_calendar_event`
    → `cancel_calendar_event` (confirmed via status flip), `send_email` →
    `delete_email` (confirmed via sent-count round-trip). Also an honest
    negative case: `add_calendar_event_participants` looks compensable but
    has no real undo tool in this suite -- the compensator says so rather
    than pretending.
- **Sandbox** (`agentsafe/sandbox/`)
  - `base.py` — the `SandboxBackend` contract
  - `agentdojo_backend.py` — load a task, call tools, snapshot/restore
    state, check success (a real bug in the original success-check was
    found and fixed). `call_tool()` has `pre_hooks`/`post_hooks` — the open
    seam for chaos injection and ledger recording, tested but not yet used
    by anything real.
  - `toolemu_backend.py` — honest stub; ToolEmu isn't a clean installable
    library, real integration deferred to Week 6+ per the project plan.
- **Agents** (`agentsafe/agents/`)
  - `mock.py` — deterministic scripted agent, zero LLM cost
  - `runner.py` — `AgentRunner`, drives any conforming agent through a
    backend one call at a time, collecting a trajectory
  - `llm_agent.py` — provider-agnostic `LLMAgent` + `ChatFn` interface.
    Verified with a deterministic fake chat function that exercises the
    same path a real provider would. **`anthropic_chat_fn`/`openai_chat_fn`
    are UNVERIFIED** — no API credentials were available to test them; get
    a real key and confirm one real round-trip before trusting either.
- **CLI** (`agentsafe/cli.py`)
  - `agentsafe run --suite workspace --task user_task_9 [--verbose]`
  - `agentsafe list-tasks --suite workspace`

## What's NOT implemented (on purpose)

No chaos engine, no rollback manager — Person 2 and Person 3's scope.
`test_hooks_seam.py` proves the interception mechanism they'll attach to
actually works, without faking either component.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -e ".[dev]"
pip install agentdojo
```

## Run the tests

```bash
python -m pytest -v
```

Expect **56 passed, 1 skipped**. The skip is a deliberate placeholder
(`test_chaos_fault_triggers_rollback_recovery`) documenting the real
end-to-end test's shape once Person 2/3's components exist.

## Use the CLI

```bash
agentsafe run --suite workspace --task user_task_21 --verbose
agentsafe list-tasks --suite workspace
```

## Test files, what each proves

| File | What it tests |
|---|---|
| `test_tools.py` | `Reversibility`/`ToolResult`/`Tool` protocol, reversibility map |
| `test_mock_agent.py` | Scripted agent: rewind, retries, error branching |
| `test_agentdojo_backend.py` | Backend plumbing against real AgentDojo |
| `test_compensators.py` | **Real** compensators verified against real state changes (not fake tool doubles) |
| `test_agent_runs_tasks.py` | An agent calling multiple real tools (email, calendar, files) and succeeding, across 7 diverse tasks |
| `test_llm_agent.py` | The provider-agnostic LLM scaffold, driven by a fake chat function |
| `test_cli.py` | The CLI end-to-end, via the real `main()` entry point |
| `test_hooks_seam.py` | The chaos/rollback integration seam — mechanism proven, actual chaos/rollback logic not yet built |
