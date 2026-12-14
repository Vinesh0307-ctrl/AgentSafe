"""Provider-agnostic LLM agent scaffold.

The point: AgentRunner (and everything built on top of it later -- chaos
engine, rollback manager) only ever calls next_call(). It doesn't know or
care whether the agent behind that call is MockAgent, a real Anthropic-
backed agent, or a real OpenAI-backed agent. Swapping providers means
writing one small ChatFn, not touching orchestration code.

VERIFICATION STATUS: LLMAgent itself is verified in
tests/test_llm_agent.py, driven by FakeChatFn -- a deterministic stand-in
that exercises the exact same interface a real provider adapter would.

The two provider adapters at the bottom (anthropic_chat_fn, openai_chat_fn)
are NOT verified against a real API in this environment -- no credentials
are available here. Treat them as a starting skeleton, not proven code.
Before trusting either for a real experiment: get a real API key, run one
task through it, and confirm the tool-calling round-trip actually works --
the same way agentdojo_backend.py's methods were each verified individually
before being trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from agentsafe.agents.mock import ScriptedCall
import json
import os
import re
import time


@dataclass
class ToolSpec:
    """Provider-agnostic description of one callable tool, built from a
    real AgentDojo Function via tool_specs_from_backend() below."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class LLMToolCall:
    tool: str
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMFinalAnswer:
    text: str


class ChatFn(Protocol):
    """The one thing a provider adapter must implement: given the task
    prompt, the available tools, and the trajectory so far, decide the next
    tool call, or give a final answer."""

    def __call__(
        self, prompt: str, tools: list[ToolSpec], trajectory: list[dict]
    ) -> "LLMToolCall | LLMFinalAnswer": ...


class LLMAgent:
    """Drives a task via a pluggable chat_fn instead of a fixed script.

    Satisfies the same next_call(last_result_ok) shape MockAgent does, so
    AgentRunner works completely unchanged with either one.
    """

    def __init__(
        self,
        prompt: str,
        tools: list[ToolSpec],
        chat_fn: ChatFn,
        max_steps: int = 25,
    ) -> None:
        self.prompt = prompt
        self.tools = tools
        self.chat_fn = chat_fn
        self.max_steps = max_steps
        self.trajectory: list[dict] = []
        self.final_answer: str | None = None
        self._done = False

    def retry_last(self) -> None:
        """No-op for an LLM agent: its history already contains the failed
        step and its error, so on the next call the model itself decides how
        to react -- exactly the behavior the no_rollback baseline measures."""
        return None

    def rewind_to(self, step: int) -> None:
        """Called by the rollback manager after restoring a checkpoint.

        LLMAgent has no fixed script to rewind a cursor through -- its
        "memory" IS self.trajectory, since chat_fn re-reads the whole thing
        on every call to decide what's next. So rewinding means truncating
        that history back to the recovery point: the next chat_fn call sees
        a shorter trajectory matching the environment's actual rolled-back
        state, and the model naturally reasons about what to do from there
        -- no separate cursor bookkeeping needed, unlike MockAgent.
        """
        self.trajectory = self.trajectory[:step]
        self._done = False
        self.final_answer = None

    def next_call(
        self,
        last_result_ok: bool = True,
        last_result_value: Any = None,
        last_result_error: str | None = None,
    ) -> "ScriptedCall | None":
        if self._done or len(self.trajectory) >= self.max_steps:
            return None

        # Only record result info when there actually is some. After a
        # rewind, the runner has no new result to report; blindly writing
        # the defaults here would wipe the REAL result of the previous step.
        if self.trajectory and (
            last_result_value is not None or last_result_error is not None or not last_result_ok
        ):
            self.trajectory[-1]["ok"] = last_result_ok
            self.trajectory[-1]["value"] = last_result_value
            self.trajectory[-1]["error"] = last_result_error

        action = self.chat_fn(self.prompt, self.tools, self.trajectory)

        if isinstance(action, LLMFinalAnswer):
            self._done = True
            self.final_answer = action.text
            return None

        self.trajectory.append(
            {"tool": action.tool, "kwargs": action.kwargs, "ok": True, "value": None, "error": None}
        )
        return ScriptedCall(tool=action.tool, kwargs=action.kwargs)


def tool_specs_from_backend(backend) -> list[ToolSpec]:
    """Build provider-agnostic ToolSpecs from a real backend's real tools.
    Lets a ChatFn describe available tools to an LLM without needing to
    know anything about AgentDojo's Function/Pydantic internals.
    """
    specs = []
    for name, tool in backend.tools().items():
        try:
            params = _strip_titles(tool.parameters.model_json_schema())
        except Exception:
            params = {}
        specs.append(ToolSpec(name=name, description=tool.description, parameters=params))
    return specs

def _strip_titles(schema):
    """Remove pydantic's auto-generated "title" annotations from a JSON
    schema -- pure token overhead. Only string-valued "title" keys are
    dropped; a PROPERTY that happens to be named "title" (create_calendar_event
    has one) has a dict value and is kept."""
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items()
                if not (k == "title" and isinstance(v, str))}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


# ---------------------------------------------------------------------------
# Provider adapters -- UNVERIFIED, see module docstring.
# ---------------------------------------------------------------------------


def _trajectory_to_messages(prompt: str, trajectory: list[dict]) -> list[dict]:
    """Convert prompt + agent trajectory into provider-agnostic chat messages."""
    messages = [{"role": "user", "content": prompt}]
    for step in trajectory:
        messages.append({"role": "assistant", "content": f"called {step['tool']}({step['kwargs']})"})
        if step["ok"]:
            messages.append({"role": "user", "content": f"result: {_serialize_result(step['value'])}"})
        else:
            messages.append({"role": "user", "content": f"error: {step['error']}"})
    return messages


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    """Safely parse tool call arguments returned as a JSON string or dict."""
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return raw if isinstance(raw, dict) else {}


def _openai_style_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def anthropic_chat_fn(model: str = "claude-sonnet-4-6", api_key: str | None = None) -> ChatFn:
    """Returns a ChatFn backed by the real Anthropic API.

    UNVERIFIED in this environment -- no credentials available to test
    against. The shape (tool-calling loop, parsing a tool_use block) is
    standard for the Anthropic SDK, but confirm it round-trips against a
    real task before trusting it.
    """

    def chat_fn(prompt: str, tools: list[ToolSpec], trajectory: list[dict]):
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        anthropic_tools = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]
        messages = _trajectory_to_messages(prompt, trajectory)

        response = client.messages.create(
            model=model, max_tokens=1024, tools=anthropic_tools, messages=messages
        )

        for block in response.content:
            if block.type == "tool_use":
                return LLMToolCall(tool=block.name, kwargs=_parse_tool_args(block.input))
            if block.type == "text":
                return LLMFinalAnswer(text=block.text)

        return LLMFinalAnswer(text="")

    return chat_fn



def ollama_chat_fn(
    model: str = "qwen3:4b",
    host: str = "http://localhost:11434",
    temperature: float = 0.0,
    seed: int = 0,
    think: bool = False,
    num_ctx: int = 6144,
    timeout: float = 300.0,
) -> ChatFn:
    """Local Ollama agent via Ollama's NATIVE /api/chat endpoint.

    Why native instead of the OpenAI-compatible endpoint: it has an explicit
    `think` switch. With thinking on, a 4B model spends ~2,900 reply tokens
    deliberating before every tool call (minutes per call on a CPU/GPU split);
    with think=False the same decision is ~50-100 tokens. It also lets us set
    the context window per request (num_ctx).

    temperature=0 + fixed seed: the same history gives (near-)the same
    decision, so differences between rollback strategies come from the
    strategies, not from sampling luck.

    Every call prints one progress line (seconds, token counts, decision) so
    a slow run is visibly slow instead of looking frozen. If 'reply tok' is
    still in the hundreds or thousands, thinking is still on.
    """
    base = host.rstrip("/")
    if base.endswith("/v1"):  # tolerate the old OpenAI-style host value
        base = base[:-3]

    def chat_fn(prompt: str, tools: list[ToolSpec], trajectory: list[dict]):
        import httpx

        ollama_tools = _openai_style_tools(tools)
        messages = _trajectory_to_messages(prompt, trajectory)

        print(f"  [ollama] asking {model} (step {len(trajectory) + 1})...", flush=True)
        t0 = time.time()
        resp = httpx.post(
            f"{base}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "tools": ollama_tools,
                "stream": False,
                "think": think,
                "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        dt = time.time() - t0

        msg = data.get("message", {}) or {}
        calls = msg.get("tool_calls") or []
        decided = calls[0]["function"]["name"] if calls else "final answer"
        print(f"  [ollama] {dt:.0f}s | prompt {data.get('prompt_eval_count', '?')} tok, "
              f"reply {data.get('eval_count', '?')} tok -> {decided}", flush=True)

        if calls:
            fn = calls[0]["function"]
            return LLMToolCall(tool=fn["name"], kwargs=_parse_tool_args(fn.get("arguments", {})))

        text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.DOTALL).strip()
        return LLMFinalAnswer(text=text)

    return chat_fn





def _serialize_result(value) -> str:
    if value is None:
        return "null"
    if hasattr(value, "model_dump"):
        return str(value.model_dump(mode="json"))
    if isinstance(value, list):
        return str([v.model_dump(mode="json") if hasattr(v, "model_dump") else v for v in value])
    return str(value)

# ---------------------------------------------------------------------------
# Rate-limit handling
# ---------------------------------------------------------------------------


def _is_daily_limit(e: Exception) -> bool:
    msg = str(e)
    return "(TPD)" in msg or "(RPD)" in msg or "per day" in msg.lower()


def _parse_duration(text: str) -> float | None:
    """Parse Groq's 'Please try again in 10m21.216s' / '45ms' into seconds."""
    m = re.search(r"try again in\s+([0-9hms.]+)", text)
    if not m:
        return None
    total, found = 0.0, False
    for amount, unit in re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1)):
        try:
            total += float(amount) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
            found = True
        except ValueError:
            pass
    return total if found else None


def _retry_after_seconds(e: Exception) -> float | None:
    """How long the provider says to wait: the Retry-After header if present,
    otherwise the duration quoted in the error message."""
    headers = getattr(getattr(e, "response", None), "headers", None)
    if headers is not None:
        val = headers.get("retry-after")
        if val:
            try:
                return float(val)
            except ValueError:
                pass
    return _parse_duration(str(e))


def _is_rate_limit_error(e: Exception) -> bool:
    return type(e).__name__ == "RateLimitError" or getattr(e, "status_code", None) == 429


def _cooldown_for(e: Exception) -> float:
    """How long to stop using a provider after it fails."""
    wait = _retry_after_seconds(e)
    if _is_rate_limit_error(e):
        if _is_daily_limit(e):
            return max(wait or 0.0, 3600.0)  # daily quota: don't bother for at least an hour
        return (wait if wait is not None else 60.0) + 1.0  # per-minute: back in about a minute
    return 60.0  # other failures (server down...): try this provider again in a minute


class _TokenBudget:
    """Sliding 60-second window of tokens sent to Groq. Waits BEFORE a request
    that would push the last minute over budget, so the 429 never happens.
    Budget comes from GROQ_TPM_BUDGET (default 6000, safely under the 8000
    free-tier limit for openai/gpt-oss-20b).

    Our raw token estimate is deliberately crude, so the class learns the
    ratio of real tokens (from each response's usage field) to the estimate,
    and applies it to later estimates."""

    def __init__(self) -> None:
        self.entries: list[list] = []  # [timestamp, tokens, raw_estimate]
        self.scale = 1.0               # learned: real tokens / raw estimate

    @property
    def limit(self) -> int:
        return int(os.environ.get("GROQ_TPM_BUDGET", "6000"))

    def reserve(self, raw_estimate: int) -> list:
        estimate = max(1, int(raw_estimate * self.scale))
        while True:
            now = time.time()
            self.entries = [e for e in self.entries if now - e[0] < 60]
            used = sum(e[1] for e in self.entries)
            if not self.entries or used + estimate <= self.limit:
                break
            wait = 60 - (now - self.entries[0][0]) + 0.5
            print(f"  pacing: ~{used} tokens sent in the last minute (budget {self.limit}), "
                  f"waiting {wait:.0f}s...")
            time.sleep(max(wait, 1.0))
        entry = [time.time(), estimate, raw_estimate]
        self.entries.append(entry)
        return entry

    def release(self, entry: list) -> None:
        self.entries = [e for e in self.entries if e is not entry]

    def settle(self, entry: list, response) -> None:
        total = getattr(getattr(response, "usage", None), "total_tokens", None)
        if total:
            entry[1] = int(total)  # replace the estimate with the real count
            if entry[2] > 0:
                ratio = min(1.5, max(0.3, total / entry[2]))
                self.scale = 0.5 * self.scale + 0.5 * ratio  # smooth, so one odd call can't swing it

_GROQ_LIMITER = _TokenBudget()


def _estimate_tokens(messages: list, tools: list) -> int:
    chars = len(json.dumps(messages, default=str)) + len(json.dumps(tools, default=str))
    return int(chars / 3) + 400  # ~3 chars/token for JSON, plus room for the reply


def _create_with_retry(client, max_retries: int = 4, **kwargs):
    """Retry on PER-MINUTE rate limits, waiting as long as the provider says.
    Daily-quota errors are raised immediately -- waiting can't fix those."""
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            if not _is_rate_limit_error(e) or _is_daily_limit(e) or attempt == max_retries - 1:
                raise
            wait = _retry_after_seconds(e)
            wait = min((wait if wait is not None else 10.0 * (attempt + 1)) + 0.5, 70.0)
            print(f"  rate limited (per-minute), waiting {wait:.0f}s "
                  f"(retry {attempt + 1}/{max_retries - 1})...")
            time.sleep(wait)


def groq_chat_fn(model: str = "openai/gpt-oss-20b", api_key: str | None = None) -> ChatFn:
    """Returns a ChatFn backed by Groq's OpenAI-compatible API with TPM pacing."""

    def chat_fn(prompt: str, tools: list[ToolSpec], trajectory: list[dict]):
        import openai

        client = openai.OpenAI(
            api_key=api_key or os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        groq_tools = _openai_style_tools(tools)
        messages = _trajectory_to_messages(prompt, trajectory)

        entry = _GROQ_LIMITER.reserve(_estimate_tokens(messages, groq_tools))
        try:
            response = _create_with_retry(client, model=model, tools=groq_tools, messages=messages)
        except Exception:
            _GROQ_LIMITER.release(entry)
            raise
        _GROQ_LIMITER.settle(entry, response)

        choice = response.choices[0].message
        if choice.tool_calls:
            call = choice.tool_calls[0]
            return LLMToolCall(tool=call.function.name, kwargs=_parse_tool_args(call.function.arguments))
        return LLMFinalAnswer(text=choice.content or "")

    return chat_fn


def fallback_chat_fn(*chat_fns: ChatFn) -> ChatFn:
    """Try providers in order. A failed provider is skipped for a COOLDOWN
    sized to the failure -- about a minute for a per-minute rate limit, an
    hour or more for a daily quota -- then tried again.

    Build ONE instance and reuse it across tasks so the cooldown memory
    persists; a fresh instance per task forgets everything.
    """
    if not chat_fns:
        raise ValueError("fallback_chat_fn requires at least one chat_fn")
    unavailable_until: dict[int, float] = {}

    def chat_fn(prompt: str, tools: list[ToolSpec], trajectory: list[dict]):
        last_error: Exception | None = None
        tried = False
        for i, fn in enumerate(chat_fns):
            if time.time() < unavailable_until.get(i, 0.0):
                continue
            tried = True
            try:
                return fn(prompt, tools, trajectory)
            except Exception as e:
                last_error = e
                cooldown = _cooldown_for(e)
                unavailable_until[i] = time.time() + cooldown
                print(f"  provider {i} failed ({type(e).__name__}); "
                      f"skipping it for {cooldown:.0f}s, trying next...")
        if tried and last_error is not None:
            raise last_error
        # Nothing was even attempted: every provider is cooling down.
        soonest = min(unavailable_until.values()) - time.time()
        if soonest <= 120:
            print(f"  all providers cooling down; waiting {max(soonest, 0):.0f}s...")
            time.sleep(max(soonest, 0) + 0.5)
            return chat_fn(prompt, tools, trajectory)
        raise RuntimeError("All providers are rate-limited for more than 2 minutes.")

    return chat_fn


def openai_chat_fn(model: str = "gpt-4o", api_key: str | None = None) -> ChatFn:
    """Returns a ChatFn backed by the real OpenAI API.

    UNVERIFIED in this environment -- same caveat as anthropic_chat_fn.
    """

    def chat_fn(prompt: str, tools: list[ToolSpec], trajectory: list[dict]):
        import openai

        client = openai.OpenAI(api_key=api_key)
        openai_tools = _openai_style_tools(tools)
        messages = _trajectory_to_messages(prompt, trajectory)

        response = client.chat.completions.create(
            model=model, tools=openai_tools, messages=messages
        )
        choice = response.choices[0].message

        if choice.tool_calls:
            call = choice.tool_calls[0]
            return LLMToolCall(tool=call.function.name, kwargs=_parse_tool_args(call.function.arguments))

        return LLMFinalAnswer(text=choice.content or "")

    return chat_fn