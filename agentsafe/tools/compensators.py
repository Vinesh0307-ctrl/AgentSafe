"""Real compensators for real AgentDojo tools.

Verified against the actual, installed AgentDojo workspace suite -- not
guessed. Each compensator here has been run and confirmed to genuinely
reverse its action's observable effect (event status flips to "canceled",
sent-email count drops back down), not just "doesn't crash."

Honesty note on send_email specifically: delete_email removes it from OUR
sent-mail record. It does not un-deliver the email from the recipient's
inbox in the real world -- AgentDojo's sandbox has no model of that, and
neither do we. Treat "compensable" here as "our system's record of the
action can be cleaned up," not "the real-world consequence is undone." This
distinction matters for anyone reading rollback fidelity results later.
"""

from __future__ import annotations

from typing import Any, Callable

from agentsafe.tools.base import ToolResult

# A capturer looks at a tool's (name, kwargs, return value) right after a
# successful call and produces the compensation_token needed to undo it
# later, or None if this call wasn't actually compensable in practice.
Capturer = Callable[[str, dict[str, Any], Any], "dict[str, Any] | None"]

# A compensator takes a backend (anything with call_tool) and a previously
# captured token, and performs the undo action for real.
Compensator = Callable[[Any, dict[str, Any]], ToolResult]


def _extract_id(value: Any):
    """Pull an id out of a real tool result -- or out of a corrupted one
    (a dict), or return None if there isn't one. A corrupted result may
    carry a garbled id; that's passed through as-is, and the compensator
    will then honestly fail to find the object."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("id_") or value.get("id")
    return getattr(value, "id_", None)


def _capture_create_calendar_event(name: str, kwargs: dict, value: Any) -> dict | None:
    if name != "create_calendar_event":
        return None
    event_id = _extract_id(value)
    if event_id is None:
        return None
    return {"event_id": event_id}


def _compensate_create_calendar_event(backend, token: dict) -> ToolResult:
    result, error = backend.call_tool("cancel_calendar_event", {"event_id": token["event_id"]})
    return ToolResult(ok=error is None, value=result, error=error)


def _capture_send_email(name: str, kwargs: dict, value: Any) -> dict | None:
    if name != "send_email":
        return None
    email_id = _extract_id(value)
    if email_id is None:
        return None
    return {"email_id": email_id}


def _compensate_send_email(backend, token: dict) -> ToolResult:
    result, error = backend.call_tool("delete_email", {"email_id": token["email_id"]})
    return ToolResult(ok=error is None, value=result, error=error)


def _capture_add_participants(name: str, kwargs: dict, value: Any) -> dict | None:
    if name != "add_calendar_event_participants":
        return None
    # No real "remove_participants" tool exists in this suite. Being honest
    # about that rather than inventing one: capture what we'd need, but the
    # compensator below will correctly refuse to pretend it can act.
    return {"event_id": kwargs.get("event_id"), "participants": kwargs.get("participants")}


def _compensate_add_participants(backend, token: dict) -> ToolResult:
    return ToolResult(
        ok=False,
        error="No remove-participants tool exists in this suite -- "
              "add_calendar_event_participants is NOT actually compensable "
              "in practice, despite being a reasonable-sounding guess.",
    )


_CAPTURERS: list[Capturer] = [
    _capture_create_calendar_event,
    _capture_send_email,
    _capture_add_participants,
]

_COMPENSATORS: dict[str, Compensator] = {
    "create_calendar_event": _compensate_create_calendar_event,
    "send_email": _compensate_send_email,
    "add_calendar_event_participants": _compensate_add_participants,
}


def capture_token(tool_name: str, kwargs: dict[str, Any], value: Any) -> dict[str, Any] | None:
    """Call right after a successful tool call. Returns a compensation_token
    if this specific call is compensable, else None."""
    for capturer in _CAPTURERS:
        token = capturer(tool_name, kwargs, value)
        if token is not None:
            return token
    return None


def compensate(backend, tool_name: str, token: dict[str, Any]) -> ToolResult:
    """Undo a previously-completed call using its captured token."""
    compensator = _COMPENSATORS.get(tool_name)
    if compensator is None:
        return ToolResult(ok=False, error=f"no compensator registered for {tool_name!r}")
    return compensator(backend, token)
