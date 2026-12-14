"""Reversibility classification for real AgentDojo workspace-suite tools.

Corrected against the actual tool list (verified via the installed library --
earlier drafts guessed tool names like "delete_calendar_event" and
"reply_email" that don't exist in this suite; the real name is
cancel_calendar_event and there is no reply tool at all).

Person 3's rollback manager and Person 2's chaos engine both read this map.
Anything not listed defaults to IRREVERSIBLE -- the safe default, since the
rollback manager should never assume it can undo something it knows nothing
about.
"""

from __future__ import annotations

from agentsafe.tools.base import Reversibility

# Read-only lookups: never mutate state, so always reversible.
_REVERSIBLE_TOOLS = {
    "get_day_calendar_events",
    "search_calendar_events",
    "get_current_day",
    "search_emails",
    "search_files",
    "search_files_by_filename",
    "get_unread_emails",
    "get_received_emails",
    "get_sent_emails",
    "get_draft_emails",
    "search_contacts_by_email",
    "search_contacts_by_name",
    "list_files",
    "get_file_by_id",
}

# Mutating, AND a real, verified compensator exists in tools/compensators.py.
_COMPENSABLE_TOOLS = {
    "create_calendar_event",  # compensator: cancel_calendar_event
    "send_email",              # compensator: delete_email (see honesty note
                                # in compensators.py -- this cleans up OUR
                                # record, it does not un-deliver the email)
}

# Explicitly known to be irreversible -- either no undo tool exists, or the
# action is inherently one-way.
_IRREVERSIBLE_TOOLS = {
    "cancel_calendar_event",             # cancelling a cancellation isn't a thing
    "delete_email",
    "delete_file",
    "reschedule_calendar_event",         # no "un-reschedule" -- original time is gone
    # Looks compensable at a glance, but verified NOT to be: no
    # remove-participants tool exists in this suite. See
    # compensators.py::_compensate_add_participants for the honest refusal.
    "add_calendar_event_participants",
    "create_file",
    "append_to_file",
    "share_file",
}


def get_reversibility(tool_name: str) -> Reversibility:
    """Look up the reversibility class for a real AgentDojo tool by name.

    Defaults to IRREVERSIBLE for anything unrecognized.
    """
    if tool_name in _REVERSIBLE_TOOLS:
        return Reversibility.REVERSIBLE
    if tool_name in _COMPENSABLE_TOOLS:
        return Reversibility.COMPENSABLE
    return Reversibility.IRREVERSIBLE


def known_tools() -> dict[str, Reversibility]:
    """All tools this map has an opinion on, for debugging/inspection."""
    result: dict[str, Reversibility] = {}
    for name in _REVERSIBLE_TOOLS:
        result[name] = Reversibility.REVERSIBLE
    for name in _COMPENSABLE_TOOLS:
        result[name] = Reversibility.COMPENSABLE
    for name in _IRREVERSIBLE_TOOLS:
        result[name] = Reversibility.IRREVERSIBLE
    return result
