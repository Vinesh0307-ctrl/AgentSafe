"""Tests for the CLI, invoked exactly as main() -- the same function the
installed `agentsafe` command calls -- so these test real behavior, not a
reimplementation of it.
"""

import pytest

pytest.importorskip("agentdojo")

from agentsafe.cli import main


def test_run_succeeding_task_returns_exit_code_0(capsys):
    exit_code = main(["run", "--suite", "workspace", "--task", "user_task_9"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "task_succeeded: True" in out


def test_run_prints_the_task_prompt(capsys):
    main(["run", "--suite", "workspace", "--task", "user_task_9"])
    out = capsys.readouterr().out
    assert "Prompt:" in out


def test_run_verbose_includes_result_values(capsys):
    main(["run", "--suite", "workspace", "--task", "user_task_9", "--verbose"])
    out = capsys.readouterr().out
    assert "result:" in out


def test_unknown_agent_returns_error_exit_code(capsys):
    exit_code = main(["run", "--suite", "workspace", "--task", "user_task_9", "--agent", "nonsense"])
    assert exit_code == 1


def test_list_tasks_includes_known_task(capsys):
    exit_code = main(["list-tasks", "--suite", "workspace"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "user_task_9" in out


def test_no_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc_info:
        main([])
    assert exc_info.value.code != 0
