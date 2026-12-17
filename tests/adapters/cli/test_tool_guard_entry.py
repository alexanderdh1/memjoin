"""The guard's PreToolUse entry point: exit 2 blocks, exit 0 allows; crashes block too."""

import io
import json
import subprocess
import sys
from typing import Any

import pytest

from memjoin.adapters.cli import tool_guard
from memjoin.adapters.cli.tool_guard import INTERNAL_ERROR, MISCONFIGURED, main, run
from memjoin.core.tool_guard import NOT_ALLOWED, UNREADABLE

AGENT = "memjoin:consolidator"


def payload(command: str, **fields: Any) -> bytes:
    data = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    return json.dumps({**data, **fields}).encode("utf-8")


def call(argv: list[str], stdin: bytes) -> tuple[int, str]:
    err = io.StringIO()
    return main(argv, stdin=stdin, stderr=err), err.getvalue()


def test_main_session_is_allowed_silently() -> None:
    assert call([AGENT], payload("rm -rf x")) == (0, "")


def test_consolidator_may_run_next() -> None:
    assert call([AGENT], payload("memjoin consolidate next", agent_type=AGENT)) == (0, "")


def test_consolidator_is_denied_other_commands() -> None:
    assert call([AGENT], payload("rm -rf x", agent_type=AGENT)) == (2, NOT_ALLOWED + "\n")


def test_unreadable_input_is_denied() -> None:
    assert call([AGENT], b"not json") == (2, UNREADABLE + "\n")


@pytest.mark.parametrize("argv", [[], [""], [AGENT, "extra"]])
def test_a_misconfigured_hook_blocks(argv: list[str]) -> None:
    assert call(argv, payload("ls")) == (2, MISCONFIGURED + "\n")


def test_block_texts_say_how_to_get_out() -> None:
    for text in (INTERNAL_ERROR, MISCONFIGURED):
        assert text.startswith("memjoin guard:")
        assert "disable the memjoin plugin" in text


class FakeStdin:
    def __init__(self, data: bytes) -> None:
        self.buffer = io.BytesIO(data)


def run_with(monkeypatch: pytest.MonkeyPatch, argv: list[str], stdin: object, stderr: Any) -> int:
    monkeypatch.setattr(sys, "argv", ["tool_guard", *argv])
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stderr", stderr)
    with pytest.raises(SystemExit) as exited:
        run()
    assert isinstance(exited.value.code, int)
    return exited.value.code


def test_run_exits_with_mains_code(monkeypatch: pytest.MonkeyPatch) -> None:
    err = io.StringIO()
    stdin = FakeStdin(payload("rm -rf x", agent_type=AGENT))
    assert run_with(monkeypatch, [AGENT], stdin, err) == 2
    assert err.getvalue() == NOT_ALLOWED + "\n"
    assert run_with(monkeypatch, [AGENT], FakeStdin(payload("ls")), io.StringIO()) == 0


def test_no_stdin_is_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    err = io.StringIO()
    assert run_with(monkeypatch, [AGENT], None, err) == 2
    assert err.getvalue() == UNREADABLE + "\n"


@pytest.mark.parametrize("exc", [RuntimeError("x"), KeyboardInterrupt(), SystemExit(0)])
def test_a_crash_blocks(monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> None:
    def boom(payload: bytes, agent: str) -> str | None:
        raise exc

    monkeypatch.setattr(tool_guard, "guard", boom)
    err = io.StringIO()
    assert run_with(monkeypatch, [AGENT], FakeStdin(payload("ls")), err) == 2
    assert err.getvalue() == INTERNAL_ERROR + "\n"


class BrokenStderr(io.StringIO):
    def write(self, s: str) -> int:
        raise OSError("closed")


def test_a_failing_stderr_still_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    stdin = FakeStdin(payload("rm -rf x", agent_type=AGENT))
    assert run_with(monkeypatch, [AGENT], stdin, BrokenStderr()) == 2


def test_the_guard_starts_light() -> None:
    code = (
        "import sys, memjoin.adapters.cli.tool_guard\n"
        "print(sorted(m for m in sys.modules if m.startswith('memjoin') or m == 'sqlite3'))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True
    )
    assert json.loads(done.stdout.replace("'", '"')) == [
        "memjoin",
        "memjoin.adapters",
        "memjoin.adapters.cli",
        "memjoin.adapters.cli.tool_guard",
        "memjoin.core",
        "memjoin.core.tool_guard",
        "memjoin.core.version",
    ]
