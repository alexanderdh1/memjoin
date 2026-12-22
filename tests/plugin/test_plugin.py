"""The plugin wires Claude Code to memjoin: hooks for five events, the guard, the task line
on screen (`MessageDisplay`) and the MCP server.

Everything is exec-form (a bare command plus args, no shell), and the commands are the ones
`uv tool install` puts on PATH. The tests run the real scripts `uv sync` installed next to the
interpreter, with PATH limited to that folder, as Claude Code starts them.
"""

import io
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli.main import HOOK_COMMANDS
from memjoin.adapters.cli.main import main as cli

REPO = Path(__file__).resolve().parents[2]
PLUGIN = REPO / "plugin"
EVENTS = ["SessionStart", "UserPromptSubmit", "Stop", "StopFailure", "PreCompact", "SessionEnd"]
CONSOLIDATE = "/memjoin:consolidate"
AGENT = "memjoin:consolidator"
BIN = Path(sys.executable).parent


def load(name: str) -> Any:
    return json.loads((PLUGIN / name).read_text(encoding="utf-8"))


# --- the wiring ---


def test_manifest() -> None:
    manifest = load(".claude-plugin/plugin.json")
    assert manifest["name"] == "memjoin"
    assert ".venv" not in manifest["description"]


def test_every_event_runs_the_installed_hook_command() -> None:
    hooks = load("hooks/hooks.json")["hooks"]
    assert sorted(hooks) == sorted([*EVENTS, "PreToolUse", "PostToolUse"])  # those two below
    for event in EVENTS:
        [group] = hooks[event]
        [hook] = group["hooks"]
        version = load(".claude-plugin/plugin.json")["version"]
        extra = [CONSOLIDATE, version] if event == "SessionStart" else []
        assert hook == {"type": "command", "command": "memjoin-hook", "args": [event, *extra]}


def test_the_guard_checks_bash_and_powershell_calls() -> None:
    assert load("hooks/hooks.json")["hooks"]["PreToolUse"] == [
        {
            "matcher": "Bash|PowerShell",
            "hooks": [{"type": "command", "command": "memjoin-guard", "args": [AGENT]}],
        }
    ]


def test_the_plugin_registers_no_display_hook() -> None:
    """D-043 (owner, 2026-11-30): one `MessageDisplay` hook for the whole system, in the user's
    settings, runs `memjoin-display`; two plugins' answers for one batch can't both show."""
    assert "MessageDisplay" not in load("hooks/hooks.json")["hooks"]


def test_mcp_server_entry() -> None:
    """`alwaysLoad` (Claude Code's key, inside the server's entry): the tools are in a
    session from its start, not behind tool search, so a look-up is one step (owner,
    2026-12-20, item 10). A plugin file can't follow the setting, so it holds in both modes."""
    server = {"command": "memjoin-mcp", "alwaysLoad": True}
    assert load(".mcp.json") == {"mcpServers": {"memjoin": server}}


def plugin_commands() -> set[str]:
    groups = [g for event in load("hooks/hooks.json")["hooks"].values() for g in event]
    commands = {hook["command"] for group in groups for hook in group["hooks"]}
    return commands | {s["command"] for s in load(".mcp.json")["mcpServers"].values()}


def test_every_plugin_command_is_a_declared_script() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = project["project"]["scripts"]
    assert plugin_commands() == {"memjoin-hook", "memjoin-guard", "memjoin-mcp"}
    assert "memjoin-display" in scripts
    # what `memjoin doctor` looks for: the plugin's commands, and the display the user's
    # dispatcher runs (D-043)
    assert set(HOOK_COMMANDS) == plugin_commands() | {"memjoin-display"}
    for command in plugin_commands():
        assert command in scripts
        assert not set(command) & set("/\\$")


def test_the_card_names_this_plugins_consolidate_command() -> None:
    """The prefix is the plugin's own name, and the skill exists under that name."""
    name = load(".claude-plugin/plugin.json")["name"]
    assert f"/{name}:consolidate" == CONSOLIDATE
    assert (PLUGIN / "skills" / "consolidate" / "SKILL.md").is_file()


def skill(name: str) -> str:
    return (PLUGIN / "skills" / name / "SKILL.md").read_text(encoding="utf-8")


def test_skills_use_the_plugins_own_names() -> None:
    name = load(".claude-plugin/plugin.json")["name"]
    assert f"`{name}:consolidator`" in skill("consolidate")
    assert f"mcp__plugin_{name}_memjoin__remember" in skill("memory-setup")
    assert f"mcp__plugin_{name}_memjoin__fix" in skill("memory-review")


OLD_NAME = "memlayer" + "-dev"
SCANNED = ("plugin/", "src/", ".claude/", "eval/", "tests/")  # the rest of docs/ is history
SCANNED_FILES = {"docs/design.md", "README.md", "pyproject.toml"}


def tracked() -> list[str]:
    done = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=True
    )
    return [p for p in done.stdout.split("\0") if p and (REPO / p).is_file()]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_old_name_and_the_repo_venv_are_gone() -> None:
    assert not (PLUGIN / "bin").exists()
    for path in tracked():
        data = (REPO / path).read_bytes()
        if path.startswith(SCANNED) or path in SCANNED_FILES:
            assert OLD_NAME.encode() not in data, path
        if path.startswith("plugin/"):
            assert b".venv" not in data, path


# The name before the rename (D-046) is read nowhere any more (2026-12-12): it stays only in
# history (docs, CHANGELOG, eval results), tests (which show it is no longer read) and
# committed migrations (never edited).
RENAMED = "memlayer"
HISTORY = ("docs/", "CHANGELOG.md", "eval/results/", "tests/")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_name_before_the_rename_is_left_only_in_history() -> None:
    for path in tracked():
        if path.startswith(HISTORY) and path != "docs/design.md":
            continue
        if path.startswith("src/memjoin/core/migrations/") and path.endswith(".sql"):
            continue
        assert RENAMED.encode() not in (REPO / path).read_bytes().lower(), path


# --- run as Claude Code runs them ---


def installed(name: str) -> str:
    found = shutil.which(name, path=str(BIN))
    assert found is not None, f"{name} isn't installed next to {sys.executable}; run uv sync"
    return found


def run(
    args: list[str],
    stdin: bytes = b"",
    *,
    home: Path | None = None,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    """Start a command the way Claude Code does: its name resolved on a minimal PATH."""
    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PATH": str(BIN),
        "SYSBACKUP_HOME": os.environ["SYSBACKUP_HOME"],  # never the real ~/.sysbackup
    }
    if home is not None:
        env["MEMORY_HOME"] = str(home)
    done = subprocess.run(
        [installed(args[0]), *args[1:]],
        input=stdin,
        capture_output=True,
        env=env,
        cwd=cwd,
        timeout=60,
        check=False,
    )
    out, err = (s.decode("utf-8").replace("\r\n", "\n") for s in (done.stdout, done.stderr))
    return done.returncode, out, err


def test_the_scripts_cant_pass_through_uv() -> None:
    assert shutil.which("uv", path=str(BIN)) is None


DISPLAY = ["memjoin-display"]


def event_command(event: str) -> list[str]:
    [group] = load("hooks/hooks.json")["hooks"][event]
    hook = group["hooks"][0]
    return [hook["command"], *hook.get("args", [])]


def guard_stdin(command: str, **fields: Any) -> bytes:
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
        **fields,
    }
    return json.dumps(payload).encode()


CONSOLIDATOR = {"agent_id": "a1", "agent_type": AGENT}
APPLY = "memjoin consolidate apply <<'EOF'\n{}\nEOF"


def test_the_guard_runs_as_claude_code_runs_it() -> None:
    guard = event_command("PreToolUse")
    assert run(guard, guard_stdin("rm -rf x")) == (0, "", "")
    assert run(guard, guard_stdin(APPLY, **CONSOLIDATOR)) == (0, "", "")
    code, out, err = run(guard, guard_stdin("rm -rf x", **CONSOLIDATOR))
    assert (code, out) == (2, "")
    assert err.startswith("memjoin guard: the consolidator may only run")


def test_the_installed_guard_blocks_without_an_agent_name() -> None:
    code, out, err = run(["memjoin-guard"], guard_stdin("ls"))
    assert (code, out) == (2, "")
    assert "misconfigured" in err


@pytest.mark.parametrize("stdin", [b"", b"not json", b"\xff\xfe"])
def test_the_installed_guard_blocks_unreadable_input(stdin: bytes) -> None:
    code, out, err = run(event_command("PreToolUse"), stdin)
    assert (code, out) == (2, "")
    assert err.startswith("memjoin guard:")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    cli(
        ["init"],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        env={"MEMORY_HOME": str(h)},
        now=datetime(2026, 11, 1, tzinfo=UTC),
        cwd="/x",
        git=None,
    )
    return h


BASE = {
    "session_id": "plugin-test",
    "transcript_path": None,
    "cwd": "/home/example/x",
    "permission_mode": "default",
}


def fire(event: str, home: Path, folder: Path | None = None, **extra: Any) -> tuple[int, str, str]:
    payload = {**BASE, "hook_event_name": event, **extra}
    return run(event_command(event), json.dumps(payload).encode(), home=home, cwd=folder)


def test_hooks_run_as_claude_code_runs_them(home: Path) -> None:
    # compact: prints the card; its copy job has no transcript to copy, so it ends at once
    code, out, _ = fire("SessionStart", home, source="compact")
    assert code == 0
    context = json.loads(out)["hookSpecificOutput"]["additionalContext"]
    assert context.startswith("memjoin · about the user")
    assert fire("UserPromptSubmit", home, prompt="hello") == (0, "", "")
    assert fire("Stop", home, stop_hook_active=False, last_assistant_message="hi") == (0, "", "")
    assert not (home / "logs" / "hook-errors.log").exists()


def test_the_display_runs_as_the_dispatcher_runs_it(home: Path) -> None:
    """The user's dispatcher (D-043) starts the installed command with the payload unchanged."""
    title = "Æblegrød CLI"  # non-ASCII, through the console's code page
    line = f'memjoin: task+ "{title}" feature 30m\n'
    stdin = json.dumps({**BASE, "hook_event_name": "MessageDisplay", "delta": line}).encode()
    code, out, err = run(DISPLAY, stdin, home=home)
    assert (code, err) == (0, "")
    shown = json.loads(out)["hookSpecificOutput"]["displayContent"]
    assert shown == f"Task: {title} · about 30 min\n"
    plain = json.dumps({**BASE, "hook_event_name": "MessageDisplay", "delta": "hi\n"}).encode()
    assert run(DISPLAY, plain, home=home) == (0, "", "")
    assert run(DISPLAY, b"\xff task+ broken", home=home) == (0, "", "")


@pytest.fixture
def poisoned(tmp_path: Path) -> Path:
    """A project folder holding its own broken `memjoin` package."""
    project = tmp_path / "project"
    (project / "memjoin").mkdir(parents=True)
    (project / "memjoin" / "__init__.py").write_text("raise SystemExit(7)\n", encoding="utf-8")
    return project


def test_a_project_folder_cant_stand_in_for_the_guard(poisoned: Path) -> None:
    guard = event_command("PreToolUse")
    assert run(guard, guard_stdin("rm -rf x"), cwd=poisoned) == (0, "", "")
    code, _, err = run(guard, guard_stdin("rm -rf x", **CONSOLIDATOR), cwd=poisoned)
    assert code == 2
    assert err.startswith("memjoin guard: the consolidator may only run")


def test_a_project_folder_cant_stand_in_for_the_hook(home: Path, poisoned: Path) -> None:
    code, out, _ = fire("SessionStart", home, folder=poisoned, source="compact")
    assert code == 0
    assert json.loads(out)["hookSpecificOutput"]["additionalContext"].startswith("memjoin")


def wait_for(check: Any, seconds: float = 20) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.2)
    return False


def test_precompact_and_session_end_copy_in_the_background(home: Path, tmp_path: Path) -> None:
    """The detached job starts from the installed command, on the same minimal PATH."""
    transcript = tmp_path / "t.jsonl"
    transcript.write_text('{"type": "user", "message": {"content": "hi"}}\n', encoding="utf-8")
    base: dict[str, Any] = {
        "session_id": "bg-test",
        "transcript_path": str(transcript),
        "cwd": "/x",
    }
    fire("SessionStart", home, **base, source="compact")
    copy = home / "transcripts" / "bg-test.jsonl"
    assert fire("PreCompact", home, **base, trigger="auto")[:2] == (0, "")
    assert wait_for(copy.exists)
    with transcript.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "assistant", "message": {"content": "bye"}}\n')
    assert fire("SessionEnd", home, **base, reason="other")[:2] == (0, "")
    assert wait_for(lambda: "bye" in copy.read_text(encoding="utf-8"))
    assert not (home / "logs" / "hook-errors.log").exists()


def test_a_project_folder_cant_stand_in_for_the_background_job(
    home: Path, tmp_path: Path, poisoned: Path
) -> None:
    """The job starts in the session's folder, so it must keep that folder off `sys.path`."""
    transcript = tmp_path / "t.jsonl"
    transcript.write_text('{"type": "user", "message": {"content": "hi"}}\n', encoding="utf-8")
    base: dict[str, Any] = {"session_id": "bg-poison", "transcript_path": str(transcript)}
    # both from that folder: a compact SessionStart starts a copy job of its own
    fire("SessionStart", home, folder=poisoned, **base, source="compact")
    assert fire("PreCompact", home, folder=poisoned, **base, trigger="auto")[:2] == (0, "")
    assert wait_for((home / "transcripts" / "bg-poison.jsonl").exists, seconds=8)


def test_session_start_records_this_plugins_version(home: Path) -> None:
    assert fire("SessionStart", home, source="compact")[0] == 0
    version = load(".claude-plugin/plugin.json")["version"]
    assert (home / "logs" / "plugin-version").read_text(encoding="utf-8") == version


def test_the_installed_cli_reports_and_keeps_its_exit_code(home: Path) -> None:
    assert run(["memjoin", "consolidate", "next"], home=home) == (
        0,
        "nothing to consolidate\n",
        "",
    )
    code, out, err = run(["memjoin", "requeue", "s99"], home=home)
    assert code != 0
    assert out == ""
    assert err != ""
