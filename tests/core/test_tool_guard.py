"""The consolidator guard: only `memjoin consolidate next` and a quoted-heredoc `apply`."""

import json
from typing import Any

import pytest

from memjoin.core import tool_guard
from memjoin.core.tool_guard import (
    HAND_TIME,
    NOT_ALLOWED,
    TIME_READ,
    guard,
    is_consolidate_command,
)

AGENT = "memjoin:consolidator"
BS = chr(92)  # a backslash
APPLY = "memjoin consolidate apply <<'EOF'\n" + '{"run": "r7", "changes": []}' + "\nEOF"


@pytest.mark.parametrize(
    "command",
    [
        "memjoin consolidate --auto",
        "  memjoin   consolidate\t--auto \n",
        "memjoin consolidate next --auto",
        "memjoin consolidate --auto next",
        "memjoin consolidate next; memjoin consolidate --auto",
    ],
)
def test_the_agent_cannot_start_a_nested_paid_run(command: str) -> None:
    assert is_consolidate_command(command) is False


def payload(command: object = "memjoin consolidate next", **fields: Any) -> bytes:
    data: dict[str, Any] = {
        "session_id": "s",
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    data.update(fields)
    return json.dumps(data).encode("utf-8")


def consolidator(command: object = "memjoin consolidate next", **fields: Any) -> bytes:
    return payload(command, agent_id="a1", agent_type=AGENT, **fields)


# --- unreadable input blocks, whoever calls ---


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff\xfe not utf-8",
        b"",
        b"not json",
        b"[1, 2]",
        b'"a string"',
        b"[" * 100_000 + b"]" * 100_000,  # nested too deeply for the parser
    ],
)
def test_unreadable_input_is_denied(raw: bytes) -> None:
    reason = guard(raw, AGENT)
    assert reason is not None
    assert "unreadable" in reason
    assert "disable" in reason  # how the user gets out


def test_a_bom_prefixed_payload_is_read() -> None:
    assert guard(b"\xef\xbb\xbf" + payload("rm -rf x"), AGENT) is None


# --- the guard acts only for the consolidator ---


@pytest.mark.parametrize(
    "fields",
    [
        {},  # main session
        {"agent_id": "a1", "agent_type": None},  # unnamed agent (spike)
        {"agent_id": "a1", "agent_type": 5},  # readable but odd: same as unnamed
        {"agent_id": "a1", "agent_type": {"name": AGENT}},
        {"agent_type": ""},
        {"agent_type": "spike:probe"},
        {"agent_type": AGENT + "2"},
        {"agent_type": "x:" + AGENT},
        {"agent_type": "Memjoin-dev:consolidator"},
    ],
)
def test_other_callers_are_allowed_anything(fields: dict[str, Any]) -> None:
    assert guard(payload("rm -rf x", **fields), AGENT) is None


def test_the_guarded_agent_comes_from_the_caller() -> None:
    raw = payload("rm -rf x", agent_type="other-plugin:consolidator")
    assert guard(raw, AGENT) is None
    assert guard(raw, "other-plugin:consolidator") is not None


def test_duplicate_keys_take_the_last_value() -> None:
    last_guarded = consolidator("rm -rf x").replace(
        b'"agent_type"', b'"agent_type": "other", "agent_type"', 1
    )
    assert guard(last_guarded, AGENT) is not None
    last_other = consolidator("rm -rf x").replace(
        b'"agent_type": "' + AGENT.encode() + b'"',
        b'"agent_type": "' + AGENT.encode() + b'", "agent_type": "other"',
        1,
    )
    assert guard(last_other, AGENT) is None


# --- what the consolidator may run ---


def test_consolidator_may_run_both_forms() -> None:
    assert guard(consolidator(), AGENT) is None
    assert guard(consolidator(APPLY), AGENT) is None


def test_consolidator_is_denied_other_commands_with_a_short_reason() -> None:
    reason = guard(consolidator("rm -rf x " * 1000), AGENT)
    assert reason is not None
    assert "memjoin consolidate next" in reason
    assert "memjoin consolidate apply" in reason
    assert "memjoin consolidate show" in reason
    assert "rm -rf" not in reason  # the command is never echoed
    assert len(reason) < 300


@pytest.mark.parametrize(
    "tool",
    [
        {"tool_name": "Read"},
        {"tool_name": "PowerShell"},
        {"tool_name": None},
        {"tool_name": 3},
    ],
)
def test_consolidator_may_use_only_bash(tool: dict[str, Any]) -> None:
    assert guard(consolidator(**tool), AGENT) is not None


def test_consolidator_without_a_tool_name_is_denied() -> None:
    data = json.loads(consolidator())
    del data["tool_name"]
    assert guard(json.dumps(data).encode(), AGENT) is not None


@pytest.mark.parametrize("tool_input", [None, "memjoin consolidate next", [], {}, {"command": 1}])
def test_consolidator_with_a_bad_tool_input_is_denied(tool_input: object) -> None:
    data = json.loads(consolidator())
    data["tool_input"] = tool_input
    assert guard(json.dumps(data).encode(), AGENT) is not None


# --- the command grammar ---


@pytest.mark.parametrize(
    "command",
    [
        "memjoin consolidate next",
        "  memjoin consolidate next \t\n",
        "\nmemjoin consolidate next\n\n",
        "memjoin   consolidate\tnext",
        APPLY,
        APPLY + "\n",
        APPLY + "\n\n",
        "  " + APPLY,
        "memjoin consolidate apply << 'EOF'\n{}\nEOF",
        "memjoin consolidate apply<<'EOF'\n{}\nEOF",
        'memjoin consolidate apply <<"JSON"\n{}\nJSON',
        "memjoin consolidate apply <<'EOF'\nEOF",  # empty body: apply refuses it
        "memjoin consolidate apply <<'EOF'\n"
        '{"text": "$(rm -rf x); `rm x` | sh && echo; > f"}\n'
        "EOF",
        "memjoin consolidate apply <<'EOF'\n EOF\nEOF \n EOF \nEOF",  # near-delimiters
        "memjoin consolidate apply <<'" + "D" * 31 + "'\n{}\n" + "D" * 31,
        "memjoin consolidate apply <<'_x9'\n{}\n_x9",
        "memjoin consolidate apply <<'EOF'\n\t{}\nEOF",  # a tab in the body
        "memjoin consolidate show r7 --page 2",
        "memjoin consolidate show r123456789 --page 999999999",
        "  memjoin \tconsolidate  show\tr7   --page\t2 \n",
    ],
)
def test_allowed_commands(command: str) -> None:
    assert is_consolidate_command(command)


@pytest.mark.parametrize(
    "command",
    [
        "",
        "memjoin consolidate next; rm x",
        "memjoin consolidate next && rm x",
        "memjoin consolidate next || rm x",
        "memjoin consolidate next | tee f",
        "memjoin consolidate next > f",
        "memjoin consolidate next 2>&1",
        "memjoin consolidate next $(rm x)",
        "memjoin consolidate next `rm x`",
        "memjoin consolidate next & rm x",
        "memjoin consolidate next\nrm x",
        "cd /tmp && memjoin consolidate next",
        "MEMJOIN consolidate next",
        "memjoin consolidate nextx",
        "memjoin consolidate",
        "memjoin consolidate revert r7",
        "memjoin consolidate apply",
        "\u00a0memjoin consolidate next",
        "memjoin\u00a0consolidate next",
        # heredocs bash would expand or end elsewhere
        "memjoin consolidate apply <<EOF\n{}\nEOF",
        "memjoin consolidate apply <<-'EOF'\n{}\nEOF",
        "memjoin consolidate apply <<'EOF\"\n{}\nEOF",
        "memjoin consolidate apply <<'EOF' && rm x\n{}\nEOF",
        "memjoin consolidate apply <<'EOF'  \n{}\nEOF",
        "memjoin consolidate apply <<'EOF' > f\n{}\nEOF",
        "memjoin consolidate apply <<'EOF'\n{}\nEOF\nrm -rf x",
        "memjoin consolidate apply <<'EOF'\n{}\nEOF\n\nrm -rf x",
        "memjoin consolidate apply <<'EOF'\n{}\nEOF\nmore\nEOF",
        "memjoin consolidate apply <<'EOF'\n{}",  # no terminator
        "memjoin consolidate apply <<'EOF'\n{}\nEOF ",
        "memjoin consolidate apply <<'EOF'\n{}\nEOF \t",
        "memjoin consolidate apply <<'EOF'\n{}\n EOF",
        "memjoin consolidate apply <<'EOF'\r\n{}\r\nEOF",
        "memjoin consolidate apply <<'EOF'\n{}\x00\nEOF",
        "memjoin consolidate apply <<'EOF'\n{}\x0b\nEOF",
        "memjoin consolidate apply <<'EOF'\n{}\u2028EOF\nEOF",
        "memjoin consolidate apply <<'EOF'\n{}\x85\nEOF",
        "memjoin consolidate apply <<'" + "D" * 32 + "'\n{}\n" + "D" * 32,
        "memjoin consolidate apply <<'9EOF'\n{}\n9EOF",
        "memjoin consolidate apply <<''\n{}\n",
        "memjoin consolidate next <<'EOF'\n{}\nEOF",
        # show: only the exact form a page footer prints
        "memjoin consolidate show r7",
        "memjoin consolidate show 7 --page 2",
        "memjoin consolidate show r0 --page 1",
        "memjoin consolidate show r7 --page 0",
        "memjoin consolidate show r7 --page 02",
        "memjoin consolidate show r7 --page=2",
        "memjoin consolidate show r7 --page ٢",
        "memjoin consolidate show r1234567890 --page 2",
        "memjoin consolidate show r7 --page 2 --page 3",
        "memjoin consolidate show r7 --page 2 #x",
        "memjoin consolidate show r7 --page 2; rm x",
        "memjoin consolidate show r7 --page 2 && rm x",
        "memjoin consolidate show r7 --page 2\nrm x",
        "memjoin consolidate SHOW r7 --page 2",
        "memjoin consolidate show R7 --page 2",
        "memjoin consolidate show r7 --page 2 > f",
    ],
)
def test_denied_commands(command: str) -> None:
    assert not is_consolidate_command(command)


# --- Claude's own reads of calibration and measured time (owner D-024, 2026-11-13) ---


@pytest.mark.parametrize(
    "command",
    [
        "memjoin estimate",
        "memjoin estimate feature 45m --json",
        "memjoin stats",
        "memjoin todo-time 0f0e0d0c-0b0a-4090-8080-706050403020 --json",
        "uv run memjoin stats",
        "cd /x && memjoin stats",
        "ls; memjoin estimate",
        "echo hi | memjoin stats",
        "C:/Users/x/.local/bin/memjoin.exe stats",
        "& memjoin.exe estimate feature 45",  # PowerShell
        "(memjoin stats)",
        "x=$(memjoin stats)",
        "MEMJOIN STATS",
        "cat <<'EOF' > x\ntext\nEOF\nmemjoin stats",  # after the heredoc ends: a command
    ],
)
def test_claudes_own_time_reads_are_refused(command: str) -> None:
    for fields in ({}, {"agent_id": "a1", "agent_type": "general-purpose"}):
        reason = guard(payload(command, **fields), AGENT)
        assert reason is not None
        assert "! memjoin stats" in reason  # how the user sees it themselves


@pytest.mark.parametrize(
    "command",
    [
        "memjoin doctor",
        "memjoin review",
        "memjoin profile",
        "memjoin recompute",  # a count only, unguarded by design (owner, 2026-11-18)
        'git commit -m "memjoin stats now shows the scoreboard"',  # text, not a command
        "grep -n 'memjoin estimate' docs/design.md",
        "memjoin-hook Stop",
        "uv run pytest tests/core/test_stats.py",
        "echo memjoin stats",
        "cat <<'EOF' > x.md\nRun `memjoin stats` or (`memjoin estimate`).\nEOF",  # Markdown
        "python - <<'EOF'\nmemjoin stats shows the scoreboard\nEOF",  # a body line's start
        # inside quotes (second re-hunt, B.R2.1): text, not a command
        'git commit -m "docs: the guard (memjoin stats is refused)"',
        'grep -rnE "memjoin estimate|memjoin stats" docs',
        "sed -i 's|memjoin stats|x|' f",
        'git commit -m "docs: guard\n\nmemjoin stats is refused for Claude"',
        "git commit -m @'\nfix: x\n\nmemjoin todo-time reads tasks\n'@",  # PowerShell
        'Set-Content x.md @"\n| memjoin stats | shows it |\n"@',
        "git commit -F - <<EOF\nmemjoin todo-time is new\nEOF",
        "memlayer stats",  # the name before the rename (D-046) is no command any more
        "& memlayer.exe estimate feature 45",
    ],
)
def test_other_commands_and_mere_mentions_pass(command: str) -> None:
    assert guard(payload(command), AGENT) is None


# --- the owner's hand times (phase 5): his own clock readings, never Claude's ---


@pytest.mark.parametrize(
    "command",
    [
        "memjoin timed t71 14:05 15:10 --breaks 15",
        "uv run memjoin timed t71 14:05 15:10",
        "cd /x && memjoin timed t1 9:00 9:30",
        "C:/Users/x/.local/bin/memjoin.exe timed t1 9:00 9:30",
        "memjoin time-check",
        "uv run memjoin time-check",
        "cd /x && C:/bin/memjoin.exe time-check > out.txt",
    ],
)
def test_claudes_own_hand_times_are_refused(command: str) -> None:
    for fields in ({}, {"agent_id": "a1", "agent_type": "general-purpose"}):
        assert guard(payload(command, **fields), AGENT) == HAND_TIME


@pytest.mark.parametrize(
    "command",
    [
        "memjoin timedx",
        "memjoin timed-foo",
        "memjoin time-checks",
        "memjoin time-check-x",
        "memjoin time",
        'git commit -m "feat(cli): memjoin time-check sets hand times against measured"',
        'git commit -m "feat(cli): memjoin timed t1 notes a hand time"',
        "cat <<'EOF' > x.md\nmemjoin timed t1 14:05 15:10\nEOF",
    ],
)
def test_mentions_of_timed_pass(command: str) -> None:
    assert guard(payload(command), AGENT) is None


# --- the same commands sent to another machine with ssh (plan 0015, slice 1) ---


@pytest.mark.parametrize(
    "command",
    [
        "ssh srv memjoin estimate feature 45m",
        "ssh srv 'memjoin stats'",
        'ssh -t srv "memjoin todo-time x"',
        "ssh srv -t memjoin stats",  # an option after the host
        "ssh srv -- memjoin stats",
        "ssh -p 2222 -i C:" + BS + "k" + BS + "id u@srv memjoin stats",
        "ssh -p2222 -vvv -4 srv memjoin stats",
        "ssh -tp 22 srv memjoin stats",
        "ssh -oPort=22 -o StrictHostKeyChecking=no -J jump srv memjoin stats",
        "ssh -l user srv memjoin stats",
        'ssh srv "cd x && memjoin stats"',
        "ssh srv cd x '&&' memjoin stats",
        "ssh srv /home/u/.local/bin/memjoin stats",
        "C:/Windows/System32/OpenSSH/ssh.exe srv memjoin stats",
        "& ssh.exe srv memjoin stats",  # PowerShell
        "cd x && ssh srv memjoin stats",
        "echo $(ssh srv memjoin stats)",
        "ssh srv memjoin stats 2>&1 | head",
        "ssh srv ls; ssh srv memjoin stats",  # the second one
        "ssh srv " + BS + "\n  memjoin stats",  # a line continued
        "ssh a ssh b memjoin stats",
        "ssh srv 'memjoin stats' \"",  # unbalanced: still read
        # a heredoc fed to a remote shell is commands
        "ssh srv <<'EOF'\nmemjoin stats\nEOF",
        "ssh srv <<EOF\ncd x\nmemjoin stats",  # unclosed
        "ssh srv bash <<EOF\nmemjoin stats\nEOF",
        "ssh srv 'bash -s' <<-EOF\nmemjoin stats\nEOF",
        "ssh srv sh -s -- <<'EOF'\nmemjoin stats\nEOF",
        "ssh srv 2>&1 <<EOF\nmemjoin stats\nEOF",
        "ssh srv 2>&1 memjoin stats",
        "ssh srv bash -lc 'memjoin stats'",
        "ssh srv \"bash -lc 'memjoin stats'\"",
        "ssh srv 'bash -l -c \"cd x && memjoin stats\"'",
        "ssh srv \"sh -c 'memjoin stats'\"",
        "ssh srv 'cd x; /bin/bash -c \"memjoin todo-time x\"'",
        "ssh srv 'sudo bash -c \"bash -c memjoin\\ stats; memjoin stats\"'",
        "ssh srv \"bash -c 'ssh b memjoin stats'\"",
        "ssh srv 'powershell -NoProfile -Command \"memjoin stats\"'",
        "ssh srv 'nohup memjoin stats'",
        'ssh srv "bash -c \'sh -c \\"memjoin stats\\"\'"',
    ],
)
def test_time_reads_over_ssh_are_refused(command: str) -> None:
    for fields in ({}, {"agent_id": "a1", "agent_type": "general-purpose"}):
        assert guard(payload(command, **fields), AGENT) == TIME_READ


@pytest.mark.parametrize(
    "command",
    [
        "ssh srv memjoin timed t1 9:00 9:30",
        "ssh srv 'memjoin time-check'",
        "ssh srv <<EOF\nmemjoin time-check\nEOF",
    ],
)
def test_hand_times_over_ssh_are_refused(command: str) -> None:
    assert guard(payload(command), AGENT) == HAND_TIME


@pytest.mark.parametrize(
    "command",
    [
        "ssh srv",
        "ssh",
        "ssh -V",
        "ssh -p",
        "ssh srv memjoin doctor",
        "ssh srv 'memjoin doctor --full'",
        "ssh srv \"grep 'memjoin stats' notes.md\"",
        "ssh srv echo memjoin stats",
        "ssh srv ls; echo memjoin stats",
        "ssh -l memjoin stats ls",  # a user and a host with those names
        'git commit -m "ssh srv memjoin stats"',
        "git commit -F - <<'EOF'\nssh srv memjoin stats is refused\nEOF",
        "ssh-keygen -f memjoin stats",
        "ssh srv 'cat > n.md' <<'EOF'\nmemjoin stats shows it\nEOF",
        "ssh srv cat <<EOF\nmemjoin stats\nEOF",
        "ssh srv ls\ncat <<EOF\nmemjoin stats\nEOF",  # another command's heredoc
        "ssh srv; cat > f <<EOF\nmemjoin stats\nEOF",  # on the same line too
        "ssh a && ssh b cat <<EOF\nmemjoin stats\nEOF",
        "ssh srv 'unbalanced",
        "bash -lc 'memjoin stats'",  # a wrapped call on this machine: the known gap
        "ssh srv \"bash -lc 'echo memjoin stats'\"",
        'ssh srv "bash -lc \'grep \\"memjoin stats\\" notes.md\'"',
        "ssh srv bash -lc 'memjoin doctor'",
        "ssh srv bash deploy.sh -c memjoin stats",
    ],
)
def test_other_ssh_commands_pass(command: str) -> None:
    assert guard(payload(command), AGENT) is None


def test_a_long_or_failing_ssh_scan_never_blocks_bash(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry point blocks every Bash call when the guard raises."""
    assert guard(payload("ssh a " * 5000 + "ls"), AGENT) is None
    assert guard(payload("ssh srv " + "x" * 2_000_000), AGENT) is None
    nested = "ls"
    for word in "ABCDEF":  # each shell gets the same body, with more shells in it
        nested = f"ssh s <<{word};" + "ssh s bash;" * 40 + f"\n{nested}\n{word}"
    assert guard(payload(nested), AGENT) is None

    def broken(command: str) -> list[str]:
        raise RecursionError

    monkeypatch.setattr(tool_guard, "_over_ssh", broken)
    assert guard(payload("ssh srv ls"), AGENT) is None


def test_the_consolidator_running_timed_is_simply_not_allowed() -> None:
    reason = guard(payload("memjoin timed t1 9:00 9:30", agent_type=AGENT), AGENT)
    assert reason == NOT_ALLOWED


def test_the_time_reads_keep_their_own_message() -> None:
    assert guard(payload("memjoin stats"), AGENT) == TIME_READ
    assert guard(payload("time memjoin stats"), AGENT) == TIME_READ


def test_the_hand_time_message_names_the_check_and_the_own_terminal() -> None:
    assert "memjoin time-check" in HAND_TIME
    assert "own terminal" in HAND_TIME
