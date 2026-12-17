"""`memjoin forget`: the list and y/N, ids only outside a terminal, the report, the git
history reset, `--finish` and `--abort` (slice 6 cycle 12b)."""

import io
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from git_safety import temp_only
from memjoin.adapters.cli import exporting, forgetting
from memjoin.adapters.cli.main import _interactive, main
from memjoin.core import forget_flow
from memjoin.core.backups import backup_lock
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.forget_flow import PENDING_NAME, pending
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)
GIT = shutil.which("git")
needs_git = pytest.mark.skipif(GIT is None, reason="git not installed")
TEXT = "uses zqxcliword for statistics"
STATED = Provenance(Source.STATED)


def cli(
    home: Path, *argv: str, tty: bool = True, answer: bytes = b"", git: str | None = GIT
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        stdin=io.BytesIO(answer),
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=git,
        tty=tty,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    empty = tmp_path / "gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    h = tmp_path / "memory"
    assert cli(h, "init")[0] == 0
    return h


def memory(home: Path) -> Memory:
    return Memory(connect(home / "memory.db"), FixedClock(NOW), UTC)


def add(home: Path, text: str = TEXT) -> int:
    return memory(home).add_fact(text, Category.TOOLING, confidence=0.9, provenance=STATED).fact.id


def count(home: Path, table: str = "facts") -> int:
    conn = connect(home / "memory.db")
    try:
        return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()


def git(home: Path, *args: str) -> str:
    assert GIT is not None
    done = subprocess.run(
        [GIT, "-C", str(temp_only(home)), *args], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


# --- the question ---


def test_a_record_added_while_the_question_waits_forgets_nothing(home: Path) -> None:
    """Wave 2, A1.5: a record added under the episode while the prompt waited was deleted
    without being shown."""
    mem = memory(home)
    e = mem.add_episode(EpisodeKind.PROJECT, "diary", provenance=STATED, path="/w/d").id
    mem.add_fact(
        "writes daily", Category.SITUATION, confidence=0.9, provenance=STATED, episode_id=e
    )

    class Answer(io.BytesIO):
        def readline(self, size: int | None = -1) -> bytes:
            memory(home).add_fact(
                "writes nightly",
                Category.SITUATION,
                confidence=0.9,
                provenance=STATED,
                episode_id=e,
            )
            return b"y\n"

    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["forget", f"e{e}", "--with-dependents"],
        stdout=out,
        stderr=err,
        stdin=Answer(),
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=GIT,
        tty=True,
    )
    assert code == 1
    assert err.getvalue().count("\n") == 1
    assert "changed since they were shown" in err.getvalue()
    assert "forgot" not in out.getvalue()
    assert count(home) == 2  # both facts still there


def test_a_domain_id_too_large_is_one_line(home: Path) -> None:
    """Wave 2, A1.11: `d9999999999999999999` reached SQLite and crashed with OverflowError."""
    code, out, err = cli(home, "forget", "d9999999999999999999", "--yes")
    assert (code, out) == (1, "")
    assert err.count("\n") == 1
    assert "not a record id" in err
    assert "Traceback" not in err
    assert not (home / "forget-pending.json").exists()


def test_a_terminal_shows_the_text_and_asks(home: Path) -> None:
    f = add(home)
    code, out, err = cli(home, "forget", f"f{f}", answer=b"y\n")
    assert code == 0, err
    assert TEXT in out
    assert "[y/N]" in out
    assert f"f{f}" in out.split("[y/N]")[1]  # the report names what went
    assert "can't reach" in out
    assert count(home) == 0


@pytest.mark.parametrize("answer", [b"n\n", b"\n", b"", b"yes please\n"])
def test_anything_but_yes_forgets_nothing(home: Path, answer: bytes) -> None:
    f = add(home)
    code, out, _ = cli(home, "forget", f"f{f}", answer=answer)
    assert code == 1
    assert "nothing forgotten" in out
    assert count(home) == 1
    assert pending(home) is None


@pytest.mark.parametrize("answer", [b"Y\n", b" yes \n"])
def test_yes_in_any_case(home: Path, answer: bytes) -> None:
    f = add(home)
    assert cli(home, "forget", f"f{f}", answer=answer)[0] == 0


def test_yes_flag_skips_the_question(home: Path) -> None:
    f = add(home)
    code, out, _ = cli(home, "forget", f"f{f}", "--yes")
    assert code == 0
    assert "[y/N]" not in out
    assert count(home) == 0


# --- the off-machine backup (phase 6 slice 6, owner Q2: print the command, never run it) ---

HINT = "off-machine backup: run sysbackup forget-history memjoin"


def sysbackup_set_up() -> None:
    folder = Path(os.environ["SYSBACKUP_HOME"])  # the test's own (autouse fixture)
    (folder / "config.toml").write_text('repository = "r"\n', encoding="utf-8")


def test_a_done_forget_names_the_off_machine_history(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f, g = add(home), add(home, "uses qwvbnword for plots")
    _, without, _ = cli(home, "forget", f"f{f}", "--yes")
    sysbackup_set_up()
    calls: list[object] = []
    real = subprocess.run

    def watching(argv: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(argv)
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", watching)
    code, with_hint, _ = cli(home, "forget", f"f{g}", "--yes")
    assert code == 0
    assert HINT in with_hint.splitlines()
    assert HINT not in without
    assert not any("sysbackup" in str(c) for c in calls)  # printed, never run


def test_no_hint_when_nothing_was_forgotten(home: Path) -> None:
    sysbackup_set_up()
    f = add(home)
    _, out, _ = cli(home, "forget", f"f{f}", answer=b"n\n")
    assert HINT not in out


# --- outside a terminal (owner decision 8) ---


def test_outside_a_terminal_ids_only_and_yes_required(home: Path) -> None:
    f = add(home)
    code, out, err = cli(home, "forget", f"f{f}", tty=False)
    assert code == 1
    assert f"f{f}" in out
    assert "--yes" in out + err
    assert "zqxcliword" not in out + err
    assert count(home) == 1


def test_outside_a_terminal_with_yes(home: Path) -> None:
    f = add(home)
    code, out, err = cli(home, "forget", f"f{f}", "--yes", tty=False)
    assert code == 0, err
    assert "zqxcliword" not in out + err
    assert count(home) == 0


# --- git and the export ---


@needs_git
def test_a_forget_without_git_but_with_a_repository_stays_pending(home: Path) -> None:
    """Wave 2, A1.2: no git on PATH counted as done, though the data dir's repository still
    held the text in its old commits."""
    f = add(home)
    assert cli(home, "export")[0] == 0
    code, out, err = cli(home, "forget", f"f{f}", "--yes", git=None)
    assert code != 0
    assert "git not found" in out + err
    assert "--finish" in out + err
    code, out, err = cli(home, "forget", "--finish")  # with git again
    assert code == 0, err
    assert "history reset" in out
    assert git(home, "rev-list", "--all", "--count") == "1"


@needs_git
def test_the_git_history_is_replaced(home: Path) -> None:
    f = add(home)
    assert cli(home, "export")[0] == 0
    add(home, "likes worked examples")
    assert cli(home, "export")[0] == 0
    git(home, "tag", "before")
    assert int(git(home, "rev-list", "--all", "--count")) >= 2
    code, out, err = cli(home, "forget", f"f{f}", "--yes")
    assert code == 0, err
    assert "history reset" in out
    assert git(home, "rev-list", "--all", "--count") == "1"
    assert git(home, "tag") == ""
    objects = subprocess.run(
        [GIT or "git", "-C", str(home), "cat-file", "--batch-all-objects", "--batch"],
        capture_output=True,
        check=False,
    ).stdout
    assert b"zqxcliword" not in objects
    assert b"worked examples" in objects  # the current export is still committed
    assert git(home, "reflog", "--all") == ""


def test_no_repository_is_fine(home: Path) -> None:
    shutil.rmtree(home / ".git", ignore_errors=True)
    f = add(home)
    code, out, _ = cli(home, "forget", f"f{f}", "--yes")
    assert code == 0
    assert "no repository" in out


def test_a_failed_export_names_finish_and_finish_completes(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = add(home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(exporting, "write_export", boom)
    code, out, _ = cli(home, "forget", f"f{f}", "--yes")
    assert code == 1
    assert "--finish" in out
    monkeypatch.undo()
    code, out, err = cli(home, "forget", "--finish")
    assert code == 0, err
    assert pending(home) is None


# --- abort, pending, usage ---


def test_abort_drops_an_unfinished_forget(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = add(home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    assert cli(home, "forget", f"f{f}", "--yes")[0] == 1
    monkeypatch.undo()
    code, out, _ = cli(home, "forget", "--abort")
    assert code == 0
    assert f"f{f}" in out
    assert "nothing was deleted" in out
    assert not (home / PENDING_NAME).exists()
    assert count(home) == 1


def test_a_pending_forget_blocks_a_new_one(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = add(home)
    g = add(home, "likes worked examples")
    monkeypatch.setattr(exporting, "write_export", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    cli(home, "forget", f"f{f}", "--yes")
    monkeypatch.undo()
    code, out, err = cli(home, "forget", f"f{g}", "--yes")
    assert code == 1
    assert "--finish" in out + err


@pytest.mark.parametrize(
    "argv", [["forget"], ["forget", "f1", "--finish"], ["forget", "--finish", "--abort"]]
)
def test_usage_errors(home: Path, argv: list[str]) -> None:
    assert cli(home, *argv)[0] == 2


def test_dependents_are_listed_and_taken_with_the_flag(home: Path) -> None:
    mem = memory(home)
    e = mem.add_episode(EpisodeKind.EDUCATION, "Bachelor project", provenance=STATED).id
    f = mem.add_fact(
        "writes in LaTeX daily", Category.TOOLING, confidence=0.9, provenance=STATED, episode_id=e
    ).fact.id
    code, out, err = cli(home, "forget", f"e{e}", "--yes")
    assert code == 1
    assert err == f"has dependents: f{f} (add --with-dependents to forget them too)\n"
    assert out == ""
    assert cli(home, "forget", f"e{e}", "--with-dependents", answer=b"y\n")[0] == 0
    assert count(home) == 0
    assert count(home, "episodes") == 0


def test_a_busy_lock(home: Path) -> None:
    f = add(home)
    with backup_lock(home / "backups"):
        code, _, err = cli(home, "forget", f"f{f}", "--yes")
    assert code == 1
    assert "busy" in err
    assert pending(home) is None


def test_unknown_and_malformed_refs(home: Path) -> None:
    assert cli(home, "forget", "f999", "--yes")[0] == 1
    assert cli(home, "forget", "nonsense", "--yes")[0] == 1


# --- the report's reach lines ---


def test_a_short_text_is_named(home: Path) -> None:
    f = add(home, "uses R")
    _, out, _ = cli(home, "forget", f"f{f}", "--yes")
    assert "1 short text" in out


def test_an_open_session_is_named(home: Path) -> None:
    conn = connect(home / "memory.db")
    s = (
        Sessions(conn, FixedClock(NOW))
        .start("ext9", cwd="/w", transcript_src=None, source=StartSource.STARTUP)
        .id
    )
    conn.close()
    _, out, _ = cli(home, "forget", f"s{s}", "--yes")
    assert "the session is still going: what it says next is logged again" in out


# --- the terminal check ---


class Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.mark.parametrize(
    ("stdin", "stdout", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_interactive_needs_both_ends(stdin: bool, stdout: bool, expected: bool) -> None:
    assert _interactive(Stream(stdin), Stream(stdout)) is expected


def test_forgetting_module_is_used() -> None:
    assert callable(forgetting.run_forget)


# --- added after the case review ---


@needs_git
def test_the_reset_clears_every_other_ref_and_is_safe_to_repeat(home: Path) -> None:
    add(home)
    assert cli(home, "export")[0] == 0
    git(home, "tag", "t1")
    git(home, "branch", "side")
    add(home, "likes worked examples")
    assert cli(home, "export")[0] == 0
    clock = FixedClock(NOW)
    assert exporting.reset_history(home, clock, UTC, GIT) == ("reset", "")
    assert git(home, "for-each-ref", "--format=%(refname)").split() == [
        git(home, "symbolic-ref", "HEAD")
    ]
    assert exporting.reset_history(home, clock, UTC, GIT) == ("reset", "")
    assert git(home, "rev-list", "--all", "--count") == "1"


@needs_git
def test_a_detached_head_is_refused_untouched(home: Path) -> None:
    add(home)
    assert cli(home, "export")[0] == 0
    add(home, "likes worked examples")
    assert cli(home, "export")[0] == 0
    git(home, "checkout", "-q", "--detach")
    before = git(home, "rev-list", "--all", "--count")
    status, note = exporting.reset_history(home, FixedClock(NOW), UTC, GIT)
    assert status == "failed"
    assert "detached" in note
    assert git(home, "rev-list", "--all", "--count") == before


def test_dependents_outside_a_terminal_carry_no_text(home: Path) -> None:
    mem = memory(home)
    e = mem.add_episode(EpisodeKind.EDUCATION, "zqxepisode title", provenance=STATED).id
    mem.add_fact(TEXT, Category.TOOLING, confidence=0.9, provenance=STATED, episode_id=e)
    code, out, err = cli(home, "forget", f"e{e}", "--yes", tty=False)
    assert code == 1
    assert "zqx" not in out + err


def test_without_a_repository_the_forget_is_done_even_without_git(home: Path) -> None:
    """No repository, no history to clean (with one, see A1.2 above: it stays pending)."""
    shutil.rmtree(home / ".git", ignore_errors=True)
    f = add(home)
    code, out, _ = cli(home, "forget", f"f{f}", "--yes", git=None)
    assert code == 0
    assert "no repository" in out


@pytest.mark.parametrize("status", ["skipped", "failed"])
def test_a_reset_that_doesnt_happen_keeps_the_forget_open(
    home: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    f = add(home)
    monkeypatch.setattr(exporting, "reset_history", lambda *a, **k: (status, "x"))
    code, out, err = cli(home, "forget", f"f{f}", "--yes", tty=False)
    assert code == 1
    assert "--finish" in out
    state = pending(home)
    assert state is not None
    assert state.step.value == "scrubbed"
    assert "zqxcliword" not in out + err


def test_finish_flags(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = add(home)
    monkeypatch.setattr(exporting, "write_export", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    cli(home, "forget", f"f{f}", "--yes")
    monkeypatch.undo()
    assert cli(home, "forget", "--finish", "--with-dependents")[0] == 2
    with backup_lock(home / "backups"):
        pass  # finish at SCRUBBED needs no lock
    code, out, _ = cli(home, "forget", "--finish", "--yes")
    assert code == 0
    assert "memjoin can't reach:" in out
    assert "short text" not in out  # no conditional items without the set


def test_finish_while_busy_keeps_the_pending_file(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = add(home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    cli(home, "forget", f"f{f}", "--yes")
    monkeypatch.undo()
    with backup_lock(home / "backups"):
        code, _, err = cli(home, "forget", "--finish")
    assert code == 1
    assert "busy" in err
    assert pending(home) is not None


def test_the_fixed_reach_list_follows_every_forget(home: Path) -> None:
    f = add(home)
    _, out, _ = cli(home, "forget", f"f{f}", "--yes")
    for item in ("Claude Code's own transcript", "their own words", "free space", "migration 0006"):
        assert item in out


def test_the_terminal_list_shows_counts_dependents_and_the_warning(home: Path) -> None:
    mem = memory(home)
    e = mem.add_episode(EpisodeKind.EDUCATION, "Bachelor project", provenance=STATED).id
    mem.add_fact(TEXT, Category.TOOLING, confidence=0.9, provenance=STATED, episode_id=e)
    _, out, _ = cli(home, "forget", f"e{e}", "--with-dependents", answer=b"n\n")
    assert "Bachelor project" in out
    assert TEXT in out
    assert "2 records" in out
    assert "This can't be undone." in out


def test_yes_in_a_terminal_still_shows_the_list(home: Path) -> None:
    f = add(home)
    _, out, _ = cli(home, "forget", f"f{f}", "--yes")
    assert TEXT in out


def test_abort_without_or_after(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, _, err = cli(home, "forget", "--abort")
    assert code == 1
    assert "no unfinished" in err
    f = add(home)
    monkeypatch.setattr(exporting, "write_export", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    cli(home, "forget", f"f{f}", "--yes")
    code, _, err = cli(home, "forget", "--abort")
    assert code == 1
    assert "--finish" in err


class Broken(io.StringIO):
    def isatty(self) -> bool:
        raise ValueError("closed")


def test_a_stream_that_cant_say_is_no_terminal() -> None:
    assert _interactive(Broken(), Stream(True)) is False


# --- the SessionStart job ---


def sweep(home: Path) -> None:
    from memjoin.adapters.cli import hook

    conn = connect(home / "memory.db")
    try:
        hook._finish_forget(conn, home, FixedClock(NOW), "_sweep")
    finally:
        conn.close()


def errors(home: Path) -> list[str]:
    path = home / "logs" / "hook-errors.log"
    return path.read_text().splitlines() if path.exists() else []


def test_the_session_start_job_finishes_a_forget(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = add(home)
    monkeypatch.setattr(exporting, "write_export", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    cli(home, "forget", f"f{f}", "--yes")
    monkeypatch.undo()
    sweep(home)
    assert pending(home) is None
    assert errors(home) == []


@needs_git
def test_the_session_start_job_waits_quietly_for_git(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, A1.2: without git it would run a full export and log a line at every start."""
    f = add(home)
    assert cli(home, "export")[0] == 0
    cli(home, "forget", f"f{f}", "--yes", git=None)
    assert pending(home) is not None
    monkeypatch.setattr("memjoin.adapters.cli.hook.shutil.which", lambda _: None)
    called: list[int] = []
    monkeypatch.setattr(exporting, "write_export", lambda *a, **k: called.append(1))
    sweep(home)
    assert (pending(home) is not None, called, errors(home)) == (True, [], [])


def test_the_session_start_job_is_quiet_while_busy(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memjoin.adapters.cli import hook

    f = add(home)

    def boom(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(forget_flow, "scrub_backups", boom)
    cli(home, "forget", f"f{f}", "--yes")
    monkeypatch.undo()
    monkeypatch.setattr(hook, "FORGET_WAIT_S", 0.0)
    with backup_lock(home / "backups"):
        sweep(home)
    assert errors(home) == []
    assert pending(home) is not None


def test_a_damaged_pending_file_is_one_hook_error(home: Path) -> None:
    (home / PENDING_NAME).write_text("{broken")
    sweep(home)
    assert [line.split()[1:] for line in errors(home)] == [["_sweep", "forget", "StorageError"]]


def test_a_failed_finish_leaves_the_rest_of_housekeeping_running(home: Path) -> None:
    from memjoin.adapters.cli import hook

    (home / PENDING_NAME).write_text("{broken")
    conn = connect(home / "memory.db")
    try:
        hook._housekeeping(conn, home, FixedClock(NOW), "_sweep")
    finally:
        conn.close()
    assert (home / "backups" / "memory-2026-11-06.db").is_file()


def test_the_usage_error_says_what_is_wrong(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(home, "forget")[0] == 2
    message = capsys.readouterr().err  # argparse writes to the process's stderr
    assert "give a ref" in message
    assert "not allowed with" not in message


@pytest.mark.parametrize(
    ("files", "line"),
    [(1, "1 line blanked in 1 copy"), (2, "2 lines blanked in 2 copies")],
)
def test_the_transcript_line_counts_copies(home: Path, files: int, line: str) -> None:
    """Slice 6 fix 17f: `1 copy`, not `1 copies` (and `1 line`, found in the 17g dry run)."""
    (home / "transcripts").mkdir(parents=True, exist_ok=True)
    for n in range(files):
        (home / "transcripts" / f"s{n}.jsonl").write_text(
            json.dumps({"type": "user", "text": TEXT}) + "\n", encoding="utf-8"
        )
    f = add(home)
    _, out, _ = cli(home, "forget", f"f{f}", answer=b"y\n")
    assert f"transcripts: {line}\n" in out
