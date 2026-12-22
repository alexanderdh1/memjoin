"""The hooks in look-up mode (decisions, 2026-12-20, item 10): a session that started in it
gets no records pushed, and everything else the hooks do stays."""

import io
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli.hook import main
from memjoin.core import delivery
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import lookup_file, lookup_next_file, untimed_turn_file
from memjoin.core.push import NAMED_IN_PROMPT, UNTIMED_LINE

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
LOOKUP = '[memory]\ndelivery = "lookup"\n'
PUSH = '[memory]\ndelivery = "push"\n'
CHESS = "memjoin · relevant\nplays chess in a club (f9)"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A set-up data folder in look-up mode, with one record that "chess" clearly matches."""
    h = tmp_path / "memory"
    h.mkdir()
    with closing(connect(h / "memory.db")) as conn:
        migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
        conn.executemany(
            "INSERT INTO facts (uuid, text, category, confidence, recorded_at) "
            "VALUES (?, ?, 'other', 0.9, '2026-11-01T12:00:00Z')",
            [(f"filler-{i}", f"filler record number {i}") for i in range(8)],
        )
        Memory(conn, FixedClock(NOW)).add_fact(
            "plays chess in a club",
            Category.INTEREST,
            provenance=Provenance(Source.STATED),
            confidence=0.9,
        )
    setting(h, LOOKUP)
    return h


def setting(home: Path, text: str) -> None:
    (home / "config.toml").write_text(text, encoding="utf-8")


def at(seconds: float) -> datetime:
    return NOW + timedelta(seconds=seconds)


SPAWNED: list[list[str]] = []


@pytest.fixture(autouse=True)
def _no_jobs_yet() -> None:
    SPAWNED.clear()


def call(home: Path, event: str, after: float = 0, ext_id: str = "s1", **fields: Any) -> str:
    """What Claude gets from one hook; the jobs it asks for go to `SPAWNED`."""
    body = {"session_id": ext_id, "cwd": CWD, "hook_event_name": event, **fields}
    out = io.StringIO()
    code = main(
        [event],
        stdin=json.dumps(body).encode(),
        stdout=out,
        env={"MEMORY_HOME": str(home)},
        now=at(after),
        spawn=SPAWNED.append,
    )
    assert code == 0
    if not out.getvalue():
        return ""
    return str(json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"])


def start(home: Path, ext_id: str = "s1", source: str = "startup", after: float = 0) -> str:
    return call(home, "SessionStart", after, ext_id, source=source)


def ask(home: Path, ext_id: str = "s1", after: float = 1, text: str = "any chess tips?") -> str:
    return call(home, "UserPromptSubmit", after, ext_id, prompt=text)


def end(home: Path, reason: str, ext_id: str = "s1", after: float = 60, **fields: Any) -> None:
    call(home, "SessionEnd", after, ext_id, reason=reason, **fields)


def db(home: Path) -> sqlite3.Connection:
    return connect(home / "memory.db")


def prompt_rows(home: Path) -> list[list[str]]:
    with closing(db(home)) as conn:
        rows = conn.execute("SELECT refs FROM injection_log WHERE source = 'prompt' ORDER BY id")
        return [json.loads(r[0]) for r in rows]


def errors(home: Path) -> list[str]:
    path = home / "logs" / "hook-errors.log"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [line.split(" ", 1)[1] for line in lines]


def delivery_files(home: Path) -> list[str]:
    logs = home / "logs"
    return sorted(p.name for p in logs.glob("lookup-*")) if logs.is_dir() else []


def test_a_lookup_session_gets_no_records(home: Path) -> None:
    assert start(home).startswith("memjoin")  # the card, as always
    assert ask(home) == ""
    assert prompt_rows(home) == []
    with closing(db(home)) as conn:
        kinds = [r[0] for r in conn.execute("SELECT kind FROM time_events ORDER BY id")]
    assert kinds == ["start", "prompt"]  # the prompt is still stored
    assert errors(home) == []


def test_a_concept_the_prompt_names_is_shown_once(home: Path) -> None:
    stated = Provenance(Source.STATED)
    with closing(db(home)) as conn:
        kn = Knowledge(conn, FixedClock(NOW))
        domain = kn.find_or_add_domain("software design", provenance=stated).id
        concept = kn.find_or_add_concept("open closed principle", domain, provenance=stated).id
        kn.add_evidence(concept, "shown", "understands", note="x", writer="main", provenance=stated)
        conn.commit()
    start(home)
    text = ask(home, text="now OCP, and any chess tips?")
    assert NAMED_IN_PROMPT in text
    assert "open closed principle" in text
    assert "chess" not in text  # a fact is looked up
    assert [refs[0] for refs in prompt_rows(home)] == [f"c{concept}"]
    assert ask(home, after=2, text="OCP again") == ""
    assert errors(home) == []


def test_without_a_setting_nothing_is_pushed(home: Path) -> None:
    setting(home, "")
    start(home)
    assert ask(home) == ""
    assert len(delivery_files(home)) == 1


def test_the_same_prompt_is_pushed_with_the_push_set(home: Path) -> None:
    setting(home, PUSH)
    start(home)
    assert ask(home) == CHESS
    assert prompt_rows(home) == [["f9"]]
    assert delivery_files(home) == []


def test_a_session_from_before_the_switch_keeps_its_push(home: Path) -> None:
    setting(home, PUSH)
    start(home)
    setting(home, LOOKUP)
    assert ask(home) == CHESS


def test_the_setting_switched_back_pushes_at_the_next_prompt(home: Path) -> None:
    start(home)
    assert ask(home) == ""
    setting(home, PUSH)
    assert ask(home, after=2) == CHESS
    setting(home, LOOKUP)
    assert ask(home, after=3, text="chess openings") == ""


def test_an_untimed_turn_is_still_told_once(home: Path) -> None:
    start(home)
    ask(home, text="go")
    call(home, "Stop", 12 * 60, last_assistant_message="Done, all of it.")
    notice = untimed_turn_file(home, 1)
    assert notice.exists()
    assert ask(home, after=13 * 60) == UNTIMED_LINE
    assert prompt_rows(home) == [[]]
    assert not notice.exists()
    assert ask(home, after=13 * 60 + 5) == ""
    assert errors(home) == []


def test_a_started_task_is_still_named(home: Path) -> None:
    start(home)
    ask(home, text="go")
    call(home, "Stop", 30, last_assistant_message='memjoin: task+ "CSV export" feature 45m')
    assert ask(home, after=40) == "task started: t1 CSV export (~45 min)"
    assert prompt_rows(home) == [["t1"]]


def test_a_clear_keeps_the_window_in_lookup_mode(home: Path) -> None:
    start(home)
    end(home, "clear", after=60)
    start(home, "s2", "clear", after=61)
    assert ask(home, "s2", after=62) == ""
    assert delivery_files(home) == [lookup_file(home, "s2").name]


def test_a_clear_in_a_window_from_before_the_switch_keeps_the_push(home: Path) -> None:
    """Its MCP server started without the sentence, whatever the setting says now."""
    setting(home, PUSH)
    start(home)
    setting(home, LOOKUP)
    end(home, "clear", after=60)
    start(home, "s2", "clear", after=61)
    assert ask(home, "s2", after=62) == CHESS
    assert delivery_files(home) == []


def test_a_clear_nobody_handed_over_gets_the_push(home: Path) -> None:
    start(home)
    start(home, "s2", "clear", after=61)
    assert ask(home, "s2", after=62) == CHESS


def test_a_hand_over_goes_by_the_folder_of_the_two_events(home: Path) -> None:
    """Claude's shell may have moved since the session started: `/clear` ends and starts in
    the same moment, so the two payloads name the same folder."""
    start(home)
    end(home, "clear", after=60, cwd="/home/example/elsewhere")
    assert delivery_files(home) == [lookup_next_file(home, "/home/example/elsewhere").name]
    call(home, "SessionStart", 61, "s2", source="clear", cwd="/home/example/elsewhere")
    assert ask(home, "s2", after=62) == ""


def test_a_compaction_keeps_the_mode(home: Path) -> None:
    start(home)
    setting(home, PUSH)
    start(home, source="compact", after=600)
    setting(home, LOOKUP)
    assert ask(home, after=601) == ""


def test_a_resumed_session_in_a_new_window_looks_up(home: Path) -> None:
    setting(home, PUSH)
    start(home)
    end(home, "prompt_input_exit", after=60)
    setting(home, LOOKUP)
    start(home, source="resume", after=3600)
    assert ask(home, after=3601) == ""


@pytest.mark.parametrize("reason", ["logout", "prompt_input_exit", "other"])
def test_an_end_removes_the_marker(home: Path, reason: str) -> None:
    start(home)
    assert delivery_files(home) == [lookup_file(home, "s1").name]
    end(home, reason)
    assert delivery_files(home) == []


def test_an_end_without_a_reason_hands_nothing_over(home: Path) -> None:
    start(home)
    call(home, "SessionEnd", 60)
    assert delivery_files(home) == []


def test_the_sweep_removes_a_lost_sessions_marker(home: Path) -> None:
    start(home)
    start(home, "other", after=1)
    with closing(db(home)) as conn:
        conn.execute("UPDATE sessions SET transcript_src = 'x.jsonl' WHERE ext_id = 's1'")
    main(
        ["_sweep", "other"],
        stdin=b"",
        stdout=io.StringIO(),
        env={"MEMORY_HOME": str(home)},
        now=NOW + timedelta(hours=7),
        spawn=lambda job: None,
    )
    assert delivery_files(home) == [lookup_file(home, "other").name]


def test_a_start_that_cannot_fix_the_mode_still_gives_the_card_and_the_push(home: Path) -> None:
    lookup_file(home, "s1").mkdir(parents=True)  # where the marker would go
    assert start(home).startswith("memjoin")
    assert [line.rsplit(" ", 1)[0] for line in errors(home)] == ["SessionStart delivery"]
    assert ask(home) == CHESS


def test_an_end_that_cannot_hand_over_still_ends_the_session(home: Path) -> None:
    start(home)
    lookup_next_file(home, CWD).mkdir(parents=True)
    end(home, "clear")
    with closing(db(home)) as conn:
        assert conn.execute("SELECT ended_at FROM sessions").fetchone()[0] is not None
    assert [line.rsplit(" ", 1)[0] for line in errors(home)] == ["SessionEnd delivery"]
    assert not lookup_file(home, "s1").exists()
    assert SPAWNED[-1] == ["_end", "s1"]  # and its spans are still closed


def test_an_end_hands_over_before_the_database_is_touched(home: Path) -> None:
    """A database this code can't use (a newer schema) stops the rest of the event."""
    start(home)
    with closing(db(home)) as conn:
        conn.execute("PRAGMA user_version = 9999")
    end(home, "clear")
    assert errors(home) == ["SessionEnd event SchemaTooNewError"]
    assert delivery_files(home) == [lookup_next_file(home, CWD).name]


def test_a_start_of_a_kind_nobody_knows_gets_the_card_and_the_push(home: Path) -> None:
    assert start(home, source="teleport").startswith("memjoin")
    assert ask(home) == CHESS
    assert delivery_files(home) == []


@pytest.mark.parametrize("source", [None, 7, "Startup", "", ["startup"]])
def test_a_start_whose_kind_is_no_known_word_gets_the_push(home: Path, source: object) -> None:
    assert call(home, "SessionStart", source=source).startswith("memjoin")
    assert ask(home) == CHESS


def test_a_start_without_a_kind_gets_the_push(home: Path) -> None:
    assert call(home, "SessionStart").startswith("memjoin")
    assert ask(home) == CHESS


def test_a_prompt_of_a_session_nobody_started_gets_the_push(home: Path) -> None:
    """The plugin was switched on in the middle of a session."""
    assert ask(home) == CHESS


def test_the_card_is_the_same_in_both_modes(home: Path) -> None:
    looking = start(home)
    setting(home, PUSH)
    assert start(home, "s2") == looking


def test_a_resume_inside_a_window_from_before_the_switch_keeps_the_push(home: Path) -> None:
    setting(home, PUSH)
    start(home)
    setting(home, LOOKUP)
    end(home, "resume", after=60)
    start(home, "s2", "resume", after=61)
    assert ask(home, "s2", after=62) == CHESS


def test_a_fork_inherits_or_gets_the_push(home: Path) -> None:
    start(home)
    start(home, "branch", "fork", after=1)  # nothing handed over: `/branch` ends no session
    assert ask(home, "branch", after=2) == CHESS
    end(home, "clear", after=60)
    start(home, "s2", "fork", after=61)
    assert ask(home, "s2", after=62) == ""


@pytest.mark.parametrize("cwd", [None, "", 7])
def test_an_end_without_a_folder_hands_nothing_over(home: Path, cwd: object) -> None:
    start(home)
    end(home, "clear", cwd=cwd)
    assert delivery_files(home) == []
    call(home, "SessionStart", 61, "s2", source="clear", cwd=cwd)
    assert ask(home, "s2", after=62) == CHESS


@pytest.mark.parametrize("ext_id", ["", " ", None])
def test_an_event_without_a_session_id_writes_nothing(home: Path, ext_id: Any) -> None:
    for event, fields in (
        ("SessionStart", {"source": "startup"}),
        ("UserPromptSubmit", {"prompt": "chess"}),
        ("SessionEnd", {"reason": "clear"}),
    ):
        assert call(home, event, 0, ext_id, **fields) == ""
    assert delivery_files(home) == []


def test_a_check_that_fails_gives_the_push(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When it can't be told whether the session looks up, it gets its records."""
    start(home)

    def broken(*args: object, **kwargs: object) -> bool:
        raise RuntimeError("private words")

    monkeypatch.setattr(delivery, "looks_up", broken)
    assert ask(home) == CHESS
    assert errors(home) == ["UserPromptSubmit delivery RuntimeError"]


def test_a_bad_setting_is_the_default(home: Path) -> None:
    setting(home, '[memory]\ndelivery = "yes"\n')
    start(home)
    assert ask(home) == ""
    assert [line.rsplit(" ", 1)[0] for line in errors(home)] == ["SessionStart config"]


def test_nothing_is_written_before_the_memory_is_set_up(tmp_path: Path) -> None:
    empty = tmp_path / "none"
    empty.mkdir()
    setting(empty, LOOKUP)
    start(empty)
    ask(empty)
    end(empty, "clear")
    assert sorted(p.name for p in empty.rglob("*")) == ["config.toml"]
