import json
import sqlite3
from datetime import UTC, date, datetime, timedelta

import pytest

from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.export import SENSITIVE_TITLE, export_files, one_line
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
ZONE = local_zone("Europe/Copenhagen")
STATED = Provenance(Source.STATED)
FACT, EPISODE, PERSON = RecordKind.FACT, RecordKind.EPISODE, RecordKind.PERSON


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), ZONE)


def export(conn: sqlite3.Connection, now: datetime = NOW) -> dict[str, str]:
    return export_files(conn, FixedClock(now), ZONE)


def lines(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.startswith("- ")]


def fact(mem: Memory, text: str, category: Category = Category.IDENTITY, **kw: object) -> int:
    return mem.add_fact(text, category, provenance=STATED, confidence=0.9, **kw).fact.id  # type: ignore[arg-type]


def test_an_empty_database_renders_every_file(conn: sqlite3.Connection) -> None:
    out = export(conn)
    assert {"facts.md", "runs.md", "sensitive.md", "sessions.md"} <= set(out)
    assert out["facts.md"] == "# Facts and episodes\n\nnothing stored yet\n"
    assert out["sensitive.md"] == f"{SENSITIVE_TITLE}\n\nnothing stored yet\n"
    for text in out.values():
        assert text.endswith("\n")
        assert not text.endswith("\n\n")
        assert "\r" not in text


def test_groups_states_and_order(conn: sqlite3.Connection, mem: Memory) -> None:
    e = mem.add_episode(
        EpisodeKind.EDUCATION,
        "Biology BSc",
        provenance=STATED,
        valid_from=date(2024, 9, 1),
        expected_end=date(2027, 6, 30),
    )
    mem.add_person("Kim", "lecturer", episode_id=e.id, provenance=STATED)
    old = fact(mem, "uses Excel", Category.TOOLING)
    mem.end(FACT, old, provenance=STATED, at=date(2026, 1, 1), reason="moved to R")
    tz = fact(mem, "timezone Europe/Berlin", key="education.timezone", episode_id=e.id)
    soon = fact(mem, "starts internship", Category.GOAL, valid_from=date(2027, 8, 1))
    r = fact(mem, "uses R", Category.TOOLING)
    text = export(conn)["facts.md"]
    assert text.index("## Episodes") < text.index("## People") < text.index("## Facts: identity")
    assert (
        text.index("## Facts: identity")
        < text.index("## Facts: tooling")
        < text.index("## Facts: goal")
    )
    assert "## Facts: preference" not in text
    got = lines(text)
    assert (
        got[0] == f"- e{e.id} education: Biology BSc · current · from 2024-09-01"
        f" · expected end 2027-06-30 · uuid {e.uuid}"
    )
    assert got[1].startswith(f"- p1 Kim, lecturer · in e{e.id} · current · uuid ")
    assert got[2].startswith(
        f"- f{tz} timezone Europe/Berlin · current · key education.timezone"
        f" · confidence 0.90 · in e{e.id} · uuid "
    )
    assert got[5].startswith(
        f"- f{soon} starts internship · upcoming · confidence 0.90 · from 2027-08-01 · uuid "
    )
    assert got[3].startswith(f"- f{r} uses R · current ·")
    assert got[4].startswith(
        f"- f{old} uses Excel · past · confidence 0.90 · until 2026-01-01"
        ' · ended: "moved to R" · uuid '
    )


def test_check_and_states_follow_the_day(conn: sqlite3.Connection, mem: Memory) -> None:
    f = fact(mem, "works part-time", Category.SITUATION, expected_end=date(2026, 11, 10))
    assert f"- f{f} works part-time · current ·" in export(conn)["facts.md"]
    later = export(conn, NOW + timedelta(days=6))["facts.md"]
    assert f"- f{f} works part-time · check ·" in later


def test_a_reopened_fact_has_no_ended_reason(conn: sqlite3.Connection, mem: Memory) -> None:
    f = fact(mem, "uses Excel", Category.TOOLING)
    mem.end(FACT, f, provenance=STATED, at=date(2026, 1, 1), reason="moved")
    mem.reopen(FACT, f, provenance=STATED, reason="undo")
    line = next(x for x in lines(export(conn)["facts.md"]) if x.startswith(f"- f{f} "))
    assert "ended" not in line
    assert "until" not in line


def test_history_shows_corrections_and_retractions(conn: sqlite3.Connection, mem: Memory) -> None:
    old = fact(mem, "timezone Europe/Paris")
    new = mem.correct_fact(old, provenance=STATED, reason="typo", text="timezone Europe/Berlin")
    gone = fact(mem, "has a dog")
    mem.retract(FACT, gone, provenance=STATED, reason="not true")
    text = export(conn)["facts.md"]
    history = text[text.index("## History") :]
    assert f"- f{old} timezone Europe/Paris · corrected by f{new.id} · uuid " in history
    assert f'- f{gone} has a dog · retracted: "not true" · uuid ' in history
    assert f"- f{new.id} timezone Europe/Berlin · current" in text[: text.index("## History")]


def test_records_under_a_retracted_episode_go_to_history(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    e = mem.add_episode(EpisodeKind.WORK, "Bakery job", provenance=STATED)
    f = fact(mem, "works weekends", Category.SITUATION, episode_id=e.id)
    mem.add_person("Sam", "manager", episode_id=e.id, provenance=STATED)
    mem.retract(EPISODE, e.id, provenance=STATED, reason="never happened")
    text = export(conn)["facts.md"]
    current, history = text[: text.index("## History")], text[text.index("## History") :]
    assert "works weekends" not in current
    assert "Sam" not in current
    assert f"- f{f} works weekends · in retracted e{e.id} · uuid " in history
    assert f"- p1 Sam, manager · in retracted e{e.id} · uuid " in history
    assert f'- e{e.id} work: Bakery job · retracted: "never happened" · uuid ' in history


def test_a_fact_under_a_corrected_episode_shows_the_live_id(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    e = mem.add_episode(EpisodeKind.PROJECT, "Plot app", provenance=STATED)
    f = fact(mem, "plots in R", Category.TOOLING, episode_id=e.id)
    live = mem.correct_episode(e.id, provenance=STATED, reason="name", title="Plot tool")
    line = next(x for x in lines(export(conn)["facts.md"]) if x.startswith(f"- f{f} "))
    assert f"in e{live.id}" in line


def test_a_sensitive_fact_and_its_old_versions_stay_out_of_facts(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    f = fact(mem, "walrus diagnosis", Category.SITUATION)
    flagged = mem.correct_fact(f, provenance=STATED, reason="private", sensitive=True)
    out = export(conn)
    assert "walrus" not in out["facts.md"]
    assert f"- f{flagged.id} walrus diagnosis · current" in out["sensitive.md"]
    assert f"- f{f} walrus diagnosis · corrected by f{flagged.id}" in out["sensitive.md"]


def test_records_in_a_sensitive_episode_or_its_children(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    group = mem.add_episode(EpisodeKind.ACTIVITY, "Walrus club", provenance=STATED, sensitive=True)
    child = mem.add_episode(
        EpisodeKind.ACTIVITY, "Walrus choir", provenance=STATED, parent_id=group.id
    )
    fact(mem, "sings walrus songs", Category.INTEREST, episode_id=child.id)
    mem.add_person("Walrus Kim", "leader", episode_id=child.id, provenance=STATED)
    out = export(conn)
    assert "alrus" not in out["facts.md"]
    assert out["facts.md"] == "# Facts and episodes\n\nnothing stored yet\n"
    for needle in ("Walrus club", "Walrus choir", "sings walrus songs", "Walrus Kim, leader"):
        assert needle in out["sensitive.md"]


def test_an_episode_made_sensitive_later_takes_every_version(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    e = mem.add_episode(EpisodeKind.PROJECT, "Walrus diary", provenance=STATED)
    renamed = mem.correct_episode(e.id, provenance=STATED, reason="name", title="Walrus journal")
    fact(mem, "writes daily", Category.SITUATION, episode_id=renamed.id)
    mem.correct_episode(renamed.id, provenance=STATED, reason="private", sensitive=True)
    out = export(conn)
    assert "alrus" not in out["facts.md"]
    assert "writes daily" not in out["facts.md"]
    assert "Walrus diary" in out["sensitive.md"]
    assert "writes daily" in out["sensitive.md"]


def test_made_non_sensitive_again_moves_back(conn: sqlite3.Connection, mem: Memory) -> None:
    f = fact(mem, "likes walruses", Category.INTEREST, sensitive=True)
    fine = mem.correct_fact(f, provenance=STATED, reason="fine", sensitive=False)
    out = export(conn)
    assert f"- f{fine.id} likes walruses · current" in out["facts.md"]
    assert f"- f{fine.id} " not in out["sensitive.md"]


def session(
    conn: sqlite3.Connection,
    started: datetime,
    cwd: str,
    summary: str | None,
    status: str = "done",
    *,
    ended: bool = True,
) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, ended_at, status, summary)"
        " VALUES (?, ?, 'claude-code', ?, ?, ?, ?, ?)",
        (
            new_uuid(),
            new_uuid(),
            cwd,
            format_instant(started),
            format_instant(started) if ended else None,
            status,
            summary,
        ),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_sessions(conn: sqlite3.Connection) -> None:
    a = session(
        conn,
        datetime(2026, 11, 1, 23, 30, tzinfo=UTC),
        "/home/example/plot-app",
        "plot-app: CSV export",
    )
    b = session(conn, NOW, "", None, status="idle", ended=False)
    c = session(conn, NOW, "/w", "plot-app: R", ended=False)
    got = lines(export(conn)["sessions.md"])
    assert got == [
        f"- s{a} 2026-11-02 · done · /home/example/plot-app · summary: plot-app: CSV export",
        f"- s{b} 2026-11-05 · idle · going",
        f"- s{c} 2026-11-05 · done · going · /w · summary: plot-app: R",
    ]


@pytest.mark.parametrize("cwd", ["/home/example/walrus", "/home/example/walrus/src"])
def test_a_session_in_a_sensitive_project_folder(
    conn: sqlite3.Connection, mem: Memory, cwd: str
) -> None:
    mem.add_episode(
        EpisodeKind.PROJECT,
        "Walrus diary",
        provenance=STATED,
        path="/home/example/walrus",
        sensitive=True,
    )
    s = session(conn, NOW, cwd, "walrus entries")
    out = export(conn)
    assert "walrus" not in out["sessions.md"]
    assert f"- s{s} 2026-11-05 · done · {cwd} · summary: walrus entries" in out["sensitive.md"]


def test_a_project_made_sensitive_later_moves_its_sessions(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    e = mem.add_episode(
        EpisodeKind.PROJECT, "Walrus diary", provenance=STATED, path="/home/example/walrus"
    )
    session(conn, NOW, "/home/example/walrus", "walrus entries")
    assert "walrus entries" in export(conn)["sessions.md"]
    mem.correct_episode(e.id, provenance=STATED, reason="private", sensitive=True)
    assert "walrus" not in export(conn)["sessions.md"]


def run(
    conn: sqlite3.Connection,
    *,
    status: str,
    stats: dict[str, object],
    rejections: list[object],
    finished: bool = True,
) -> int:
    cur = conn.execute(
        "INSERT INTO consolidation_runs"
        " (uuid, started_at, finished_at, provider, status, stats, rejections)"
        " VALUES (?, ?, ?, 'cc-skill', ?, ?, ?)",
        (
            new_uuid(),
            format_instant(NOW),
            format_instant(NOW) if finished else None,
            status,
            json.dumps(stats),
            json.dumps(rejections),
        ),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_runs(conn: sqlite3.Connection) -> None:
    s1 = session(conn, NOW, "/w", None)
    s2 = session(conn, NOW, "/w", None)
    r1 = run(
        conn,
        status="reverted",
        stats={
            "added": 3,
            "confirmed": 1,
            "ended": 0,
            "batch_tokens": 10048,
            "reverted_at": format_instant(NOW + timedelta(days=1)),
            "odd": "x",
        },
        rejections=[
            {"op": "add_fact", "rule": "never-store"},
            {"op": "add_fact", "rule": "never-store"},
            {"op": "x", "rule": "dedupe"},
        ],
    )
    for sid, start in ((s1, 0), (s1, 10), (s2, 0)):
        conn.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, ?, ?)",
            (r1, sid, start, start + 5),
        )
    r2 = run(conn, status="running", stats={}, rejections=[], finished=False)
    got = lines(export(conn)["runs.md"])
    assert got == [
        f"- r{r1} 2026-11-05 · reverted · added 3, confirmed 1 · batch 10048 tokens"
        f" · rejected dedupe, never-store x2 · reverted 2026-11-06 · sessions s{s1}, s{s2}",
        f"- r{r2} 2026-11-05 · running",
    ]


def test_text_is_one_line_without_control_characters() -> None:
    assert one_line("a\nb\r\nc\u2028d\u2029e\x85f\x0cg\x07h\th") == "a b c d e f gh h"


def test_stored_line_breaks_cannot_forge_a_heading(conn: sqlite3.Connection, mem: Memory) -> None:
    fact(mem, "likes R\n## Sessions\n- s1 fake", Category.PREFERENCE)
    text = export(conn)["facts.md"]
    assert "\n## Sessions" not in text
    assert "likes R ## Sessions - s1 fake" in text


def test_deterministic(conn: sqlite3.Connection, mem: Memory) -> None:
    e = mem.add_episode(EpisodeKind.PROJECT, "Plot app", provenance=STATED, path="/p")
    fact(mem, "plots in R", Category.TOOLING, episode_id=e.id)
    session(conn, NOW, "/p", "plots")
    assert export(conn) == export(conn)


def test_a_retracted_sensitive_project_still_hides_its_sessions(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    e = mem.add_episode(
        EpisodeKind.PROJECT,
        "Walrus diary",
        provenance=STATED,
        path="/home/example/walrus",
        sensitive=True,
    )
    session(conn, NOW, "/home/example/walrus", "walrus entries")
    mem.retract(EPISODE, e.id, provenance=STATED, reason="wrong")
    out = export(conn)
    assert "walrus" not in out["sessions.md"]
    assert "walrus" not in out["facts.md"]
    assert "walrus entries" in out["sensitive.md"]


def test_a_sensitive_projects_old_folder_still_counts(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    e = mem.add_episode(
        EpisodeKind.PROJECT,
        "Walrus diary",
        provenance=STATED,
        path="/home/example/old",
        sensitive=True,
    )
    mem.correct_episode(e.id, provenance=STATED, reason="moved", path="/home/example/new")
    session(conn, NOW, "/home/example/old/src", "walrus entries")
    assert "walrus" not in export(conn)["sessions.md"]


def test_a_chain_flagged_once_keeps_its_old_versions_private(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    f = fact(mem, "walrus diagnosis", Category.SITUATION)
    flagged = mem.correct_fact(f, provenance=STATED, reason="private", sensitive=True)
    fine = mem.correct_fact(flagged.id, provenance=STATED, reason="fine", sensitive=False)
    out = export(conn)
    assert f"- f{fine.id} walrus diagnosis · current" in out["facts.md"]
    assert f"- f{f} " not in out["facts.md"]
    assert f"- f{flagged.id} " not in out["facts.md"]
    assert f"- f{f} walrus diagnosis · corrected by f{flagged.id}" in out["sensitive.md"]


def test_in_retracted_names_the_live_episode(conn: sqlite3.Connection, mem: Memory) -> None:
    e = mem.add_episode(EpisodeKind.WORK, "Bakery job", provenance=STATED)
    f = fact(mem, "works weekends", Category.SITUATION, episode_id=e.id)
    live = mem.correct_episode(e.id, provenance=STATED, reason="name", title="Bakery")
    mem.retract(EPISODE, live.id, provenance=STATED, reason="never happened")
    assert f"- f{f} works weekends · in retracted e{live.id} · uuid " in export(conn)["facts.md"]


def test_a_boolean_batch_size_is_ignored(conn: sqlite3.Connection) -> None:
    run(conn, status="done", stats={"batch_tokens": True}, rejections=[])
    assert "batch" not in export(conn)["runs.md"]


def test_a_projects_further_folders_are_shown(conn: sqlite3.Connection, mem: Memory) -> None:
    e = mem.add_episode(EpisodeKind.PROJECT, "Plots", provenance=STATED, path="/a/plots").id
    mem.add_folder(e, "C:\\plots", provenance=STATED)
    assert "folder /a/plots, C:\\plots" in export(conn)["facts.md"]
