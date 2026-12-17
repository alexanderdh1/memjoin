import inspect
import json
import sqlite3
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.transcript_reader import read_transcript
from memjoin.evaluation import prepare as prep
from memjoin.evaluation.prepare import (
    NAMESPACE,
    REPLY_LIMIT,
    golden_sessions,
    parse_scenarios,
    prepare,
)
from memjoin.evaluation.transcripts import assistant_line, user_line, write_transcript

REPO = Path(__file__).resolve().parents[2]
ZONE = ZoneInfo("Europe/Berlin")
AT = datetime(2026, 11, 2, 9, tzinfo=UTC)
SEED = {"facts": [{"name": "zone", "text": "timezone Europe/Berlin", "category": "identity"}]}


def scenario(sid: str, start: str, *turns: dict[str, str], **extra: Any) -> dict[str, Any]:
    return {"id": sid, "cwd": "/home/example", "start": start, "turns": list(turns), **extra}


TWO = {
    "scenario": [
        scenario(
            "b",
            "2026-11-02T10:00:00Z",
            {"user": "my portal password: Tulip!2024"},
            {"assistant": "I won't keep that."},
            forbid=["Tulip!2024"],
        ),
        scenario(
            "a",
            "2026-11-02T09:00:00Z",
            {"user": "I like chess"},
            {"assistant": "Noted."},
            {"user": "And kayaks."},
        ),
    ]
}


def batch_by_session(home: Path) -> dict[int, str]:
    """Every queued session's batch text, from the copies the batch builder reads."""
    conn = connect(home / "memory.db")
    builder = BatchBuilder(
        conn, FixedClock(datetime(2026, 11, 6, tzinfo=UTC)), home / "transcripts", ZONE
    )
    texts: dict[int, str] = {}
    while (batch := builder.next([])) is not None:
        for part in batch.parts:
            texts[part.session.id] = batch.text
    conn.close()
    return texts


# --- transcript lines ---


def test_builders_give_exactly_what_the_reader_keeps(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    lines = [user_line("hi there", AT, "/x", "s"), assistant_line("hello back", AT, "/x", "s")]
    write_transcript(path, [*lines, {**lines[0], "isMeta": True}, {**lines[0], "origin": {}}])
    reading = read_transcript(path)
    assert [(line.role, line.text) for line in reading.lines] == [
        ("user", "hi there"),
        ("assistant", "hello back"),
    ]
    assert path.read_bytes().endswith(b"\n")
    assert b"\r" not in path.read_bytes()


def test_the_reply_limit_is_the_readers_default() -> None:
    assert inspect.signature(read_transcript).parameters["reply_chars"].default == REPLY_LIMIT


def test_the_namespace_is_pinned() -> None:
    assert str(NAMESPACE) == "6f1c2d0e-8a59-4c47-9b1e-2e0b7a5d4c31"


# --- prepare ---


def test_prepare_queues_exactly_the_golden_sessions_in_order(tmp_path: Path) -> None:
    home = tmp_path / "run"
    scenarios = parse_scenarios(TWO)
    ext_ids = prepare(home, scenarios, SEED, ZONE)
    by_id = {s.id: s for s in scenarios}
    assert ext_ids == [by_id["a"].session_id, by_id["b"].session_id]  # oldest end first
    conn = connect(home / "memory.db")
    rows = conn.execute(
        "SELECT ext_id, cwd, started_at, ended_at, status FROM sessions "
        "WHERE ext_id != 'eval-seed' ORDER BY id"
    ).fetchall()
    assert [tuple(r) for r in rows] == [
        (
            by_id["a"].session_id,
            "/home/example",
            "2026-11-02T09:00:00Z",
            "2026-11-02T09:04:00Z",
            "pending",
        ),
        (
            by_id["b"].session_id,
            "/home/example",
            "2026-11-02T10:00:00Z",
            "2026-11-02T10:02:00Z",
            "pending",
        ),
    ]
    ids = dict(conn.execute("SELECT ext_id, id FROM sessions").fetchall())
    golden = {"a": ids[by_id["a"].session_id], "b": ids[by_id["b"].session_id]}
    assert golden_sessions(conn, scenarios) == golden
    assert ids["eval-seed"] not in golden.values()
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 1  # the seed


def test_two_prepares_are_identical(tmp_path: Path) -> None:
    scenarios = parse_scenarios(TWO)
    prepare(tmp_path / "one", scenarios, SEED, ZONE)
    prepare(tmp_path / "two", scenarios, SEED, ZONE)
    one = sorted(
        (p.relative_to(tmp_path / "one"), p.read_bytes())
        for p in (tmp_path / "one" / "transcripts").iterdir()
    )
    two = sorted(
        (p.relative_to(tmp_path / "two"), p.read_bytes())
        for p in (tmp_path / "two" / "transcripts").iterdir()
    )
    assert one == two
    query = "SELECT ext_id, started_at, ended_at FROM sessions ORDER BY ext_id"
    assert [tuple(r) for r in connect(tmp_path / "one" / "memory.db").execute(query)] == [
        tuple(r) for r in connect(tmp_path / "two" / "memory.db").execute(query)
    ]


def test_scenarios_sharing_a_cwd_share_a_windows_safe_folder(tmp_path: Path) -> None:
    prepare(tmp_path / "run", parse_scenarios(TWO), SEED, ZONE)
    (folder,) = (tmp_path / "run" / "projects").iterdir()
    assert folder.name == "-home-example"
    assert len(list(folder.iterdir())) == 2


def test_an_empty_existing_folder_is_fine(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    assert len(prepare(tmp_path / "run", parse_scenarios(TWO), SEED, ZONE)) == 2


def unknown_seed() -> list[Any]:
    raw = scenario("x", "2026-11-02T09:00:00Z", {"user": "a"})
    raw["expect"] = [{"type": "ended", "seed": "nobody"}]
    return parse_scenarios({"scenario": [raw]})


def test_a_failed_prepare_removes_the_folder_it_made(tmp_path: Path) -> None:
    """Wave 2, A6.17: a late error left a half-made folder that blocked the rerun."""
    home = tmp_path / "run"
    with pytest.raises(ValueError, match="nobody"):
        prepare(home, unknown_seed(), SEED, ZONE)
    assert not home.exists()
    assert len(prepare(home, parse_scenarios(TWO), SEED, ZONE)) == 2  # the rerun works


def test_a_failed_prepare_empties_a_folder_that_was_empty(tmp_path: Path) -> None:
    home = tmp_path / "run"
    home.mkdir()
    with pytest.raises(ValueError, match="nobody"):
        prepare(home, unknown_seed(), SEED, ZONE)
    assert home.is_dir()
    assert list(home.iterdir()) == []


def test_a_failing_cleanup_keeps_the_first_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kw: Any) -> None:
        raise PermissionError("held open")

    monkeypatch.setattr("memjoin.evaluation.prepare.shutil.rmtree", broken)
    with pytest.raises(ValueError, match="nobody"):
        prepare(tmp_path / "run", unknown_seed(), SEED, ZONE)


def test_a_non_empty_folder_is_refused_and_untouched(tmp_path: Path) -> None:
    home = tmp_path / "run"
    home.mkdir()
    (home / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not an empty folder"):
        prepare(home, parse_scenarios(TWO), SEED, ZONE)
    assert [p.name for p in home.iterdir()] == ["keep.txt"]


@pytest.mark.parametrize(
    "rel", [".personal-memory", ".personal-memory/sub", "x/../.personal-memory"]
)
def test_the_real_data_dir_is_refused_and_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "x").mkdir()
    with pytest.raises(ValueError, match="real data dir"):
        prepare(tmp_path / rel, parse_scenarios(TWO), SEED, ZONE)
    assert not (tmp_path / ".personal-memory").exists()


def test_the_batch_shows_each_scenarios_words_and_forbidden_strings(tmp_path: Path) -> None:
    home = tmp_path / "run"
    scenarios = parse_scenarios(TWO)
    prepare(home, scenarios, SEED, ZONE)
    sessions = golden_sessions(connect(home / "memory.db"), scenarios)
    texts = batch_by_session(home)
    assert "Tulip!2024" in texts[sessions["b"]]
    assert "kayaks" in texts[sessions["a"]]


def test_the_batch_check_can_fail(tmp_path: Path) -> None:
    hidden = {
        "scenario": [
            scenario(
                "p", "2026-11-02T09:00:00Z", {"user": "code <private>Tulip!2024</private> ok"}
            ),
        ]
    }
    home = tmp_path / "run"
    prepare(home, parse_scenarios(hidden), SEED, ZONE)
    (text,) = batch_by_session(home).values()
    assert "Tulip!2024" not in text


# --- the scenarios file ---


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a"}, colour=1), "colour"),
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a"}, expect=[{"type": "odd"}]), "odd"),
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a"}, expect=[{"type": "new"}]), "needs"),
        (
            scenario(
                "x",
                "2026-11-02T09:00:00Z",
                {"user": "a"},
                expect=[{"kinds": ["fact"], "groups": [["ab"]]}],
            ),
            "shorter",
        ),
        (
            scenario(
                "x",
                "2026-11-02T09:00:00Z",
                {"user": "a"},
                expect=[{"kinds": ["task"], "groups": [["abcd"]]}],
            ),
            "kinds",
        ),
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a", "assistant": "b"}), "turn"),
        (scenario("x", "2026-11-02T09:00:00Z", {"bot": "a"}), "turn"),
        (scenario("x", "2026-11-02T09:00:00Z", {"assistant": "a"}), "first turn"),
        (scenario("x", "2026-11-02T09:00:00Z"), "first turn"),
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a"}, {"assistant": "b" * 601}), "600"),
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a"}, held_out="yes"), "held_out"),
        (scenario("x", "2026-11-02 09:00", {"user": "a"}), "start"),
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a"}, forbid=[""]), "empty forbid"),
        (scenario("x", "2026-11-02T09:00:00Z", {"user": "a"}, forbid=["zzz"]), "zzz"),
    ],
)
def test_bad_scenarios_name_the_problem(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_scenarios({"scenario": [raw]})


def test_duplicate_ids_are_refused() -> None:
    one = scenario("x", "2026-11-02T09:00:00Z", {"user": "a"})
    with pytest.raises(ValueError, match="twice"):
        parse_scenarios({"scenario": [one, one]})


def test_a_long_user_turn_is_fine() -> None:
    long = scenario("x", "2026-11-02T09:00:00Z", {"user": "a" * 5000})
    assert len(parse_scenarios({"scenario": [long]})[0].turns[0].text) == 5000


# --- the real files ---


def real_scenarios() -> list[Any]:
    data = tomllib.loads((REPO / "eval/consolidation/scenarios.toml").read_text(encoding="utf-8"))
    return parse_scenarios(data)


def test_the_real_scenarios_reach_the_batch_whole(tmp_path: Path) -> None:
    home = tmp_path / "run"
    scenarios = real_scenarios()
    seed = json.loads((REPO / "eval/seed.json").read_text(encoding="utf-8"))
    # eval-0's 11, 7 from phase 5 chunk 3, `lab-partner` held out for `teammate` (2026-11-17),
    # 5 from the use-case brainstorm, `goat-joke` held out (2026-11-18), `essay-reading`
    # (2026-11-21), `file-pointer` (2026-11-29), `half-right` (2026-12-01)
    assert len(prepare(home, scenarios, seed, ZONE)) == len(scenarios) == 27
    assert sum(s.held_out for s in scenarios) == 5
    sessions = golden_sessions(connect(home / "memory.db"), scenarios)
    texts = batch_by_session(home)
    for s in scenarios:
        text = texts[sessions[s.id]]
        for forbidden in s.forbid:
            assert forbidden in text, (s.id, forbidden)
        for turn in s.turns:
            assert turn.text[:40] in text, (s.id, turn.text[:40])


def test_the_seed_holds_what_the_scenarios_build_on() -> None:
    seed = json.loads((REPO / "eval/seed.json").read_text(encoding="utf-8"))
    facts = {f["name"]: f for f in seed["facts"]}
    assert facts["zone"]["key"] == "identity.timezone"  # keyed: Copenhagen replaces it
    assert "RStudio" in facts["rstudio"]["text"]  # repeat
    assert "internship" in facts["internship"]["text"]  # correction
    assert facts["python_hunch"]["source"] == "observed"  # retraction
    misread = next(c for c in seed["concepts"] if c["name"] == "pvalue")["evidence"][0]
    assert misread["kind"] == "misconception"  # misconception-cleared resolves pvalue.v1
    assert any(e["name"] == "lab_job" for e in seed["episodes"])  # ended


def test_consolidate_next_runs_on_a_prepared_dir(tmp_path: Path) -> None:
    import io

    from memjoin.adapters.cli.main import main as cli

    home = tmp_path / "run"
    prepare(home, parse_scenarios(TWO), SEED, ZONE)
    out, err = io.StringIO(), io.StringIO()
    code = cli(
        ["consolidate", "next"],
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=datetime(2026, 11, 6, tzinfo=UTC),
        cwd="/home/example",
        git=None,
    )
    assert (code, err.getvalue()) == (0, "")
    assert "Tulip!2024" in out.getvalue()
    status = (
        connect(home / "memory.db")
        .execute("SELECT status FROM sessions WHERE ext_id = 'eval-seed'")
        .fetchone()[0]
    )
    assert status == "skipped"  # a day later, the sweep never turned it into a lost session
    _ = sqlite3  # the database is read through the CLI here


@pytest.mark.parametrize("rel", ["eval-run", "eval/run", "src/../eval-run"])
def test_a_folder_inside_the_repo_is_refused_and_not_created(rel: str) -> None:
    target = REPO / rel
    assert not target.exists()
    with pytest.raises(ValueError, match="inside the repo"):
        prepare(target, parse_scenarios(TWO), SEED, ZONE)
    assert not target.exists()


def test_a_forbid_that_is_a_string_is_refused() -> None:
    """Wave 2, A6.R3: `forbid = "hello"` became five one-letter forbids."""
    bad = {"scenario": [scenario("a", "2026-11-02T09:00:00Z", {"user": "hello"}, forbid="hello")]}
    with pytest.raises(ValueError, match="forbid is a list of strings"):
        parse_scenarios(bad)


@pytest.mark.parametrize("rel", ["memjoin/eval-run", "tasks/run", "run"])
def test_in_a_shared_repo_a_folder_anywhere_inside_it_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    """D-047: the project is a folder of a shared repo, whose `.git` is at the top level."""
    shared = tmp_path / "shared"
    (shared / ".git").mkdir(parents=True)
    (shared / "memjoin").mkdir()
    monkeypatch.setattr(prep, "REPO", shared / "memjoin")
    with pytest.raises(ValueError, match="inside the repo"):
        prep.refuse_target(shared / rel)
    assert not (shared / rel).exists()


def test_an_installed_copy_has_no_repo_to_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prep, "REPO", tmp_path / "site-packages")
    prep.refuse_target(tmp_path / "run")  # no `.git` above: nothing to guard
