"""Apply: a consolidator's change list becomes memory, in one transaction, with a report."""

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from change_lists import summarised, with_summaries
from memjoin.core.apply import Action, Applier, Changed, Rejection, Report
from memjoin.core.batch import Batch, BatchBuilder
from memjoin.core.changes import InvalidChangeList
from memjoin.core.checks import Field, scan
from memjoin.core.clock import FixedClock, format_instant, local_zone
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, RecordStatus, Source
from memjoin.core.queue import LEASE, Queue
from memjoin.core.recall import recall_index
from memjoin.core.revert import Reverter
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
TODAY = date(2026, 11, 1)
CWD = "/home/example/plot-app"
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
FACT, EPISODE, PERSON = RecordKind.FACT, RecordKind.EPISODE, RecordKind.PERSON
IBAN = "IBAN DK5000400440116243"
COUNTER = HeuristicTokenCounter()


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


@pytest.fixture
def mem(conn: sqlite3.Connection, clock: FixedClock) -> Memory:
    return Memory(conn, clock, ZONE)


@pytest.fixture
def applier(conn: sqlite3.Connection, clock: FixedClock, transcripts: Path) -> Applier:
    return Applier(conn, clock, transcripts, ZONE)


def prompt(text: str) -> dict[str, object]:
    return {"type": "user", "origin": {"kind": "human"}, "message": {"content": text}}


def answer(text: str = "ok") -> dict[str, object]:
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def write_copy(transcripts: Path, ext_id: str, lines: list[object], mode: str = "w") -> None:
    text = "".join(json.dumps(line) + "\n" for line in lines)
    with (transcripts / f"{ext_id}.jsonl").open(mode, encoding="utf-8", newline="") as f:
        f.write(text)


def start(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    lines: list[object] | None = None,
    *,
    budget: int = 40_000,
) -> tuple[int, int]:
    """A pending session `a` with a copy, claimed into a run; returns (run id, session id)."""
    Sessions(conn, clock).start("a", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    write_copy(transcripts, "a", lines or [prompt("I use R now"), answer()])
    conn.execute(
        "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = 'a'",
        (format_instant(T0), format_instant(T0)),
    )
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([], budget=budget)
    assert batch is not None
    return batch.run_id, batch.parts[0].session.id


def doc(run_id: int, *changes: dict[str, Any]) -> str:
    """A change list; adds s1's summary (apply requires one) when none is given."""
    return json.dumps({"run": f"r{run_id}", "changes": with_summaries([1], changes)})


def add_fact(text: str = "Uses R", **kw: Any) -> dict[str, Any]:
    base = {"op": "add_fact", "text": text, "category": "tooling", "source": "stated"}
    return base | {"evidence": "said so", "ref": "s1#0"} | kw


def add_episode(title: str = "Statistics", **kw: Any) -> dict[str, Any]:
    base = {"op": "add_episode", "kind": "education", "title": title, "source": "stated"}
    return base | {"evidence": "said so", "ref": "s1#0"} | kw


def add_person(episode: str, **kw: Any) -> dict[str, Any]:
    base = {"op": "add_person", "name": "Niels", "role": "lecturer", "episode": episode}
    return base | {"source": "stated", "evidence": "named him", "ref": "s1#0"} | kw


def op(name: str, target: str, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"op": name, "target": target, "evidence": "said so", "ref": "s1#0"}
    if name != "confirm":
        base["source"] = "stated"
    return base | kw


def run_row(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row:
    r: sqlite3.Row = conn.execute(
        "SELECT * FROM consolidation_runs WHERE id = ?", (run_id,)
    ).fetchone()
    return r


def session_row(conn: sqlite3.Connection, session_id: int) -> sqlite3.Row:
    r: sqlite3.Row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return r


def events(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM record_events ORDER BY id").fetchall()


def texts(mem: Memory) -> list[str]:
    return [f.text for f, _ in mem.facts()]


# --- writes and provenance ---


def test_add_fact_is_written_with_its_provenance(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    applier.apply(run_id, doc(run_id, add_fact("Uses R", evidence="said uses R", ref="s1#0")))
    [(fact, _)] = mem.facts()
    assert (fact.text, fact.category, fact.confidence) == ("Uses R", Category.TOOLING, 0.9)
    [event] = events(conn)
    assert event["action"] == "created"
    assert (event["session_id"], event["run_id"]) == (sid, run_id)
    assert (event["source"], event["excerpt"]) == ("stated", "said uses R")


@pytest.mark.parametrize(("source", "confidence"), [("stated", 0.9), ("observed", 0.4)])
def test_confidence_comes_from_the_source(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    mem: Memory,
    applier: Applier,
    source: str,
    confidence: float,
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    applier.apply(run_id, doc(run_id, add_fact(source=source)))
    assert mem.facts()[0][0].confidence == confidence


def test_labels_map_to_the_episode_created_earlier(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_episode(EpisodeKind.OTHER, "unrelated", provenance=STATED)  # e1: ids aren't labels
    applier.apply(
        run_id,
        doc(
            run_id,
            add_episode(label="new1"),
            add_episode("Week 1", kind="activity", label="new2", parent="new1"),
            add_fact("Reads the slides first", episode="new2"),
            add_person("new1"),
        ),
    )
    statistics, week = mem.episode(2), mem.episode(3)
    assert (statistics.title, week.parent_id) == ("Statistics", 2)
    assert mem.facts()[0][0].episode_id == 3
    assert mem.people()[0][0].episode_id == 2


def test_a_failed_add_episode_rejects_its_dependants(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact("Uses R", Category.TOOLING, provenance=STATED, confidence=0.9)  # f1
    report = applier.apply(
        run_id,
        doc(
            run_id,
            add_episode(IBAN, label="new1"),  # refused at write, not at parse
            add_episode("Week 1", kind="activity", label="new2", parent="new1"),
            add_fact("Reads slides", episode="new2"),
            add_person("new1"),
            op("correct", "f1", reason="moved", changes={"episode": "new1"}),
            add_fact("Uses ggplot2"),
        ),
    )
    assert [r.index for r in report.rejected] == [0, 1, 2, 3, 4]
    assert report.rejected[0].op == "add_episode"
    assert all("rejected change" in r.reason for r in report.rejected[1:])
    assert mem.episodes() == []
    assert texts(mem) == ["Uses R", "Uses ggplot2"]
    rules = [r["rule"] for r in json.loads(run_row(conn, run_id)["rejections"])]
    assert rules == ["card,iban"] + ["depends on rejected change"] * 4


def test_a_refused_change_is_isolated(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    report = applier.apply(
        run_id, doc(run_id, add_fact("Uses R"), add_fact(f"pays from {IBAN}"), add_fact("Uses Git"))
    )
    assert texts(mem) == ["Uses R", "Uses Git"]
    assert [(r.index, r.op) for r in report.rejected] == [(1, "add_fact")]
    assert "iban" in report.rejected[0].reason
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2
    stored = json.loads(run_row(conn, run_id)["rejections"])
    assert stored == [{"op": "add_fact", "rule": "card,iban"}]


def test_invalid_operations_and_missing_records_are_rejections(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    f1 = mem.add_fact("Used Python", Category.TOOLING, provenance=STATED, confidence=0.9).fact.id
    mem.end(FACT, f1, provenance=STATED, at=TODAY)
    report = applier.apply(
        run_id, doc(run_id, op("end", "f1"), op("retract", "f999", reason="joke"), add_fact())
    )
    assert [r.index for r in report.rejected] == [0, 1]
    assert texts(mem) == ["Uses R"]
    stored = json.loads(run_row(conn, run_id)["rejections"])
    assert stored == [{"op": "end", "rule": "invalid"}, {"op": "retract", "rule": "not_found"}]


def test_parse_rejections_are_reported_and_valid_changes_applied(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    report = applier.apply(
        run_id,
        doc(
            run_id, {"op": "add_task"}, add_fact(), {"op": "summary", "session": "s9", "text": "x"}
        ),
    )
    assert texts(mem) == ["Uses R"]
    assert [(r.index, r.op) for r in report.rejected] == [(0, "add_task"), (2, "summary")]
    stored = json.loads(run_row(conn, run_id)["rejections"])
    assert [set(r) for r in stored] == [{"op", "rule"}] * 2
    assert stored[0] == {"op": "add_task", "rule": "op add_task not yet supported"}


# --- dedupe ---


def test_an_exact_duplicate_fact_becomes_a_confirm(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    mem.add_fact("Uses R", Category.TOOLING, provenance=STATED, confidence=0.9)
    report = applier.apply(
        run_id, doc(run_id, add_fact(" uses  r ", source="observed", expected_end="2027-06-30"))
    )
    [(fact, _)] = mem.facts()
    assert fact.confidence == 0.9  # an observed confirm doesn't lower it
    assert fact.period.expected_end == date(2027, 6, 30)
    last = events(conn)[-1]
    assert (last["action"], last["source"], last["run_id"]) == ("confirmed", "observed", run_id)
    assert last["session_id"] == sid
    assert report.counts["deduped"] == 1
    assert report.counts["facts_added"] == 0


def test_a_confirm_op_clears_an_overdue_end_and_a_duplicate_does_not(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """Wave 2, A6.10: the `confirm` op is the user's yes (provenance `confirmed`); a repeat
    statement (a duplicate add) is a sighting and keeps the overdue date."""
    run_id, _ = start(conn, clock, transcripts)
    overdue = TODAY - timedelta(days=5)
    ids = [
        mem.add_fact(
            text,
            Category.TOOLING,
            provenance=STATED,
            confidence=0.9,
            valid_from=date(2026, 9, 1),
            expected_end=overdue,
        ).fact.id
        for text in ("Uses R", "Uses Excel")
    ]
    applier.apply(run_id, doc(run_id, op("confirm", f"f{ids[0]}"), add_fact("Uses Excel")))
    assert mem.fact(ids[0]).period.expected_end is None
    assert mem.fact(ids[1]).period.expected_end == overdue


@pytest.mark.parametrize(
    "change",
    [
        add_fact("Uses R", category="interest"),
        add_fact("Uses R", episode="e1"),
        add_fact("Uses R", sensitive=True),
        add_fact("Uses R", key="tooling.stats"),
    ],
    ids=["other category", "other episode", "sensitive differs", "keyed add"],
)
def test_same_text_elsewhere_is_not_a_duplicate(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    mem: Memory,
    applier: Applier,
    change: dict[str, Any],
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_episode(EpisodeKind.PROJECT, "plot-app", provenance=STATED)
    mem.add_fact("Uses R", Category.TOOLING, provenance=STATED, confidence=0.9)
    report = applier.apply(run_id, doc(run_id, change))
    assert report.counts["facts_added"] == 1
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2


def test_a_duplicate_inside_one_list_is_caught(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    report = applier.apply(run_id, doc(run_id, add_fact("Uses R"), add_fact("uses R")))
    assert texts(mem) == ["Uses R"]
    assert (report.counts["facts_added"], report.counts["deduped"]) == (1, 1)


def test_a_new_value_for_a_key_ends_the_holder(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact(
        "2nd sem",
        Category.SITUATION,
        provenance=STATED,
        confidence=0.9,
        key="situation.semester",
        valid_from=date(2026, 2, 1),
    )
    change = add_fact("3rd sem", category="situation", key="situation.semester")
    report = applier.apply(run_id, doc(run_id, change))
    assert texts(mem) == ["3rd sem"]
    assert mem.fact(1).period.valid_to == TODAY
    assert report.changed == [
        Changed(Action.ENDED, "f1", "2nd sem", by="f2", reason="replaced by f2")
    ]
    assert (report.counts["facts_added"], report.counts["ended"]) == (1, 1)
    ended = [e for e in events(conn) if e["action"] == "ended"]
    assert [e["run_id"] for e in ended] == [run_id]


def test_the_same_value_for_a_key_is_a_duplicate(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact(
        "3rd sem", Category.SITUATION, provenance=STATED, confidence=0.9, key="situation.semester"
    )
    change = add_fact("3rd sem", category="situation", key="situation.semester")
    report = applier.apply(run_id, doc(run_id, change))
    assert mem.fact(1).period.valid_to is None
    assert (report.counts["deduped"], report.changed) == (1, [])


def test_a_duplicate_episode_maps_its_label_to_the_existing_one(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_episode(EpisodeKind.EDUCATION, "Statistics", provenance=STATED)  # e1
    report = applier.apply(
        run_id,
        doc(
            run_id,
            add_episode("statistics", label="new1"),
            add_episode("Statistics", label="new2"),
            add_fact("Reads slides", episode="new1"),
            add_person("new2"),
        ),
    )
    assert [e.id for e, _ in mem.episodes()] == [1]
    assert mem.facts()[0][0].episode_id == 1
    assert mem.people()[0][0].episode_id == 1
    assert (report.counts["deduped"], report.rejected) == (2, [])


def test_a_duplicate_person_becomes_a_confirm(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    e1 = mem.add_episode(EpisodeKind.EDUCATION, "Statistics", provenance=STATED).id
    mem.add_person("Niels", "lecturer", episode_id=e1, provenance=STATED)
    report = applier.apply(
        run_id, doc(run_id, add_person("e1", name="niels", role=" Lecturer "), add_person("e1"))
    )
    assert len(mem.people()) == 1
    assert report.counts["deduped"] == 2
    assert events(conn)[-1]["person_id"] == 1


# --- ops on existing records ---


def test_end_correct_retract_confirm(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    for text in ("Uses Python", "Uses Excel", "Lives in Hamburg", "Uses Git"):
        mem.add_fact(text, Category.TOOLING, provenance=STATED, confidence=0.9)
    before = len(events(conn))
    report = applier.apply(
        run_id,
        doc(
            run_id,
            op("end", "f1", at="2026-10-15", reason="switched to R"),
            op("correct", "f2", reason="typo", changes={"text": "Uses LibreOffice"}),
            op("retract", "f3", reason="joke taken literally"),
            op("confirm", "f4", expected_end="2027-01-31"),
        ),
    )
    assert mem.fact(1).period.valid_to == date(2026, 10, 15)
    assert (mem.fact(2).record_status, mem.fact(2).corrected_by) == (RecordStatus.CORRECTED, 5)
    assert mem.fact(5).text == "Uses LibreOffice"
    assert mem.fact(3).record_status is RecordStatus.RETRACTED
    assert mem.fact(4).period.expected_end == date(2027, 1, 31)
    new = events(conn)[before:]
    assert {e["run_id"] for e in new} == {run_id}
    confirm = next(e for e in new if e["action"] == "confirmed")
    assert confirm["source"] == "confirmed"
    assert report.changed == [
        Changed(Action.ENDED, "f1", "Uses Python", reason="switched to R"),
        Changed(Action.CORRECTED, "f2", "Uses Excel", by="f5", reason="typo"),
        Changed(Action.RETRACTED, "f3", "Lives in Hamburg", reason="joke taken literally"),
    ]
    counts = {k: report.counts[k] for k in ("ended", "corrected", "retracted", "confirmed")}
    assert counts == {"ended": 1, "corrected": 1, "retracted": 1, "confirmed": 1}


def test_correct_with_a_label_and_a_cleared_field(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact(
        "3rd sem", Category.SITUATION, provenance=STATED, confidence=0.9, key="situation.semester"
    )
    applier.apply(
        run_id,
        doc(
            run_id,
            add_episode("BSc Biology", label="new1"),
            op(
                "correct",
                "f1",
                reason="belongs to the BSc",
                changes={"episode": "new1", "key": None},
            ),
        ),
    )
    new = mem.fact(2)
    assert (new.episode_id, new.key, new.text) == (1, None, "3rd sem")


def test_a_sensitive_record_is_not_shown_in_the_report(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact("Has asthma", Category.OTHER, provenance=STATED, confidence=0.9, sensitive=True)
    report = applier.apply(run_id, doc(run_id, op("retract", "f1", reason="misheard")))
    assert report.changed == [Changed(Action.RETRACTED, "f1", "(sensitive)", reason="misheard")]
    assert "asthma" not in report.render()


@pytest.mark.parametrize("bypass_parser", [False, True])
def test_an_observed_correct_cannot_clear_sensitive(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    mem: Memory,
    applier: Applier,
    monkeypatch: pytest.MonkeyPatch,
    bypass_parser: bool,
) -> None:
    if bypass_parser:  # the core guard holds even if the parser lets it through
        monkeypatch.setattr(
            "memjoin.core.changes._Parser._check_sensitive", staticmethod(lambda _: None)
        )
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact("Has asthma", Category.OTHER, provenance=STATED, confidence=0.9, sensitive=True)
    change = op("correct", "f1", source="observed", reason="r", changes={"sensitive": False})
    report = applier.apply(run_id, doc(run_id, change))
    assert [(r.index, r.op) for r in report.rejected] == [(0, "correct")]
    assert "sensitive" in report.rejected[0].reason
    assert report.changed == []
    fact = mem.fact(1)
    assert (fact.record_status, fact.sensitive) == (RecordStatus.CURRENT, True)
    assert [e["action"] for e in events(conn)] == ["created"]


# --- every session with user text gets a summary (wave 1, B4) ---


def doc_for(batch: Batch) -> str:
    """An otherwise empty list for a batch of any sessions."""
    return json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, [])})


def bare(run_id: int, *changes: dict[str, Any]) -> str:
    """A change list exactly as given, without `doc`'s default summary."""
    return json.dumps({"run": f"r{run_id}", "changes": list(changes)})


def read_only(conn: sqlite3.Connection, sid: int, from_line: int, to_line: int) -> None:
    """The run's part covers just these lines."""
    conn.execute("UPDATE sessions SET read_upto = ? WHERE id = ?", (from_line, sid))
    conn.execute(
        "UPDATE run_sessions SET from_line = ?, to_line = ? WHERE session_id = ?",
        (from_line, to_line, sid),
    )


def test_a_list_without_a_summary_is_refused_and_writes_nothing(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    with pytest.raises(InvalidChangeList, match="s1"):
        applier.apply(run_id, bare(run_id, add_fact()))
    assert mem.facts() == []
    s = session_row(conn, sid)
    assert (s["status"], s["read_upto"]) == ("running", 0)
    assert run_row(conn, run_id)["status"] == "running"


def test_the_refusal_doesnt_invite_nothing_kept(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    """Wave 2, A4.17: "(`nothing kept` is fine)" invited it for sessions never read."""
    run_id, _ = start(conn, clock, transcripts)
    with pytest.raises(InvalidChangeList) as refused:
        applier.apply(run_id, bare(run_id, add_fact()))
    message = str(refused.value)
    assert "only when nothing in that session may be kept" in message
    assert "is fine" not in message


def test_an_empty_list_is_refused(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    with pytest.raises(InvalidChangeList, match="s1"):
        applier.apply(run_id, bare(run_id))


def test_the_summary_may_say_nothing_was_kept(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    applier.apply(run_id, bare(run_id, {"op": "summary", "session": "s1", "text": "nothing kept"}))
    assert session_row(conn, sid)["status"] == "done"


def test_a_part_with_only_replies_needs_no_summary(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    read_only(conn, sid, 1, 2)
    conn.execute("UPDATE sessions SET summary = 'earlier part' WHERE id = ?", (sid,))
    applier.apply(run_id, bare(run_id))
    s = session_row(conn, sid)
    assert (s["status"], s["summary"]) == ("done", "earlier part")


def test_a_part_with_only_pasted_text_needs_no_summary(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    lines: list[object] = [prompt("real"), answer(), prompt("[pasted: 20 chars]"), answer()]
    run_id, sid = start(conn, clock, transcripts, lines)
    read_only(conn, sid, 2, 4)
    applier.apply(run_id, bare(run_id))
    assert session_row(conn, sid)["status"] == "done"


def test_user_lines_outside_the_part_do_not_count(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    lines: list[object] = [prompt("before"), answer(), prompt("after"), answer()]
    run_id, sid = start(conn, clock, transcripts, lines)
    read_only(conn, sid, 1, 2)
    applier.apply(run_id, bare(run_id))
    assert session_row(conn, sid)["read_upto"] == 2


def test_a_forgotten_entry_does_not_need_a_summary(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts, [{**prompt("gone"), "uuid": "u1"}, answer()])
    conn.execute("INSERT INTO forgotten_entries (entry_uuid) VALUES ('u1')")
    applier.apply(run_id, bare(run_id))
    assert session_row(conn, sid)["read_upto"] == 2


def test_a_summary_the_parser_rejects_does_not_count(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    too_long = {"op": "summary", "session": "s1", "text": "x" * 301}
    with pytest.raises(InvalidChangeList, match="300"):
        applier.apply(run_id, bare(run_id, too_long))


@pytest.mark.parametrize(
    "text",
    # (`scripts/check.sh` passes since wave 2, A4.12: a path is no command)
    ["agreed never to push with --no-verify", "cleaned up with `rm -rf build`"],
)
def test_a_refused_summary_names_its_rule(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier, text: str
) -> None:
    """Wave 2, A4.2: the refusal spoke of length only, so the agent resent the same text."""
    rules = [str(f.rule) for f in scan(Field.SUMMARY, text)]
    assert rules  # the write scan refuses this text today
    run_id, _ = start(conn, clock, transcripts)
    summary = {"op": "summary", "session": "s1", "text": text}
    with pytest.raises(InvalidChangeList) as refused:
        applier.apply(run_id, bare(run_id, summary))
    message = str(refused.value)
    assert f"s1 (refused: {', '.join(rules)}" in message
    assert text not in message  # rule names only, never the text


def test_a_lone_surrogate_is_a_rejection_not_a_crash(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    """Wave 2, A4.11: a JSON escape like \\ud83d reached SQLite and raised."""
    run_id, _ = start(conn, clock, transcripts)
    fact = json.dumps(add_fact("x"))[:-1] + ', "keywords": "uses R \\ud83d"}'
    summary = json.dumps({"op": "summary", "session": "s1", "text": "the session"})
    text = f'{{"run": "r{run_id}", "changes": [{fact}, {summary}]}}'
    report = applier.apply(run_id, text)
    [rejection] = report.rejected
    assert "surrogate" in rejection.reason


def test_a_null_episode_person_is_rejected_not_a_crash(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    """Wave 2, A4.1."""
    run_id, _ = start(conn, clock, transcripts)
    report = applier.apply(run_id, doc(run_id, add_person(None)))  # type: ignore[arg-type]
    [rejection] = report.rejected
    assert rejection.reason == "episode is required, not null"


def test_a_stated_change_must_cite_the_users_own_line(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """Wave 2, 0.7 (wave 1 B3), end to end: #0 is the user's, #1 Claude's, #2 a user line
    holding only a placeholder (no words of the user's)."""
    lines: list[object] = [
        prompt("I use R now"),
        answer("You use R."),
        prompt("[pasted: 120 chars]"),
    ]
    run_id, _ = start(conn, clock, transcripts, lines)
    report = applier.apply(
        run_id,
        doc(
            run_id,
            add_fact("Uses R", ref="s1#1"),
            add_fact("Uses Python", ref="s1#2"),
            add_fact("Uses Julia", ref="s1#0"),
            add_fact("Likes plots", source="observed", ref="s1#1"),
        ),
    )
    assert sorted(f.text for f, _ in mem.facts()) == ["Likes plots", "Uses Julia"]
    assert [(r.index, r.reason) for r in report.rejected] == [
        (0, "ref must be the user's own line for source stated"),
        (1, "ref must be the user's own line for source stated"),
    ]


def test_a_forgotten_user_line_is_not_the_users_line_any_more(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    lines: list[object] = [prompt("I use R now"), {**prompt("I use Go now"), "uuid": "gone"}]
    run_id, _ = start(conn, clock, transcripts, lines)
    conn.execute("INSERT INTO forgotten_entries (entry_uuid) VALUES ('gone')")
    report = applier.apply(run_id, doc(run_id, add_fact("Uses Go", ref="s1#1")))
    [rejection] = report.rejected
    assert rejection.reason == "ref must be the user's own line for source stated"


def test_every_session_without_a_summary_is_named(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    for ext_id, at in (("a", T0), ("b", T0 + timedelta(minutes=1)), ("c", T0 + timedelta(hours=1))):
        Sessions(conn, clock).start(
            ext_id, cwd=CWD, transcript_src=None, source=StartSource.STARTUP
        )
        write_copy(transcripts, ext_id, [prompt("I use R now"), answer()])
        conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
            (format_instant(at), format_instant(at), ext_id),
        )
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    list_ = bare(batch.run_id, add_fact(), {"op": "summary", "session": "s2", "text": "only b"})
    with pytest.raises(InvalidChangeList, match=r"s1; s3"):
        applier.apply(batch.run_id, list_)
    assert mem.facts() == []
    assert session_row(conn, 2)["summary"] is None


@pytest.mark.parametrize("damage", ["missing", "garbled"])
def test_a_copy_that_cannot_be_read_is_not_refused_here(
    conn: sqlite3.Connection,
    clock: FixedClock,
    transcripts: Path,
    applier: Applier,
    damage: str,
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    copy = transcripts / "a.jsonl"
    if damage == "missing":
        copy.unlink()
    else:
        copy.write_bytes(b"not json\nalso not\n")
    applier.apply(run_id, bare(run_id))
    assert session_row(conn, sid)["status"] != "running"


def test_a_refused_list_can_be_fixed_and_sent_again(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    with pytest.raises(InvalidChangeList):
        applier.apply(run_id, bare(run_id, add_fact()))
    fixed = bare(run_id, add_fact(), {"op": "summary", "session": "s1", "text": "R setup"})
    applier.apply(run_id, fixed)
    assert [f.text for f, _ in mem.facts()] == ["Uses R"]
    assert session_row(conn, sid)["status"] == "done"


def test_a_list_never_fixed_counts_a_failed_attempt_when_the_lease_passes(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    with pytest.raises(InvalidChangeList):
        applier.apply(run_id, bare(run_id))
    queue = Queue(conn, clock, transcripts)
    queue.expire()  # within the lease: it stays claimed
    assert session_row(conn, sid)["status"] == "running"
    clock.advance(LEASE + timedelta(seconds=1))
    queue.expire()
    s = session_row(conn, sid)
    assert (s["status"], s["attempts"], s["read_upto"]) == ("pending", 1, 0)


def test_a_checkpoint_part_without_a_summary_is_refused(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    conn.execute(
        "UPDATE sessions SET ended_at = NULL, checkpoint_at = ? WHERE id = ?",
        (format_instant(T0), sid),
    )
    with pytest.raises(InvalidChangeList, match="s1"):
        applier.apply(run_id, bare(run_id))
    assert session_row(conn, sid)["read_upto"] == 0


# --- closing sessions and the run ---


def test_a_whole_session_is_done_with_its_summary(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    report = applier.apply(
        run_id, doc(run_id, {"op": "summary", "session": "s1", "text": "plot-app: R setup"})
    )
    s = session_row(conn, sid)
    assert (s["status"], s["read_upto"], s["claimed_at"]) == ("done", 2, None)
    assert (s["summary"], s["attempts"]) == ("plot-app: R setup", 0)
    assert report.counts["summaries"] == 1


def test_a_partial_session_goes_back_to_pending(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    lines: list[object] = []
    for i in range(3):
        lines += [prompt(f"p{i} " + "w" * 400), answer()]
    run_id, sid = start(conn, clock, transcripts, lines, budget=1)  # the first turn only
    conn.execute("UPDATE sessions SET summary = 'earlier part' WHERE id = ?", (sid,))
    applier.apply(run_id, doc(run_id))
    s = session_row(conn, sid)
    assert (s["status"], s["read_upto"], s["claimed_at"]) == ("pending", 2, None)
    assert (s["summary"], s["attempts"]) == ("the session", 0)


def test_a_copy_that_grew_since_the_batch_stays_pending(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    write_copy(transcripts, "a", [prompt("one more thing"), answer()], mode="a")
    applier.apply(run_id, doc(run_id))
    s = session_row(conn, sid)
    assert (s["status"], s["read_upto"]) == ("pending", 2)


def test_the_run_is_done_with_its_stats(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    tokens = json.loads(run_row(conn, run_id)["stats"])["batch_tokens"]
    clock.advance(timedelta(minutes=3))
    applier.apply(
        run_id,
        doc(
            run_id,
            add_fact(),
            add_episode(label="new1"),
            add_person("new1"),
            {"op": "summary", "session": "s1", "text": "R setup"},
            add_fact(f"card {IBAN}"),
        ),
    )
    r = run_row(conn, run_id)
    assert (r["status"], r["finished_at"]) == ("done", format_instant(T0 + timedelta(minutes=3)))
    assert json.loads(r["stats"]) == {
        "batch_tokens": tokens,
        "unreadable_lines": 0,
        "facts_added": 1,
        "episodes_added": 1,
        "people_added": 1,
        "confirmed": 0,
        "deduped": 0,
        "ended": 0,
        "corrected": 0,
        "retracted": 0,
        "summaries": 1,
        "rejected": 1,
        "domains_added": 0,
        "concepts_added": 0,
        "evidence_added": 0,
        "resolved": 0,
        "relations_added": 0,
    }


def test_a_list_with_only_its_summary_closes_the_run(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    report = applier.apply(run_id, doc(run_id))
    assert run_row(conn, run_id)["status"] == "done"
    assert session_row(conn, sid)["status"] == "done"
    assert report.counts["summaries"] == 1
    assert {v for k, v in report.counts.items() if k != "summaries"} == {0}
    assert (report.sessions, report.changed, report.rejected) == (1, [], [])


def test_a_summary_the_database_refuses_is_a_rejection(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    conn.execute(
        "CREATE TRIGGER no_summary BEFORE UPDATE OF summary ON sessions "
        "BEGIN SELECT RAISE(ABORT, 'no summaries'); END"
    )
    report = applier.apply(
        run_id, doc(run_id, add_fact(), {"op": "summary", "session": "s1", "text": "R setup"})
    )
    assert [(r.index, r.op) for r in report.rejected] == [(1, "summary")]
    assert texts(mem) == ["Uses R"]
    s = session_row(conn, sid)
    assert (s["status"], s["summary"]) == ("done", None)
    assert report.counts["summaries"] == 0
    assert json.loads(run_row(conn, run_id)["rejections"]) == [{"op": "summary", "rule": "invalid"}]


# --- refusing the whole apply ---


def nothing_written(conn: sqlite3.Connection, run_id: int, sid: int) -> None:
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    assert events(conn) == []
    assert run_row(conn, run_id)["status"] in ("running", "failed", "done")
    assert session_row(conn, sid)["summary"] is None


def test_a_run_is_applied_once(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    applier.apply(run_id, doc(run_id))
    with pytest.raises(InvalidOperation, match="r1"):
        applier.apply(run_id, doc(run_id, add_fact()))
    assert mem.facts() == []


def test_a_run_past_its_lease_is_refused_even_before_expire(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    clock.advance(LEASE + timedelta(seconds=1))
    with pytest.raises(InvalidOperation, match="lease"):
        applier.apply(run_id, doc(run_id, add_fact()))
    nothing_written(conn, run_id, sid)
    assert session_row(conn, sid)["status"] == "running"  # expire() counts the attempt


def test_a_run_on_its_lease_boundary_is_applied(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    clock.advance(LEASE)  # expire() takes only leases older than LEASE
    applier.apply(run_id, doc(run_id, add_fact()))
    assert texts(mem) == ["Uses R"]


def test_an_expired_run_is_refused(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    clock.advance(LEASE + timedelta(seconds=1))
    Queue(conn, clock, transcripts).expire()
    with pytest.raises(InvalidOperation):
        applier.apply(run_id, doc(run_id, add_fact()))
    nothing_written(conn, run_id, sid)


def test_a_missing_run(applier: Applier) -> None:
    with pytest.raises(RecordNotFound):
        applier.apply(999, doc(999))


def test_an_unusable_list_writes_nothing(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    with pytest.raises(InvalidChangeList):
        applier.apply(run_id, "not json")
    nothing_written(conn, run_id, sid)
    assert run_row(conn, run_id)["status"] == "running"
    assert session_row(conn, sid)["status"] == "running"


@pytest.mark.parametrize(
    "moved",
    ["status = 'pending', claimed_at = NULL", "read_upto = 1"],
    ids=["released", "watermark moved"],
)
def test_a_session_that_moved_refuses_the_whole_apply(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier, moved: str
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    conn.execute(f"UPDATE sessions SET {moved} WHERE id = ?", (sid,))
    with pytest.raises(InvalidOperation, match="s1"):
        applier.apply(
            run_id, doc(run_id, add_fact(), {"op": "summary", "session": "s1", "text": "x"})
        )
    nothing_written(conn, run_id, sid)
    assert run_row(conn, run_id)["status"] == "running"


# --- the report ---


def report(**kw: Any) -> Report:
    counts = dict.fromkeys(
        (
            "facts_added",
            "episodes_added",
            "people_added",
            "confirmed",
            "deduped",
            "ended",
            "corrected",
            "retracted",
            "summaries",
            "rejected",
        ),
        0,
    )
    base: dict[str, Any] = {
        "run_id": 7,
        "sessions": 2,
        "counts": counts,
        "changed": [],
        "rejected": [],
        "waiting": 0,
    }
    return Report(**(base | kw))


def test_the_report_text() -> None:
    counts = dict(report().counts) | {"facts_added": 4, "episodes_added": 1, "summaries": 2}
    text = report(
        counts=counts | {"ended": 1, "retracted": 1, "rejected": 1},
        changed=[
            Changed(Action.ENDED, "f12", "2nd sem", by="f31", reason="replaced by f31"),
            Changed(Action.RETRACTED, "f17", "Lives in Hamburg", reason="joke taken literally"),
        ],
        rejected=[Rejection(3, "add_person", "refused: person in role")],
    ).render()
    assert text.splitlines() == [
        "run r7 · 2 sessions · +4 facts, +1 episode, 2 summaries",
        'ended: f12 "2nd sem" → by f31 (replaced by f31)',
        'retracted: f17 "Lives in Hamburg" (joke taken literally)',
        "rejected: 1",
        "#3 add_person: refused: person in role",
        "queue: empty",
        "undo: memjoin revert r7",
    ]


def test_a_report_with_nothing_to_say() -> None:
    assert report(sessions=1).render().splitlines() == [
        "run r7 · 1 session · no changes",
        "queue: empty",
        "undo: memjoin revert r7",
    ]


@pytest.mark.parametrize(
    ("waiting", "line"),
    [
        (0, "queue: empty"),
        (1, "queue: 1 session waiting"),
        (3, "queue: 3 sessions waiting"),
        (1000, "queue: 1000 sessions waiting"),
    ],
)
def test_the_report_names_the_queue(waiting: int, line: str) -> None:
    assert report(waiting=waiting).render().splitlines()[-2:] == [line, "undo: memjoin revert r7"]


def test_long_texts_are_clipped() -> None:
    changed = [Changed(Action.RETRACTED, "f1", "x" * 100, reason="r")]
    line = report(changed=changed).render().splitlines()[1]
    assert '"' + "x" * 59 + chr(0x2026) + '"' in line


def changed_lines(n: int) -> list[Changed]:
    return [Changed(Action.RETRACTED, f"f{i}", f"fact number {i}", reason="r") for i in range(n)]


def test_a_report_over_budget_is_cut_from_the_end() -> None:
    full = report(changed=changed_lines(40))
    text = full.render(budget=120)
    lines = text.splitlines()
    assert COUNTER.count(text) <= 120
    assert lines[0].startswith("run r7")
    assert lines[-2:] == ["queue: empty", "undo: memjoin revert r7"]
    assert lines[-3].startswith("… +")
    shown = len(lines) - 4
    assert lines[-3] == f"… +{40 - shown} more"


def test_a_report_on_its_budget_is_not_cut() -> None:
    full = report(changed=changed_lines(5)).render(budget=10_000)
    exact = COUNTER.count(full)
    assert report(changed=changed_lines(5)).render(budget=exact) == full
    assert "more" in report(changed=changed_lines(5)).render(budget=exact - 1)


def test_a_tiny_budget_keeps_the_head_marker_and_undo() -> None:
    lines = report(changed=changed_lines(5), waiting=2).render(budget=1).splitlines()
    assert lines == [
        "run r7 · 2 sessions · no changes",
        "… +5 more",
        "queue: 2 sessions waiting",
        "undo: memjoin revert r7",
    ]


def test_apply_counts_what_the_next_batch_can_take(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    assert applier.apply(run_id, doc(run_id)).waiting == 0
    Sessions(conn, clock).start("b", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    Sessions(conn, clock).start("c", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    write_copy(transcripts, "b", [prompt("I use git"), answer()])
    conn.execute(
        "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = 'b'",
        (format_instant(T0), format_instant(T0)),
    )
    conn.execute(  # pending without a copy: the next batch can't take it yet
        "UPDATE sessions SET status = 'pending', ended_at = ? WHERE ext_id = 'c'",
        (format_instant(T0),),
    )
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([], budget=40_000)
    assert batch is not None
    assert applier.apply(batch.run_id, doc_for(batch)).waiting == 0
    Sessions(conn, clock).start("d", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    write_copy(transcripts, "d", [prompt("I use R"), answer()])
    conn.execute(
        "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = 'd'",
        (format_instant(T0), format_instant(T0)),
    )
    write_copy(transcripts, "e", [prompt("I use C"), answer()])
    Sessions(conn, clock).start("e", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    conn.execute(
        "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = 'e'",
        (format_instant(T0), format_instant(T0)),
    )
    first = BatchBuilder(conn, clock, transcripts, ZONE).next([], budget=1)  # one session only
    assert first is not None
    assert applier.apply(first.run_id, doc_for(first)).waiting == 1


# --- episode keywords (slice 3) ---


def test_episode_keywords_are_applied_and_reverted(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    applier.apply(run_id, doc(run_id, add_episode("Statistics", keywords="Statistik")))
    [(episode, _)] = mem.episodes()
    assert episode.keywords == "Statistik"


def test_an_episode_keyword_correction_is_applied_and_reverted(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    old = mem.add_episode(
        EpisodeKind.EDUCATION, "Statistics", provenance=Provenance(Source.STATED), keywords="a"
    )
    run_id, sid = start(conn, clock, transcripts)
    change = op("correct", f"e{old.id}", reason="better words", changes={"keywords": "Statistik"})
    applier.apply(run_id, doc(run_id, change))
    [(live, _)] = mem.episodes()
    assert (live.title, live.keywords) == ("Statistics", "Statistik")
    created = conn.execute(
        "SELECT session_id, run_id FROM record_events WHERE episode_id = ? AND action = 'created'",
        (live.id,),
    ).fetchone()
    assert tuple(created) == (sid, run_id)
    Reverter(conn, clock, transcripts).revert(run_id)
    [(back, _)] = mem.episodes()
    assert (back.id, back.keywords) == (old.id, "a")
    found = recall_index(conn, clock, None, query="Statistik")
    assert found.refs == ()
    assert recall_index(conn, clock, None, query="Statistics").refs == (f"e{old.id}",)


def test_a_global_add_never_merges_into_a_domain_fact(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    cur = conn.execute(
        "INSERT INTO domains (uuid, name, recorded_at) VALUES ('d-1', 'statistics', ?)",
        (format_instant(clock.now()),),
    )
    exception = mem.add_fact(
        "detailed",
        Category.LEARNING,
        provenance=STATED,
        confidence=0.9,
        key="learning.depth",
        domain_id=cur.lastrowid,
    ).fact
    before = len(events(conn))
    report = applier.apply(
        run_id, doc(run_id, add_fact("detailed", category="learning", key="learning.depth"))
    )
    assert (report.counts["deduped"], report.counts["facts_added"]) == (0, 1)
    facts = [f for f, _ in mem.facts()]
    assert len(facts) == 2
    assert mem.fact(exception.id) == exception  # untouched: no confirm, same confidence
    assert all(e["fact_id"] != exception.id for e in events(conn)[before:])
    assert {f.domain_id for f in facts} == {None, exception.domain_id}


# --- later changes follow a correction earlier in the list (wave 2, A4.R1) ---


def test_changes_after_correcting_an_episode_land_in_its_new_version(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_episode(EpisodeKind.EDUCATION, "BSc Biology", provenance=STATED)  # e1
    report = applier.apply(
        run_id,
        doc(
            run_id,
            op(
                "correct", "e1", reason="the right name", changes={"title": "BSc Molecular Biology"}
            ),
            add_fact("Takes genetics", episode="e1"),
            add_person("e1"),
            add_episode("Genetics", label="new1", parent="e1"),
        ),
    )
    assert report.rejected == []
    [(fact, _)] = mem.facts()
    assert fact.episode_id == 2  # the corrected version, not the old e1
    assert mem.episode(3).parent_id == 2
    assert [p.episode_id for p, _ in mem.people()] == [2]


def test_ending_a_fact_corrected_earlier_in_the_list_ends_its_new_version(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact("Uses Excel", Category.TOOLING, provenance=STATED, confidence=0.9)  # f1
    report = applier.apply(
        run_id,
        doc(
            run_id,
            op("correct", "f1", reason="typo", changes={"text": "Uses LibreOffice"}),
            op("end", "f1", reason="stopped"),
        ),
    )
    assert report.rejected == []
    assert mem.facts() == []  # f2 is ended, f1 stays corrected
    assert mem.fact(2).period.valid_to is not None


def test_a_rejected_correction_moves_nothing(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact("Uses Excel", Category.TOOLING, provenance=STATED, confidence=0.9)  # f1
    report = applier.apply(
        run_id,
        doc(
            run_id,
            op("correct", "f9", reason="no such fact", changes={"text": "x"}),
            op("end", "f1", reason="stopped"),
        ),
    )
    assert len(report.rejected) == 1
    assert mem.fact(1).period.valid_to is not None


def test_a_chain_of_corrections_in_one_list_follows_to_the_newest(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact("Uses Excel", Category.TOOLING, provenance=STATED, confidence=0.9)  # f1
    report = applier.apply(
        run_id,
        doc(
            run_id,
            op("correct", "f1", reason="typo", changes={"text": "Uses LibreOffice"}),
            op("correct", "f1", reason="more exact", changes={"text": "Uses LibreOffice Calc"}),
            op("retract", "f1", reason="never used it"),
        ),
    )
    assert report.rejected == []
    assert mem.facts() == []
    assert (mem.fact(3).text, mem.fact(3).record_status) == (
        "Uses LibreOffice Calc",
        RecordStatus.RETRACTED,
    )


def test_a_confirm_after_a_correction_is_still_refused(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact(
        "Uses Excel", Category.TOOLING, provenance=Provenance(Source.OBSERVED), confidence=0.4
    )
    report = applier.apply(
        run_id,
        doc(
            run_id,
            op("correct", "f1", reason="typo", changes={"text": "Uses LibreOffice"}),
            op("confirm", "f1"),
        ),
    )
    assert [r.op for r in report.rejected] == ["confirm"]
    assert mem.fact(2).confidence == 0.9  # the stated correction's, not raised again


def test_the_holder_a_keyed_add_replaced_is_not_followed(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact(
        "3rd sem", Category.SITUATION, provenance=STATED, confidence=0.9, key="situation.semester"
    )  # f1, today: a keyed add the same day corrects it
    report = applier.apply(
        run_id,
        doc(
            run_id,
            add_fact("4th sem", category="situation", key="situation.semester"),
            op("end", "f1", reason="old value"),
        ),
    )
    assert [r.op for r in report.rejected] == ["end"]
    assert mem.fact(2).period.valid_to is None  # the new value stays open


def test_a_keyed_repeat_of_a_sensitive_value_is_that_value(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """Wave 2, A4.R7 (owner): it ended the hidden holder and stored the same text visible."""
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact(
        "lives in Berlin",
        Category.SITUATION,
        provenance=STATED,
        confidence=0.9,
        key="situation.residence",
        sensitive=True,
    )
    report = applier.apply(
        run_id,
        doc(run_id, add_fact("lives in Berlin", category="situation", key="situation.residence")),
    )
    assert report.rejected == []
    assert [(f.id, f.sensitive) for f, _ in mem.facts()] == [(1, True)]


# --- an older session consolidated late (wave 2, A4.R6; owner) ---


def test_an_older_sessions_value_lands_in_history(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    conn.execute("UPDATE sessions SET started_at = '2026-05-01T09:00:00Z' WHERE id = ?", (sid,))
    newer = mem.add_fact(
        "3rd sem", Category.SITUATION, provenance=STATED, confidence=0.9, key="situation.semester"
    ).fact
    report = applier.apply(
        run_id, doc(run_id, add_fact("2nd sem", category="situation", key="situation.semester"))
    )
    assert report.rejected == []
    assert [f.text for f, _ in mem.facts()] == ["3rd sem"]  # the newer value stays current
    old = mem.fact(2)
    assert (old.text, old.period.valid_from) == ("2nd sem", date(2026, 5, 1))
    assert old.period.valid_to == mem.local_day(newer.recorded_at)  # where the newer began


def test_a_keyed_value_starts_on_its_sessions_day(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, sid = start(conn, clock, transcripts)
    conn.execute("UPDATE sessions SET started_at = '2026-10-20T09:00:00Z' WHERE id = ?", (sid,))
    applier.apply(
        run_id, doc(run_id, add_fact("3rd sem", category="situation", key="situation.semester"))
    )
    [(fact, _)] = mem.facts()
    assert fact.period.valid_from == date(2026, 10, 20)


def later_session(conn: sqlite3.Connection, at: str) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', ?, ?)",
        (new_uuid(), new_uuid(), CWD, at),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_a_same_day_value_from_an_earlier_session_keeps_the_newer(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)  # the batch's session started at T0
    newer = later_session(conn, format_instant(T0 + timedelta(hours=1)))
    f = mem.add_fact(
        "3rd sem",
        Category.SITUATION,
        confidence=0.9,
        key="situation.semester",
        provenance=Provenance(Source.STATED, session_id=newer),
    ).fact.id
    conn.execute(  # stored live in that later session, after it began
        "UPDATE facts SET recorded_at = ? WHERE id = ?",
        (format_instant(T0 + timedelta(hours=1, minutes=5)), f),
    )
    report = applier.apply(
        run_id, doc(run_id, add_fact("2nd sem", category="situation", key="situation.semester"))
    )
    assert [r.reason for r in report.rejected] == [
        "f1 holds situation.semester with a newer statement for that time"
    ]
    assert [f.text for f, _ in mem.facts()] == ["3rd sem"]


def test_a_same_day_value_from_a_later_session_still_corrects(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    earlier = later_session(conn, format_instant(T0 - timedelta(hours=1)))
    mem.add_fact(
        "3rd sem",
        Category.SITUATION,
        confidence=0.9,
        key="situation.semester",
        provenance=Provenance(Source.STATED, session_id=earlier),
        valid_from=mem.local_day(T0),
    )
    report = applier.apply(
        run_id, doc(run_id, add_fact("4th sem", category="situation", key="situation.semester"))
    )
    assert report.rejected == []
    assert [f.text for f, _ in mem.facts()] == ["4th sem"]


def test_a_dated_keyed_add_still_refuses_a_later_holder(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    run_id, _ = start(conn, clock, transcripts)
    mem.add_fact(
        "3rd sem",
        Category.SITUATION,
        provenance=STATED,
        confidence=0.9,
        key="situation.semester",
        valid_from=date(2026, 9, 1),
    )
    report = applier.apply(
        run_id,
        doc(
            run_id,
            add_fact(
                "2nd sem", category="situation", key="situation.semester", valid_from="2026-02-01"
            ),
        ),
    )
    assert len(report.rejected) == 1  # its own date: no history, as before


# --- dating by when a line was said (second re-hunt, C.R2.1-3 and A.R2.4) ---


def keyed(text: str) -> dict[str, Any]:
    return add_fact(text, category="situation", key="situation.semester")


def holder_from(
    conn: sqlite3.Connection, mem: Memory, text: str, session_start: str, **kw: Any
) -> int:
    sid = later_session(conn, session_start)
    return mem.add_fact(
        text,
        Category.SITUATION,
        confidence=0.9,
        key="situation.semester",
        provenance=Provenance(Source.STATED, session_id=sid),
        **kw,
    ).fact.id


def test_a_long_session_dates_a_value_by_its_line(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """C.R2.1: the batch session started 10-20, but the line was said 10-30, after the
    holder (stored live on 10-25): the new value is the newest and replaces it."""
    line = prompt("I am in 4th sem now") | {"timestamp": "2026-10-30T09:00:00.000Z"}
    run_id, sid = start(conn, clock, transcripts, [line, answer()])
    conn.execute("UPDATE sessions SET started_at = '2026-10-20T09:00:00Z' WHERE id = ?", (sid,))
    holder = holder_from(conn, mem, "3rd sem", "2026-10-25T09:00:00Z")
    conn.execute(  # stored then (the fixture clock is 11-01)
        "UPDATE facts SET recorded_at = '2026-10-25T10:00:00Z' WHERE id = ?", (holder,)
    )
    report = applier.apply(run_id, doc(run_id, keyed("4th sem")))
    assert report.rejected == []
    [(fact, _)] = mem.facts()
    assert (fact.text, fact.period.valid_from) == ("4th sem", date(2026, 10, 30))


def test_an_older_value_never_ends_a_newer_one_dated_earlier(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """C.R2.2 / A.R2.4: said 10-25 ("since October"), so its start is 10-01; a session from
    10-20, consolidated late, is outdated for that time."""
    run_id, sid = start(conn, clock, transcripts)
    conn.execute("UPDATE sessions SET started_at = '2026-10-20T09:00:00Z' WHERE id = ?", (sid,))
    holder_from(conn, mem, "neovim since Oct", "2026-10-25T09:00:00Z", valid_from=date(2026, 10, 1))
    report = applier.apply(run_id, doc(run_id, keyed("uses vim")))
    assert [r.reason for r in report.rejected] == [
        "f1 holds situation.semester with a newer statement for that time"
    ]
    assert [f.text for f, _ in mem.facts()] == ["neovim since Oct"]


def test_an_older_value_never_makes_two_current_values(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """C.R2.3: f1 is current until f2 starts in 2027-02; an older session's value would have
    been stored current until then, beside f1."""
    run_id, sid = start(conn, clock, transcripts)
    conn.execute("UPDATE sessions SET started_at = '2026-10-20T09:00:00Z' WHERE id = ?", (sid,))
    holder_from(conn, mem, "3rd sem", "2026-09-01T09:00:00Z", valid_from=date(2026, 9, 1))
    holder_from(conn, mem, "4th sem", "2026-10-25T09:00:00Z", valid_from=date(2027, 2, 1))
    report = applier.apply(run_id, doc(run_id, keyed("2nd sem")))
    assert len(report.rejected) == 1
    current = [
        r[0]
        for r in conn.execute(
            "SELECT text FROM facts WHERE record_status = 'current' AND key = 'situation.semester' "
            "AND (valid_to IS NULL OR valid_to > '2026-10-20')"
        )
    ]
    assert sorted(current) == ["3rd sem", "4th sem"]  # f1 now, f2 from 2027-02: no third


def test_a_value_stored_live_late_in_a_long_session_isnt_ended_by_an_older_line(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, applier: Applier
) -> None:
    """Review: `remember` in a session that began days earlier was bounded by that start,
    so a line from before it, consolidated later, ended it."""
    run_id, sid = start(conn, clock, transcripts)
    conn.execute("UPDATE sessions SET started_at = '2026-10-20T09:00:00Z' WHERE id = ?", (sid,))
    long_one = later_session(conn, "2026-10-15T09:00:00Z")
    live = Memory(conn, FixedClock(datetime(2026, 10, 25, 12, tzinfo=UTC)), ZONE)
    live.add_fact(  # what `remember` writes: no run, the long session's id
        "3rd sem",
        Category.SITUATION,
        confidence=0.9,
        key="situation.semester",
        provenance=Provenance(Source.STATED, session_id=long_one),
    )
    report = applier.apply(run_id, doc(run_id, keyed("2nd sem")))
    holder = conn.execute("SELECT valid_to FROM facts WHERE text = '3rd sem'").fetchone()[0]
    assert holder is None  # still open: the older line didn't end it
    assert report.rejected == [] or "newer statement" in report.rejected[0].reason


def test_reverting_a_run_that_stored_a_history_value_leaves_the_holder(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    from memjoin.core.revert import Reverter

    run_id, sid = start(conn, clock, transcripts)
    conn.execute("UPDATE sessions SET started_at = '2026-05-01T09:00:00Z' WHERE id = ?", (sid,))
    mem.add_fact(
        "3rd sem", Category.SITUATION, provenance=STATED, confidence=0.9, key="situation.semester"
    )
    applier.apply(run_id, doc(run_id, keyed("2nd sem")))
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2
    Reverter(conn, clock, transcripts, ZONE).revert(run_id)
    statuses = dict(conn.execute("SELECT text, record_status FROM facts").fetchall())
    assert statuses == {"3rd sem": "current", "2nd sem": "retracted"}
    assert conn.execute("SELECT valid_to FROM facts WHERE text = '3rd sem'").fetchone()[0] is None


# --- a backlog of older values, oldest first (third re-hunt, R3.1; R3.5) ---


def older_session(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, ext: str, started: str
) -> None:
    Sessions(conn, clock).start(ext, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    write_copy(transcripts, ext, [prompt("my semester"), answer()])
    conn.execute(
        "UPDATE sessions SET status = 'pending', started_at = ?, ended_at = ?, copied_at = ? "
        "WHERE ext_id = ?",
        (started, format_instant(T0), format_instant(T0), ext),
    )


def test_a_backlog_of_older_values_keeps_each_in_its_own_time(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """R3.1: the second older value found the first one's history covering its start and was
    refused, though it is newer: it now shortens the older one, as a key ends its holder."""
    older_session(conn, clock, transcripts, "a", "2026-10-01T09:00:00Z")
    older_session(conn, clock, transcripts, "b", "2026-10-15T09:00:00Z")
    live = mem.add_fact(
        "3rd sem", Category.SITUATION, provenance=STATED, confidence=0.9, key="situation.semester"
    ).fact.id
    conn.execute("UPDATE facts SET recorded_at = '2026-10-25T10:00:00Z' WHERE id = ?", (live,))
    batch = BatchBuilder(conn, clock, transcripts, ZONE).next([])
    assert batch is not None
    changes = [
        keyed("1st sem") | {"ref": "s1#0"},
        keyed("2nd sem") | {"ref": "s2#0"},
        {"op": "summary", "session": "s1", "text": "gave the semester"},
        {"op": "summary", "session": "s2", "text": "gave the semester again"},
    ]
    report = applier.apply(
        batch.run_id, json.dumps({"run": f"r{batch.run_id}", "changes": changes})
    )
    assert report.rejected == []
    periods = conn.execute(
        "SELECT text, valid_from, valid_to FROM facts WHERE key = 'situation.semester' "
        "AND record_status = 'current' ORDER BY id"
    ).fetchall()
    assert [tuple(r) for r in periods] == [
        ("3rd sem", None, None),
        ("1st sem", "2026-10-01", "2026-10-15"),
        ("2nd sem", "2026-10-15", "2026-10-25"),
    ]


def test_a_cited_line_with_an_impossible_time_falls_back_to_the_session(
    conn: sqlite3.Connection, clock: FixedClock, transcripts: Path, mem: Memory, applier: Applier
) -> None:
    """R3.5: a line stamped near year 1 made `local_day` raise, and the whole apply failed."""
    line = prompt("I am in 4th sem now") | {"timestamp": "0001-01-01T00:00:00+02:00"}
    run_id, _ = start(conn, clock, transcripts, [line, answer()])
    report = applier.apply(run_id, doc(run_id, keyed("4th sem")))
    assert report.rejected == []
    [(fact, _)] = mem.facts()
    assert fact.period.valid_from == date(2026, 11, 1)  # the session's start day
