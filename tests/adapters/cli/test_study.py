"""`memjoin study-import FILE [--calendar FILE] [--write]` (study import cycle 6). Example user
only; every file is under tmp_path."""

import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.adapters.cli.main import main
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import EpisodeKind, Memory, Provenance, Source

NOW = datetime(2026, 12, 3, 9, tzinfo=UTC)
STATED = Provenance(Source.STATED)
SECRET = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"


def cli(home: Path, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=None,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    assert cli(h, "init")[0] == 0
    return h


def row(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "v": 1,
        "kind": "exercise",
        "semester": 2,
        "course": "Statistics",
        "lesson": "L03",
        "domain": "statistics",
        "topic": "t-test",
        "date": "2025-09-15",
        "date_from": "file",
        "what": "solved exercises 1 to 3",
        "help": "alone",
        "basis": "work",
        "source": "sem2: statistics/L03/exercise1.R",
        "outcome": "done",
    }
    base.update(changes)
    return base


def course_file(tmp_path: Path, *rows: dict[str, Any] | str, name: str = "s2.jsonl") -> Path:
    path = tmp_path / name
    text = "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows)
    path.write_bytes(text.encode("utf-8"))
    return path


def calendar_file(tmp_path: Path, text: str | None = None) -> Path:
    path = tmp_path / "calendar.json"
    body = {"semesters": [{"semester": 2, "first_monday": "2025-09-01", "weeks": 15}]}
    path.write_text(text if text is not None else json.dumps(body), encoding="utf-8")
    return path


def counts(home: Path) -> tuple[int, ...]:
    conn = connect(home / "memory.db")
    try:
        return tuple(
            conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("domains", "concepts", "concept_evidence", "consolidation_runs")
        )
    finally:
        conn.close()


def held(home: Path, name: str, dom: str = "statistics") -> int:
    conn = connect(home / "memory.db")
    try:
        kn = Knowledge(conn, FixedClock(NOW))
        d = kn.find_or_add_domain(dom, provenance=STATED).id
        return kn.find_or_add_concept(name, d, provenance=STATED).id
    finally:
        conn.close()


def test_a_dry_run_writes_nothing(home: Path, tmp_path: Path) -> None:
    held(home, "algebra basics", dom="algebra")
    path = course_file(
        tmp_path,
        row(),
        row(topic="anova", what="b"),
        row(kind="exam", topic=None, help=None, outcome=None, what="passed the exam"),
        "not json",
    )
    before = counts(home)
    code, out, err = cli(home, "study-import", str(path))
    assert (code, err) == (0, "")
    assert counts(home) == before
    assert out.splitlines() == [
        "study import · Statistics, semester 2 · dry run, nothing written"
        " · no calendar: semesters not checked",
        "rows: 2 to write, 1 exam held for later, 1 refused",
        "refused: line 4 not_json",
        "new domains: statistics · held: algebra",
        "new concepts:",
        "- statistics: t-test · can_apply · line 1",
        "- statistics: anova · can_apply · line 2",
        "records: held (no calendar)",
        "would add 2 evidence, 2 concepts, 1 domain · write with --write, undo with memjoin revert",
    ]


def test_level_changes_flags_and_close_names(home: Path, tmp_path: Path) -> None:
    held(home, "t-test")
    held(home, "anova", dom="data science")
    path = course_file(
        tmp_path,
        row(),
        row(topic="anova", what="b"),
        row(topic="z-test", date="2027-01-01"),
        row(topic="chi square", date="2025-07-01"),
    )
    code, out, _ = cli(home, "study-import", str(path), "--calendar", str(calendar_file(tmp_path)))
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "study import · Statistics, semester 2 · dry run, nothing written"
    assert "left out: line 3 future" in lines
    assert "warnings: line 4 outside_semester" in lines
    assert "- statistics: anova · can_apply · line 2 · near: data science: anova" in lines
    assert lines[lines.index("level changes:") + 1] == "- statistics: t-test · none → can_apply"


def test_write_then_revert(home: Path, tmp_path: Path) -> None:
    path = course_file(tmp_path, row(), row(topic="anova", what="b"))
    code, out, err = cli(home, "study-import", str(path), "--write")
    assert (code, err) == (0, "")
    lines = out.splitlines()
    assert lines[0] == (
        "study import · Statistics, semester 2 · written as r1 · no calendar: semesters not checked"
    )
    assert lines[-1] == ("wrote 2 evidence, 2 concepts, 1 domain · undo: memjoin revert r1")
    assert counts(home) == (1, 2, 2, 1)
    assert cli(home, "revert", "r1")[0] == 0


def test_writing_twice_writes_nothing_the_second_time(home: Path, tmp_path: Path) -> None:
    path = course_file(tmp_path, row(), row(topic="anova", what="b"))
    cli(home, "study-import", str(path), "--write")
    code, out, _ = cli(home, "study-import", str(path), "--write")
    assert code == 0
    assert "left out: line 1 duplicate, line 2 duplicate" in out.splitlines()
    assert out.splitlines()[-1] == "nothing written"
    assert counts(home)[3] == 1


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize(
    "changes",
    [
        {"what": f"key {SECRET}"},
        {"topic": f"t {SECRET}"},
        {"aliases": [f"t {SECRET}"]},
        {"keywords": [f"k {SECRET}"]},
        {"domain": f"d {SECRET}"},
        {"source": f"sem2: {SECRET}"},
    ],
)
def test_a_value_the_write_scan_refuses_is_never_shown(
    home: Path, tmp_path: Path, changes: dict[str, Any], write: bool
) -> None:
    path = course_file(tmp_path, row(), row(**({"topic": "anova", "what": "b"} | changes)))
    code, out, err = cli(home, "study-import", str(path), *(["--write"] if write else []))
    assert code == 0
    assert "refused: line 2 secret" in out.splitlines()
    assert SECRET not in out + err
    if write:
        assert out.splitlines()[-1] == (
            "wrote 1 evidence, 1 concept, 1 domain · 1 refused by the write scan"
            " · undo: memjoin revert r1"
        )


def test_a_course_name_the_scan_refuses_is_not_shown(home: Path, tmp_path: Path) -> None:
    path = course_file(tmp_path, row(course=f"c {SECRET}"))
    out = cli(home, "study-import", str(path))[1]
    assert SECRET not in out
    assert "the course name is refused by the write scan" in out.splitlines()[0]


def test_a_dry_run_changes_nothing_at_all(home: Path, tmp_path: Path) -> None:
    def dump() -> list[tuple[object, ...]]:
        conn = connect(home / "memory.db")
        try:
            tables = [
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            ]
            return [
                (t, *map(tuple, conn.execute(f"SELECT * FROM {t}").fetchall()))
                for t in sorted(tables)
            ] + [("version", conn.execute("PRAGMA user_version").fetchone()[0])]
        finally:
            conn.close()

    held(home, "t-test")
    path = course_file(tmp_path, row(), row(topic="anova", what="b"))
    before = dump()
    assert cli(home, "study-import", str(path))[0] == 0
    assert dump() == before


def test_long_sections_are_cut(home: Path, tmp_path: Path) -> None:
    rows = [row(topic=f"topic {n:03}", what=f"w{n}") for n in range(200)]
    out = cli(home, "study-import", str(course_file(tmp_path, *rows)))[1]
    lines = out.splitlines()
    assert lines[1] == "rows: 200 to write"
    assert "… 170 more" in lines
    assert len(lines) <= 40
    assert lines[-1].startswith("would add 200 evidence, 200 concepts, 1 domain")


@pytest.mark.parametrize(
    ("rows", "second"),
    [
        ((), "rows: 0 to write"),
        (("", "  "), "rows: 0 to write"),
        (("not json", "[]"), "rows: 0 to write, 2 refused"),
    ],
)
def test_a_file_with_no_valid_rows(
    home: Path, tmp_path: Path, rows: tuple[str, ...], second: str
) -> None:
    code, out, _ = cli(home, "study-import", str(course_file(tmp_path, *rows)), "--write")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "study import · no valid rows · nothing to write"
    assert lines[1] == second
    assert lines[-1] == "nothing written"
    assert counts(home)[3] == 0


def test_an_exam_only_file(home: Path, tmp_path: Path) -> None:
    exam = row(kind="exam", topic=None, help=None, outcome=None, what="passed the exam")
    out = cli(home, "study-import", str(course_file(tmp_path, exam)), "--write")[1]
    assert out.splitlines()[:2] == [
        "study import · Statistics, semester 2 · nothing to write"
        " · no calendar: semesters not checked",
        "rows: 0 to write, 1 exam held for later",
    ]


def test_refused_rows_show_when_nothing_is_written(home: Path, tmp_path: Path) -> None:
    path = course_file(tmp_path, "not json", row(what="password: hunter2xyz"))
    out = cli(home, "study-import", str(path), "--write")[1]
    assert "refused: line 1 not_json, line 2 password" in out.splitlines()
    assert "hunter2xyz" not in out


def test_a_bom_and_crlf_file(home: Path, tmp_path: Path) -> None:
    path = tmp_path / "s2.jsonl"
    path.write_bytes(("\ufeff" + json.dumps(row()) + "\r\n").encode("utf-8"))
    out = cli(home, "study-import", str(path))[1]
    assert out.splitlines()[1] == "rows: 1 to write"


def test_a_file_too_big_is_not_read(home: Path, tmp_path: Path) -> None:
    path = tmp_path / "big.jsonl"
    path.write_bytes(b" " * 5_000_001)
    code, out, err = cli(home, "study-import", str(path))
    assert (code, out) == (1, "")
    assert "over 5 MB" in err


def held_concepts(home: Path, *names: str) -> None:
    conn = connect(home / "memory.db")
    kn = Knowledge(conn, FixedClock(NOW))
    d = kn.find_or_add_domain("statistics", provenance=STATED).id
    for name in names:
        kn.find_or_add_concept(name, d, provenance=STATED)
    conn.commit()
    conn.close()


def test_names_to_add_on_a_held_concept(home: Path, tmp_path: Path) -> None:
    held_concepts(home, "t-test", "anova")
    path = course_file(
        tmp_path,
        row(aliases=["welch", "anova"], keywords=["mean"]),
        row(topic="anova", what="b", keywords=["f"]),
        row(topic="anova", what="c", aliases=["x"], source=f"sem2: {SECRET}"),  # refused
    )
    out = cli(home, "study-import", str(path))[1]
    lines = out.splitlines()
    at = lines.index("names to add:")
    assert lines[at + 1 : at + 3] == [
        "- statistics: t-test · aliases welch · keywords mean · taken: anova",
        "- statistics: anova · keywords f",
    ]
    assert "x" not in lines[at + 2]
    out = cli(home, "study-import", str(path), "--write")[1]
    last = out.splitlines()[-1]
    assert "3 names added" in last
    assert "1 row's names not added (taken or too long)" in last


def test_a_new_concepts_taken_alias_is_shown(home: Path, tmp_path: Path) -> None:
    path = course_file(
        tmp_path,
        row(topic="levene"),
        row(topic="bartlett", what="b"),
        row(topic="brown", aliases=["levene", "bartlett"], what="c"),
    )
    out = cli(home, "study-import", str(path))[1]
    assert "- statistics: levene · can_apply · lines 1, 3 · taken: bartlett" in out.splitlines()


def test_the_names_block_is_cut(home: Path, tmp_path: Path) -> None:
    names = [f"c{i:02d}" for i in range(35)]
    held_concepts(home, *names)
    rows = [row(topic=n, what=f"w{n}", aliases=[f"{n} alias"]) for n in names]
    out = cli(home, "study-import", str(course_file(tmp_path, *rows)))[1]
    lines = out.splitlines()
    at = lines.index("names to add:")
    assert lines[at + 31] == "… 5 more"


def test_a_project_file(home: Path, tmp_path: Path) -> None:
    project = row(kind="project", semester=None, lesson=None, course="Weather station")
    path = course_file(tmp_path, project, name="personal-weather.jsonl")
    out = cli(home, "study-import", str(path))[1]
    assert (
        out.splitlines()[0] == "study import · Weather station · project · dry run, nothing written"
    )


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("not json", "not a calendar file"),
        ('{"semesters": [{"semester": 2, "first_monday": "2025-09-02", "weeks": 15}]}', "Monday"),
    ],
)
def test_a_bad_calendar(home: Path, tmp_path: Path, text: str, said: str) -> None:
    path = course_file(tmp_path, row())
    code, out, err = cli(
        home, "study-import", str(path), "--calendar", str(calendar_file(tmp_path, text)), "--write"
    )
    assert (code, out) == (1, "")
    assert said in err
    assert counts(home) == (0, 0, 0, 0)


def test_a_missing_calendar(home: Path, tmp_path: Path) -> None:
    path = course_file(tmp_path, row())
    code, out, err = cli(home, "study-import", str(path), "--calendar", str(tmp_path / "no.json"))
    assert (code, out) == (1, "")
    assert "can't read" in err


@pytest.mark.parametrize("kind", ["missing", "folder", "not utf-8"])
def test_a_file_that_cant_be_read(home: Path, tmp_path: Path, kind: str) -> None:
    path = tmp_path / "s2.jsonl"
    if kind == "folder":
        path.mkdir()
    elif kind == "not utf-8":
        path.write_bytes(b'{"v": 1, "what": "\xff\xfe"}\n')
    code, out, err = cli(home, "study-import", str(path), "--write")
    assert (code, out) == (1, "")
    assert len(err.splitlines()) == 1
    assert "can't read" in err
    assert counts(home) == (0, 0, 0, 0)


def test_not_set_up(tmp_path: Path) -> None:
    path = course_file(tmp_path, row())
    code, _, err = cli(tmp_path / "nothing", "study-import", str(path))
    assert code == 1
    assert "memjoin init" in err


@pytest.mark.parametrize(("version", "said"), [(99, "newer"), (3, "memjoin migrate")])
def test_a_schema_it_doesnt_know(home: Path, tmp_path: Path, version: int, said: str) -> None:
    conn = connect(home / "memory.db")
    conn.execute(f"PRAGMA user_version = {version}")
    conn.close()
    code, out, err = cli(home, "study-import", str(course_file(tmp_path, row())))
    assert (code, out) == (1, "")
    assert said in err


def test_a_file_is_required(home: Path) -> None:
    assert cli(home, "study-import")[0] == 2


# --- records (cycle 5) -----------------------------------------------------------------------


def program(home: Path) -> int:
    conn = connect(home / "memory.db")
    try:
        mem = Memory(conn, FixedClock(NOW))
        return mem.add_episode(EpisodeKind.EDUCATION, "BSc Biology", provenance=STATED).id
    finally:
        conn.close()


def exam_row(on: str = "2025-12") -> dict[str, Any]:
    return row(kind="exam", topic=None, help=None, outcome=None, what="passed", date=on)


def test_the_records_line(home: Path, tmp_path: Path) -> None:
    e = program(home)
    path = course_file(tmp_path, row(), exam_row())
    cal = str(calendar_file(tmp_path))
    out = cli(home, "study-import", str(path), "--calendar", cal, "--program", f"e{e}")[1]
    assert (
        "records: new Semester 2 under e1 (2025-09-01 → 2025-12-15)"
        " · new Statistics (semester 2) (2025-09-01 → 2026-01-01)"
        " · new fact: passed the Statistics exam (2025-12-01)"
    ) in out.splitlines()
    assert out.splitlines()[-1].startswith(
        "would add 1 evidence, 1 concept, 1 domain, 2 episodes, 1 fact"
    )
    out = cli(home, "study-import", str(path), "--calendar", cal, "--program", str(e), "--write")[1]
    assert "wrote 1 evidence, 1 concept, 1 domain, 2 episodes, 1 fact" in out.splitlines()[-1]
    out = cli(home, "study-import", str(path), "--calendar", cal, "--program", "e1")[1]
    assert "records: Semester 2 e2 (kept) · Statistics (semester 2) e3 (kept) · fact f1 (kept)" in (
        out.splitlines()
    )


def test_records_held_say_why(home: Path, tmp_path: Path) -> None:
    program(home)
    path = course_file(tmp_path, row(), exam_row())
    out = cli(home, "study-import", str(path), "--calendar", str(calendar_file(tmp_path)))[1]
    assert "records: held (no program (--program eN))" in out.splitlines()
    assert "rows: 1 to write, 1 exam held for later" in out.splitlines()


@pytest.mark.parametrize("value", ["E1", "e", "e0", "e-1", "x1", "e1.5", "0"])
def test_a_bad_program_is_one_line(home: Path, tmp_path: Path, value: str) -> None:
    path = course_file(tmp_path, row())
    code, out, err = cli(home, "study-import", str(path), "--program", value)
    assert (code, out) == (1, "")
    assert err.count("\n") == 1
    assert "--program" in err


def test_a_program_that_cant_be_used_is_one_line(home: Path, tmp_path: Path) -> None:
    code, out, err = cli(home, "study-import", str(course_file(tmp_path, row())), "--program", "e9")
    assert (code, out, err) == (1, "", "no episode e9\n")
    project = row(kind="project", semester=None, lesson=None, course="Weather station")
    path = course_file(tmp_path, project, name="personal.jsonl")
    e = program(home)  # a program that exists: only the kind of file is wrong
    code, out, err = cli(home, "study-import", str(path), "--program", f"e{e}")
    assert (code, out) == (1, "")
    assert err.startswith("--program is for a semester course file")


def test_an_ongoing_project(home: Path, tmp_path: Path) -> None:
    project = row(kind="project", semester=None, lesson=None, course="Weather station")
    path = course_file(tmp_path, project, name="personal.jsonl")
    out = cli(home, "study-import", str(path), "--ongoing")[1]
    assert "records: new Weather station (2025-09-15 → ongoing)" in out.splitlines()
    out = cli(home, "study-import", str(path))[1]
    assert "records: new Weather station (2025-09-15 → 2025-09-16)" in out.splitlines()


def study_log(**changes: Any) -> dict[str, Any]:
    base = {
        "kind": "lesson",
        "semester": None,
        "course": "Thesis study",
        "help": None,
        "outcome": None,
        "basis": "word",
        "lesson": "Session 2026-11-05",
        "date": "2026-11-05",
        "date_from": "owner",
        "domain": "ai engineering",
    }
    return row(**{**base, **changes})  # fmt: skip


def test_a_file_of_study_sessions(home: Path, tmp_path: Path) -> None:
    path = course_file(tmp_path, study_log(), name="thesis-log.jsonl")
    out = cli(home, "study-import", str(path), "--calendar", str(calendar_file(tmp_path)))[1]
    lines = out.splitlines()
    assert lines[0] == "study import · Thesis study · no semester · dry run, nothing written"
    assert "records: held (no semester and no project rows)" in lines
    assert "outside_semester" not in out
    code, out, err = cli(home, "study-import", str(path), "--ongoing")
    assert (code, out) == (1, "")
    assert err.startswith("--ongoing is for a project file")


def test_a_project_ending_lately_shows_the_ongoing_hint(home: Path, tmp_path: Path) -> None:
    project = row(kind="project", semester=None, lesson=None, course="Weather station",
                  date="2026-11-20")  # fmt: skip
    path = course_file(tmp_path, project, name="personal.jsonl")
    lines = cli(home, "study-import", str(path))[1].splitlines()
    assert (
        "records: new Weather station (2026-11-20 → 2026-11-21)"
        " · ends 2026-11-21; use --ongoing if it continues"
    ) in lines
    written = cli(home, "study-import", str(path), "--write")[1]
    assert "--ongoing" not in written  # once written, the end is final: no hint
