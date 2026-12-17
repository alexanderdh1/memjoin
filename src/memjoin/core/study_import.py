"""The study-history import, step 1: read a course file and plan what it would write.

A course file (`evidence/s<semester>-<course>.jsonl`, or `personal-<project>.jsonl`) holds the
user's approved account of old study work, one JSON row per topic per piece of proof, in the
row format version 1 (docs/decisions.md, "Study-history notice"). This module only reads and
maps; nothing here touches the database.

Mapping (decisions.md, points 3 to 5 and their check against the first real file):
- `lesson` → `shown heard_of unaided` with the taught mark (`TAUGHT_NOTE; <course> <lesson>`):
  a first mark only, ignored at any level above `unknown`.
- `exercise`, `handin`, `project` → `shown` when a file or commit of the user's shows it
  (`basis: work`), else `said`; `done` → `can_apply`, `partly` → `understands`; help `alone`
  → `unaided`, `group` and `unknown` → `hinted`, `ai` → `ai_written`; the note is `what`.
- `exam` → an `Exam` (a fact on the course episode later), never evidence on a topic.
- Provenance source: `basis: work` → observed, `word` → stated. The excerpt is the row's
  `source`, a pointer, never content; `date` becomes the piece's `happened_on`.

A row that breaks the format is rejected with one rule name (never its text) and the rest go
on. The first valid row sets the file's course and semester; a row of another is rejected.
"""

import json
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from difflib import SequenceMatcher
from typing import Literal

from memjoin.core.checks import Field, Refused, scan
from memjoin.core.clock import Clock, FixedClock, format_instant, local_date, parse_calendar
from memjoin.core.db import transaction
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.knowledge import (
    ConceptEvidence,
    Knowledge,
    happened_at,
    merge_keywords,
    normalise_name,
    renumber,
)
from memjoin.core.levels import (
    TAUGHT_NOTE,
    Evidence,
    EvidenceKind,
    Independence,
    Level,
    compute_level,
)
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, RecordStatus, Source
from memjoin.core.query import build_query
from memjoin.core.search import Search, make_search

ROW_VERSION = 1
REQUIRED_FIELDS = frozenset(
    {"v", "kind", "semester", "course", "lesson", "domain", "topic", "date", "date_from",
     "what", "help", "basis", "source"}
)  # fmt: skip
OPTIONAL_FIELDS = frozenset({"aliases", "keywords", "outcome"})
# Checked in this order; a row is rejected by the first it breaks.
RULES = (
    "not_json",
    "version",
    "unknown_field",
    "missing_field",
    "kind",
    "semester",
    "course",
    "lesson",
    "domain",
    "topic",
    "aliases",
    "keywords",
    "date",
    "date_from",
    "what",
    "outcome",
    "help",
    "basis",
    "source",
    "other_course",
)


@dataclass(frozen=True)
class Piece:
    """One evidence piece the import would write."""

    line: int
    domain: str
    concept: str
    aliases: tuple[str, ...]
    keywords: str | None
    kind: EvidenceKind
    level: Level
    independence: Independence
    source: Source
    note: str
    happened_on: str
    excerpt: str


@dataclass(frozen=True)
class Exam:
    """An exam row: the course's "passed the exam" fact, on the course episode."""

    line: int
    happened_on: str
    note: str
    excerpt: str
    source: Source


@dataclass(frozen=True)
class Rejected:
    """A row left out, by the first rule it breaks; never the row's text."""

    line: int
    rule: str


@dataclass(frozen=True)
class Plan:
    course: str | None
    semester: int | None
    pieces: tuple[Piece, ...]
    exams: tuple[Exam, ...]
    rejected: tuple[Rejected, ...]
    has_project: bool = False  # a valid `project` row: a semester-less file is then a project


def plan_file(text: str) -> Plan:
    """What a course file would write: its pieces and exams, and the rows rejected.

    Lines are split on LF only (a JSON string may hold U+2028 or U+0085); a trailing CR,
    a leading BOM and blank lines are dropped; line numbers count the file's lines."""
    course: str | None = None
    semester: int | None = None
    known = False
    has_project = False
    pieces: list[Piece] = []
    exams: list[Exam] = []
    rejected: list[Rejected] = []
    for number, raw in enumerate(text.removeprefix("\ufeff").split("\n"), start=1):
        line = raw.removesuffix("\r")
        if not line.strip():
            continue
        try:
            row = _read(line)
            if known and (row.course, row.semester) != (course, semester):
                raise _Reject("other_course")
        except _Reject as exc:
            rejected.append(Rejected(number, exc.rule))
            continue
        if not known:
            course, semester, known = row.course, row.semester, True
        has_project = has_project or row.kind == "project"
        if row.kind == "exam":
            exams.append(Exam(number, row.date, row.what, row.source, _SOURCE[row.basis]))
        else:
            pieces.append(_piece(number, row))
    return Plan(course, semester, tuple(pieces), tuple(exams), tuple(rejected), has_project)


_KINDS = ("lesson", "exercise", "handin", "project", "exam")
_WORK = frozenset({"exercise", "handin", "project"})
_NO_HELP = frozenset({"lesson", "exam"})
_DATE_FROM = frozenset({"commit", "page", "file", "calendar", "owner"})
_HELP: dict[str, Independence] = {
    "alone": "unaided",
    "group": "hinted",
    "unknown": "hinted",
    "ai": "ai_written",
}
_LEVEL: dict[str, Level] = {"done": "can_apply", "partly": "understands"}
_EVIDENCE: dict[str, EvidenceKind] = {"work": "shown", "word": "said"}
_SOURCE: dict[str, Source] = {"work": Source.OBSERVED, "word": Source.STATED}
_COURSE_MAX = 100
_LESSON_MAX = 40
_DOMAIN_MAX = 60  # as `domains.name`
_NAME_MAX = 80  # as a concept's name and each alias
_WHAT_MAX = 200  # as `concept_evidence.note`
_SOURCE_MAX = 200
_KEYWORDS_MAX = 15
_ALIASES_MAX = 10
_SEMESTER_MAX = 20  # a course title (100 + " (semester 20)") stays inside the 120 a title may be
_KEYWORDS_LENGTH = 300  # as the keywords write check
# The longest lesson note (TAUGHT_NOTE, "; ", a 100-character course, " ", a 40-character
# label) is 171 characters, inside the note's 200: no rule is needed for it.


class _Reject(Exception):
    def __init__(self, rule: str) -> None:
        super().__init__(rule)
        self.rule = rule


@dataclass(frozen=True)
class _Row:
    kind: str
    semester: int | None
    course: str
    lesson: str | None
    domain: str
    topic: str | None
    aliases: tuple[str, ...]
    keywords: str | None
    date: str
    what: str
    outcome: str | None
    help: str | None
    basis: str
    source: str


def _read(line: str) -> _Row:
    """The row, checked in `RULES` order; `_Reject` with the first rule it breaks."""
    try:
        obj = json.loads(line)
    except ValueError, RecursionError:  # JSONDecodeError, a 4,300+ digit number, deep nesting
        raise _Reject("not_json") from None
    if not isinstance(obj, dict):
        raise _Reject("not_json")
    if "v" in obj and not (type(obj["v"]) is int and obj["v"] == ROW_VERSION):
        raise _Reject("version")
    if set(obj) - REQUIRED_FIELDS - OPTIONAL_FIELDS:
        raise _Reject("unknown_field")
    if REQUIRED_FIELDS - set(obj):
        raise _Reject("missing_field")
    kind = obj["kind"]
    if not _one_of(kind, _KINDS):
        raise _Reject("kind")
    semester = obj["semester"]
    if not (semester is None and kind != "exam") and not (
        type(semester) is int and 1 <= semester <= _SEMESTER_MAX
    ):
        raise _Reject("semester")
    course = _text(obj["course"], _COURSE_MAX, "course")
    lesson = None if obj["lesson"] is None else _text(obj["lesson"], _LESSON_MAX, "lesson")
    domain = _name(obj["domain"], _DOMAIN_MAX, "domain")
    if kind == "exam":
        if obj["topic"] is not None:
            raise _Reject("topic")
        topic = None
    else:
        topic = _name(obj["topic"], _NAME_MAX, "topic")
    aliases = _aliases(obj.get("aliases"), topic)
    keywords = _keywords(obj.get("keywords"))
    date = obj["date"]
    try:
        parse_calendar(date)
    except TypeError, ValueError:
        raise _Reject("date") from None
    if not _one_of(obj["date_from"], _DATE_FROM):
        raise _Reject("date_from")
    what = _text(obj["what"], _WHAT_MAX, "what")
    outcome = obj.get("outcome")
    if (not _one_of(outcome, _LEVEL)) if kind in _WORK else (outcome is not None):
        raise _Reject("outcome")
    help_ = obj["help"]
    if (help_ is not None) if kind in _NO_HELP else (not _one_of(help_, _HELP)):
        raise _Reject("help")
    basis = obj["basis"]
    if not _one_of(basis, _SOURCE):
        raise _Reject("basis")
    source = _text(obj["source"], _SOURCE_MAX, "source")
    return _Row(
        kind, semester, course, lesson, domain, topic, aliases, keywords, date, what,
        outcome, help_, basis, source,
    )  # fmt: skip


def _one_of(value: object, allowed: Collection[str]) -> bool:
    """A string among `allowed` (a list or number is never one, and is never hashed)."""
    return isinstance(value, str) and value in allowed


def _text(value: object, limit: int, rule: str) -> str:
    """A string on one line: whitespace runs (newlines too) become one space, 1 to `limit`
    characters; any other control character refuses it (notes are shown one per line)."""
    if not isinstance(value, str):
        raise _Reject(rule)
    text = " ".join(value.split())
    if not 1 <= len(text) <= limit or any(unicodedata.category(c) == "Cc" for c in text):
        raise _Reject(rule)
    return text


def _name(value: object, limit: int, rule: str) -> str:
    """A name as memjoin stores it (`normalise_name`), 1 to `limit` characters."""
    if not isinstance(value, str):
        raise _Reject(rule)
    name = normalise_name(value)
    # control and invisible format characters (bidi overrides, zero-width) could spoof a line
    if not 1 <= len(name) <= limit or any(unicodedata.category(c) in ("Cc", "Cf") for c in name):
        raise _Reject(rule)
    return name


def _aliases(value: object, topic: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or len(value) > _ALIASES_MAX:
        raise _Reject("aliases")
    names = [_name(v, _NAME_MAX, "aliases") for v in value]
    return tuple(n for n in dict.fromkeys(names) if n != topic)


def _keywords(value: object) -> str | None:
    """Joined with `, `, so a comma inside one would make two."""
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > _KEYWORDS_MAX:
        raise _Reject("keywords")
    words = [_text(v, _KEYWORDS_LENGTH, "keywords") for v in value]
    joined = ", ".join(words)
    if any("," in w for w in words) or len(joined) > _KEYWORDS_LENGTH:
        raise _Reject("keywords")
    return joined or None


def _piece(line: int, row: _Row) -> Piece:
    assert row.topic is not None  # only an exam has none
    if row.kind == "lesson":
        label = f" {row.lesson}" if row.lesson else ""
        kind: EvidenceKind = "shown"
        level: Level = "heard_of"
        independence: Independence = "unaided"
        note = f"{TAUGHT_NOTE}; {row.course}{label}"
    else:
        assert row.outcome is not None
        assert row.help is not None
        kind, level = _EVIDENCE[row.basis], _LEVEL[row.outcome]
        independence, note = _HELP[row.help], row.what
    return Piece(
        line=line,
        domain=row.domain,
        concept=row.topic,
        aliases=row.aliases,
        keywords=row.keywords,
        kind=kind,
        level=level,
        independence=independence,
        source=_SOURCE[row.basis],
        note=note,
        happened_on=row.date,
        excerpt=row.source,
    )


# --- step 2: the review against the database (read-only) ---


@dataclass(frozen=True)
class Calendar:
    """`calendar.json`: each semester's first Monday and its number of weeks."""

    semesters: Mapping[int, tuple[date, int]]


Reason = Literal["refused", "future", "duplicate", "near_session", "outside_semester"]


NewKey = tuple[str, str]  # (domain, name): a concept new in the file, by its first row's topic
Ref = int | NewKey  # a held concept's current head, or a new one


@dataclass(frozen=True)
class Target:
    """A piece the import would write: on a held concept's current head (`concept_id`), or a
    concept new in the file (`new`). `aliases` and `keywords`: the names this row gives the
    concept (a new one's own on its first row, else added to it); `taken`: aliases that lead
    to another concept; `too_long`: keywords past the write limit."""

    piece: Piece
    concept_id: int | None
    domain_id: int | None
    new: NewKey | None = None
    aliases: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    taken: tuple[str, ...] = ()
    too_long: tuple[str, ...] = ()


@dataclass(frozen=True)
class Flag:
    line: int
    reason: Reason
    rule: str | None = None  # `refused`: the write scan's rules, never the text they caught


@dataclass(frozen=True)
class LevelChange:
    """A held concept (its current head) whose level the import would change."""

    concept_id: int
    domain: str
    name: str
    before: Level | None
    after: Level | None


@dataclass(frozen=True)
class NewConcept:
    """A concept the import would add: its level from the file alone, its lines, and up to
    three close names ("domain: name"), held ones first, then others new in the file."""

    domain: str
    name: str
    level: Level | None
    lines: tuple[int, ...]
    near: tuple[str, ...]
    taken: tuple[str, ...] = ()  # aliases its rows give that lead to another concept
    too_long: tuple[str, ...] = ()


@dataclass(frozen=True)
class NameChange:
    """Names the import would add to a held concept (its current head), and those it can't."""

    concept_id: int
    domain: str
    name: str
    aliases: tuple[str, ...]
    keywords: tuple[str, ...]
    taken: tuple[str, ...]
    too_long: tuple[str, ...]


SEMESTER_TITLE = "Semester {n}"  # a semester's episode, under the program the user names
COURSE_TITLE = "{course} (semester {n})"  # a course's episode, under its semester
EXAM_FACT = "passed the {course} exam"  # on the course episode; no grade is ever stored
EXAM_CONFIDENCE = 0.9  # the stated level
NO_PROJECT_ROWS = "no semester and no project rows"
_LATE = timedelta(days=30)  # a project ending this close to today may still continue


@dataclass(frozen=True)
class Planned:
    """An episode the import would make, or a held one it reuses as it is (`episode_id`);
    `elsewhere`: held episodes with the same title under another parent, not reused."""

    title: str
    episode_id: int | None
    valid_from: date | None
    valid_to: date | None
    elsewhere: tuple[int, ...] = ()
    under: int | None = None  # a new semester's: the program episode


@dataclass(frozen=True)
class ExamPlan:
    """The course's exam fact: new, or a held one reused as it is (`fact_id`)."""

    text: str
    on: date
    fact_id: int | None
    source: Source
    excerpt: str


@dataclass(frozen=True)
class Records:
    """The file's episodes and exam fact. `held`: why none are written (the evidence is
    written anyway); `exams_held`: exam rows no fact stands for."""

    held: str | None
    semester: Planned | None
    course: Planned | None  # the course's episode, or a project file's
    exam: ExamPlan | None
    exams_held: int
    note: str | None = None  # a hint for the user, e.g. that a project may continue


@dataclass(frozen=True)
class Review:
    plan: Plan
    targets: tuple[Target, ...]
    flags: tuple[Flag, ...]
    new_domains: tuple[str, ...]
    held_domains: tuple[str, ...]
    level_changes: tuple[LevelChange, ...]  # sorted by (domain, name)
    new_concepts: tuple[NewConcept, ...]  # in first-line order
    name_changes: tuple[NameChange, ...]  # in first-line order
    records: Records


_IMPORTER = "importer"  # the writer of imported pieces
_DAY = timedelta(days=1)
_NEAR = timedelta(days=7)  # a session piece this close to a row's date already holds it
_MAX_WEEKS = 60
_NEAR_MAX = 3  # close names shown per new concept
_NEAR_RATIO = 0.85  # difflib ratio from which two new names in a file are close
_NEAR_HITS = 20  # search hits looked at per new concept


def parse_calendar_file(text: str) -> Calendar:
    """`{"semesters": [{"semester": 1, "first_monday": "YYYY-MM-DD", "weeks": 15}, ...]}`;
    anything else is a `ValueError`."""

    def bad(why: str) -> ValueError:
        return ValueError(f"not a calendar file: {why}")

    try:
        obj = json.loads(text)
    except ValueError, RecursionError:
        raise bad("not JSON") from None
    if not isinstance(obj, dict) or set(obj) != {"semesters"}:
        raise bad("it holds exactly one key, `semesters`")
    if not isinstance(obj["semesters"], list):
        raise bad("`semesters` is a list")
    semesters: dict[int, tuple[date, int]] = {}
    for entry in obj["semesters"]:
        if not isinstance(entry, dict) or set(entry) != {"semester", "first_monday", "weeks"}:
            raise bad("each semester has exactly semester, first_monday and weeks")
        number, monday, weeks = entry["semester"], entry["first_monday"], entry["weeks"]
        if type(number) is not int or number < 1 or number in semesters:
            raise bad("each semester is a different whole number from 1")
        if type(weeks) is not int or not 1 <= weeks <= _MAX_WEEKS:
            raise bad(f"weeks is a whole number from 1 to {_MAX_WEEKS}")
        if not isinstance(monday, str) or len(monday) != len("YYYY-MM-DD"):
            raise bad("first_monday is a day, YYYY-MM-DD")
        try:
            first = parse_calendar(monday)
        except ValueError:
            raise bad("first_monday is a day, YYYY-MM-DD") from None
        if first.weekday() != 0:
            raise bad("first_monday is not a Monday")
        semesters[number] = (first, weeks)
    return Calendar(semesters)


def review(
    conn: sqlite3.Connection,
    plan: Plan,
    *,
    now: datetime,
    calendar: Calendar | None,
    program: int | None = None,
    ongoing: bool = False,
    zone: tzinfo | None = None,
) -> Review:
    """Each piece resolved to a held concept's current head (by name, then each alias in
    order; never across domains) or to a new one, and flagged, one reason per line:
    `future` (its first day after tomorrow in UTC, as `add_evidence` refuses), `duplicate`
    (an imported piece with the same `dedupe_key` on the concept's tree, or earlier in the
    file), `near_session` (a current session piece, not imported, within 7 days of its date,
    by UTC day) and `outside_semester` (a warning: its date doesn't overlap the semester by
    `calendar`, or the semester isn't in it). The first three leave the piece out of
    `targets`. `records`: the file's episodes and exam fact (`_records`). Reads only."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("naive datetime: now must carry a time zone")
    kn = Knowledge(conn, FixedClock(now))  # reads only: the clock is never used to write
    tomorrow = (now.astimezone(UTC) + timedelta(days=1)).date()
    held = {d.name: d.id for d in kn.domains()}
    names = _Names(kn, held)
    trees: dict[int, list[ConceptEvidence]] = {}
    kept: set[tuple[object, ...]] = set()
    targets: list[Target] = []
    flags: list[Flag] = []
    for piece in plan.pieces:
        domain_id = held.get(piece.domain)
        ref = names.resolve(piece)
        concept_id = ref if isinstance(ref, int) else None
        first, last = parse_calendar(piece.happened_on), parse_calendar(piece.happened_on, end=True)
        key = dedupe_key(piece.kind, piece.level, piece.independence, piece.happened_on, piece.note)
        # a held concept, a concept new in the file, or the one this row would make
        here: tuple[object, ...] = (
            (ref,) if isinstance(ref, int) else ref or (piece.domain, piece.concept)
        )
        tree: list[ConceptEvidence] = []
        if concept_id is not None:
            if concept_id not in trees:
                trees[concept_id] = [
                    e
                    for e in kn.tree_evidence(concept_id)
                    if e.record_status is RecordStatus.CURRENT
                ]
            tree = trees[concept_id]
        reason: Reason | None = None
        rules = _scan(piece)
        if rules:
            reason = "refused"
        elif first > tomorrow:
            reason = "future"
        elif (*here, *key) in kept or any(
            e.writer == _IMPORTER and _key_of(e) == key for e in tree
        ):
            reason = "duplicate"
        elif any(
            e.session_id is not None
            and e.writer != _IMPORTER
            and _near(first, last, e.when.astimezone(UTC).date())
            for e in tree
        ):
            reason = "near_session"
        elif _outside(calendar, plan.semester, first, last):
            reason = "outside_semester"
        if reason is not None:
            flags.append(Flag(piece.line, reason, rules or None))
        if reason in (None, "outside_semester"):
            targets.append(names.target(piece, ref, domain_id))
            kept.add((*here, *key))
    new_domains = tuple(sorted({t.piece.domain for t in targets} - set(held)))
    return Review(
        plan,
        tuple(targets),
        tuple(flags),
        new_domains,
        tuple(sorted(held)),
        _level_changes(kn, targets, now),
        _new_concepts(kn, conn, targets, now),
        _name_changes(kn, targets),
        _records(conn, plan, targets, now, calendar, program, ongoing, zone),
    )


def _records(
    conn: sqlite3.Connection,
    plan: Plan,
    targets: list[Target],
    now: datetime,
    calendar: Calendar | None,
    program: int | None,
    ongoing: bool,
    zone: tzinfo | None,
) -> Records:
    """The file's records as the write would make them (decisions.md, "Study import cycle
    5"). A held episode is matched by kind, parent and title (without case) and reused as it
    is, never changed; a new one is made only once its end has come (by the user's day), so
    nothing new reaches the card. Reads only.

    Two days on purpose: "over" is the user's own day (`zone`, as the card and `end` use),
    while a future exam is one whose first day is after tomorrow in UTC, the rule evidence
    dates follow (`add_evidence`)."""
    if plan.course is not None:  # the flags against the kind of file, before the id itself
        _check_flags(plan, program, ongoing)
    if program is not None:
        _check_program(conn, program)
    if plan.course is None:  # no valid row: no kind of file to check the flags against
        return Records("no valid rows", None, None, None, len(plan.exams))
    today = local_date(now, zone)
    if plan.semester is None:
        if not plan.has_project:  # study sessions: evidence alone (cycle 7)
            return Records(NO_PROJECT_ROWS, None, None, None, len(plan.exams))
        return _project_records(conn, plan, targets, ongoing, today)
    held = _held_reason(plan.semester, calendar, program)
    if held is not None:
        return Records(held, None, None, None, len(plan.exams))
    assert calendar is not None
    assert program is not None
    start, weeks = calendar.semesters[plan.semester]
    semester_end = start + timedelta(weeks=weeks)
    tomorrow = (now.astimezone(UTC) + timedelta(days=1)).date()
    exams = [e for e in plan.exams if parse_calendar(e.happened_on) <= tomorrow]
    last = max(exams, key=lambda e: parse_calendar(e.happened_on, end=True), default=None)
    course_end = semester_end
    if last is not None:
        course_end = max(course_end, parse_calendar(last.happened_on, end=True) + _DAY)
    title = SEMESTER_TITLE.format(n=plan.semester)
    semester_id, _ = _match(conn, EpisodeKind.EDUCATION, program, title)
    semester = Planned(title, semester_id, start, semester_end, under=program)
    course_title = COURSE_TITLE.format(course=plan.course, n=plan.semester)
    course_id, elsewhere = _match(
        conn, EpisodeKind.EDUCATION, semester_id, course_title, new_parent=semester_id is None
    )
    course = Planned(course_title, course_id, start, course_end, elsewhere)
    if course_id is not None:
        held_period = _period(conn, course_id)
        course = Planned(course_title, course_id, *held_period, elsewhere)
    elif course_end > today:
        return Records("course not over", None, None, None, len(plan.exams))
    exam = None
    if last is not None:
        text = EXAM_FACT.format(course=plan.course)
        fact_id = None if course_id is None else _held_fact(conn, course_id, text)
        on = parse_calendar(last.happened_on)
        exam = ExamPlan(text, on, fact_id, last.source, last.excerpt)
    records = Records(None, semester, course, exam, len(plan.exams) - len(exams))
    return _scanned_records(records, len(plan.exams))


def _check_flags(plan: Plan, program: int | None, ongoing: bool) -> None:
    """Three kinds of file: a semester course, a project (no semester, a project row) and
    study sessions (no semester, no project row)."""
    if plan.semester is not None:
        if ongoing:
            raise InvalidOperation("--ongoing is for a project file, not a semester course")
        return
    if program is not None:
        raise InvalidOperation("--program is for a semester course file, not a file without one")
    if ongoing and not plan.has_project:
        raise InvalidOperation("--ongoing is for a project file; this file has no project row")


def _project_records(
    conn: sqlite3.Connection, plan: Plan, targets: list[Target], ongoing: bool, today: date
) -> Records:
    """A project file's episode: a held one reused as it is, else dated by the rows to write."""
    assert plan.course is not None
    exams = len(plan.exams)  # a project has no exam fact
    held_id, elsewhere = _match(conn, EpisodeKind.PROJECT, None, plan.course)
    if held_id is not None:
        period = _period(conn, held_id)
        return Records(None, None, Planned(plan.course, held_id, *period, elsewhere), None, exams)
    if not targets:
        return Records("no rows to date the project", None, None, None, exams)
    first = min(parse_calendar(t.piece.happened_on) for t in targets)
    end = max(parse_calendar(t.piece.happened_on, end=True) for t in targets) + _DAY
    if not ongoing and end > today:
        return Records("project not over", None, None, None, exams)
    episode = Planned(plan.course, None, first, None if ongoing else end, elsewhere)
    note = None
    if not ongoing and today - end < _LATE:  # a file that may still grow: the end is final
        note = f"ends {end.isoformat()}; use --ongoing if it continues"
    return _scanned_records(Records(None, None, episode, None, exams, note=note), exams)


def _scanned_records(records: Records, exams: int) -> Records:
    """All records held if the write scan refuses any new title or the fact's text."""
    texts = [
        (Field.TITLE, p.title)
        for p in (records.semester, records.course)
        if p is not None and p.episode_id is None
    ]
    if records.exam is not None and records.exam.fact_id is None:
        texts.append((Field.TEXT, records.exam.text))
    if any(scan(field, text) for field, text in texts):
        return Records("refused by the write scan", None, None, None, exams)
    return records


def _held_reason(semester: int, calendar: Calendar | None, program: int | None) -> str | None:
    if calendar is None:
        return "no calendar"
    if program is None:
        return "no program (--program eN)"
    if semester not in calendar.semesters:
        return f"semester {semester} not in the calendar"
    return None


def _check_program(conn: sqlite3.Connection, program: int) -> None:
    row = conn.execute(
        "SELECT kind, record_status, sensitive FROM episodes WHERE id = ?", (program,)
    ).fetchone()
    if row is None:
        raise InvalidOperation(f"no episode e{program}")
    if row["record_status"] != RecordStatus.CURRENT:
        raise InvalidOperation(f"e{program} is {row['record_status']}")
    if row["kind"] != EpisodeKind.EDUCATION:
        raise InvalidOperation(f"e{program} is a {row['kind']} episode, not education")
    if row["sensitive"]:
        raise InvalidOperation(f"e{program} is sensitive; semesters can't hang under it")


def _match(
    conn: sqlite3.Connection,
    kind: EpisodeKind,
    parent: int | None,
    title: str,
    *,
    new_parent: bool = False,
) -> tuple[int | None, tuple[int, ...]]:
    """The lowest-id current episode of the kind under `parent` with the title (compared
    without case), and the same title elsewhere (not reused). Under a parent the import has
    yet to make (`new_parent`) nothing matches."""
    rows = conn.execute(
        "SELECT id, parent_id, title FROM episodes WHERE record_status = 'current' "
        "AND kind = ? ORDER BY id",
        (kind,),
    ).fetchall()
    same = [r for r in rows if normalise_name(r["title"]) == normalise_name(title)]
    found = None
    if not new_parent:
        found = next((r["id"] for r in same if r["parent_id"] == parent), None)
    return found, tuple(r["id"] for r in same if r["id"] != found)


def _period(conn: sqlite3.Connection, episode_id: int) -> tuple[date | None, date | None]:
    row = conn.execute(
        "SELECT valid_from, valid_to FROM episodes WHERE id = ?", (episode_id,)
    ).fetchone()
    start, end = row["valid_from"], row["valid_to"]
    return (
        None if start is None else date.fromisoformat(start),
        None if end is None else date.fromisoformat(end),
    )


def _held_fact(conn: sqlite3.Connection, episode_id: int, text: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM facts WHERE record_status = 'current' AND episode_id = ? AND text = ? "
        "ORDER BY id LIMIT 1",
        (episode_id, text),
    ).fetchone()
    return None if row is None else int(row["id"])


def import_said_at(happened_on: str, now: datetime) -> str:
    """The `said_at` text an imported piece written at `now` gets (no session): its day's
    12:00Z, capped at `now`, in the stored text form."""
    return min(format_instant(happened_at(happened_on)), format_instant(now))


def _evidence(piece: Piece, now: datetime) -> Evidence:
    """A target as the level engine would see it once written (its id is set later)."""
    return Evidence(
        0,
        piece.kind,
        piece.level,
        piece.independence,
        import_said_at(piece.happened_on, now),
        True,
        taught=piece.kind == "shown" and piece.note.startswith(TAUGHT_NOTE),
    )


def _level_changes(kn: Knowledge, targets: list[Target], now: datetime) -> tuple[LevelChange, ...]:
    extras: dict[int, list[Evidence]] = {}
    for t in targets:
        if t.concept_id is not None:
            extras.setdefault(t.concept_id, []).append(_evidence(t.piece, now))
    changes = []
    for concept_id, pieces in extras.items():
        held = kn.concept(concept_id)
        after = kn.simulate(concept_id, pieces).level
        if after != held.level:
            domain = kn.domain(held.domain_id).name
            changes.append(LevelChange(concept_id, domain, held.name, held.level, after))
    return tuple(sorted(changes, key=lambda c: (c.domain, c.name, c.concept_id)))


def _new_concepts(
    kn: Knowledge, conn: sqlite3.Connection, targets: list[Target], now: datetime
) -> tuple[NewConcept, ...]:
    grouped: dict[NewKey, list[Target]] = {}
    for t in targets:
        if t.new is not None:
            grouped.setdefault(t.new, []).append(t)
    search = make_search(conn, every_match=True)  # the owner judges every close name
    result = []
    for (domain, name), rows in grouped.items():
        level = compute_level(renumber([_evidence(t.piece, now) for t in rows])).level
        near = [*_near_held(kn, search, name), *_near_in_file(domain, name, grouped)]
        lines = tuple(t.piece.line for t in rows)
        taken = tuple(n for t in rows for n in t.taken)
        too_long = tuple(n for t in rows for n in t.too_long)
        result.append(
            NewConcept(domain, name, level, lines, tuple(near[:_NEAR_MAX]), taken, too_long)
        )
    return tuple(result)


def _name_changes(kn: Knowledge, targets: list[Target]) -> tuple[NameChange, ...]:
    grouped: dict[int, list[Target]] = {}
    for t in targets:
        if t.concept_id is not None and (t.aliases or t.keywords or t.taken or t.too_long):
            grouped.setdefault(t.concept_id, []).append(t)
    result = []
    for concept_id, rows in grouped.items():
        held = kn.concept(concept_id)
        result.append(
            NameChange(
                concept_id,
                kn.domain(held.domain_id).name,
                held.name,
                tuple(n for t in rows for n in t.aliases),
                tuple(n for t in rows for n in t.keywords),
                tuple(n for t in rows for n in t.taken),
                tuple(n for t in rows for n in t.too_long),
            )
        )
    return tuple(result)


class _Names:
    """The concepts' names as the write will meet them, row by row: the held ones (read from
    the database, never written) plus those the file's targets add before. Each row lands on
    the first of its topic and aliases that names a concept, so the review predicts the write
    exactly; an alias that leads to another concept is never added (`taken`)."""

    def __init__(self, kn: Knowledge, held: Mapping[str, int]) -> None:
        self._kn = kn
        self._held = held
        self._added: dict[tuple[str, str], Ref] = {}  # (domain, name) -> its concept
        self._keywords: dict[Ref, str | None] = {}

    def resolve(self, piece: Piece) -> Ref | None:
        for name in (piece.concept, *piece.aliases):
            found = self._owner(piece.domain, name)
            if found is not None:
                return found
        return None

    def target(self, piece: Piece, ref: Ref | None, domain_id: int | None) -> Target:
        """A row to write: its names registered, so later rows see them."""
        if ref is None:
            ref = (piece.domain, piece.concept)
            self._added[ref] = ref
            self._keywords[ref] = None
        aliases: list[str] = []
        taken: list[str] = []
        for name in (piece.concept, *piece.aliases):
            owner = self._owner(piece.domain, name)
            if owner is None:
                self._added[(piece.domain, name)] = ref
                aliases.append(name)
            elif owner != ref:
                taken.append(name)
        if ref not in self._keywords:
            assert isinstance(ref, int)
            self._keywords[ref] = self._kn.concept(ref).keywords
        text, keywords, too_long = merge_keywords(self._keywords[ref], _words(piece.keywords))
        self._keywords[ref] = text
        if isinstance(ref, int):
            return Target(
                piece, ref, domain_id, None, tuple(aliases), keywords, tuple(taken), too_long
            )
        return Target(piece, None, domain_id, ref, tuple(aliases), keywords, tuple(taken), too_long)

    def _owner(self, domain: str, name: str) -> Ref | None:
        found = self._added.get((domain, name))
        if found is not None:
            return found
        domain_id = self._held.get(domain)
        if domain_id is None:
            return None
        concept = self._kn.find_concept(name, domain_id)
        return None if concept is None else concept.id


def _words(keywords: str | None) -> list[str]:
    return [k.strip() for k in (keywords or "").split(",") if k.strip()]


def _near_held(kn: Knowledge, search: Search, name: str) -> list[str]:
    """Held concepts (current heads, any domain) the search finds for `name`, best first."""
    query = build_query(name, short=True)
    if not query.terms:
        return []
    hits = sorted(
        search.search(query, kinds={"concept"}, limit=_NEAR_HITS),
        key=lambda h: (-h.score, h.ref_id),
    )
    seen: set[int] = set()
    found = []
    for hit in hits:
        head = kn.head(hit.ref_id)
        if head.record_status is not RecordStatus.CURRENT or head.id in seen:
            continue
        seen.add(head.id)
        found.append(f"{kn.domain(head.domain_id).name}: {head.name}")
    return found


def _near_in_file(domain: str, name: str, grouped: Mapping[tuple[str, str], object]) -> list[str]:
    """Other new concepts of the file with a close name, in any domain."""
    return [f"{d}: {n}" for d, n in grouped if (d, n) != (domain, name) and _close(name, n)]


def _close(a: str, b: str) -> bool:
    """Equal but for a plural "s" (names of 3 or more letters), or a difflib ratio of 0.85."""
    if min(len(a), len(b)) >= 3 and a.removesuffix("s") == b.removesuffix("s"):
        return True
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    # the cheap upper bound first: names of very different lengths can't be close
    return matcher.real_quick_ratio() >= _NEAR_RATIO and matcher.ratio() >= _NEAR_RATIO


def _scan(piece: Piece) -> str:
    """The rules the write scan would refuse the piece by (its names, note and source), so the
    dry run never shows a value the write would refuse; "" when none."""
    values = [
        (Field.NAME, piece.domain),
        (Field.CONCEPT, piece.concept),
        *((Field.CONCEPT, a) for a in piece.aliases),
        (Field.KEYWORDS, piece.keywords),
        (Field.NOTE, piece.note),
        (Field.EXCERPT, piece.excerpt),
    ]
    found = {str(f.rule) for field, v in values if v is not None for f in scan(field, v)}
    return ", ".join(sorted(found))


def dedupe_key(
    kind: str, level: str | None, independence: str, happened_on: str | None, note: str
) -> tuple[str | None, ...]:
    """What makes two imported pieces the same; the write (cycle 4) is to use it too."""
    return (kind, level, independence, happened_on, normalise_name(note))


def _key_of(e: ConceptEvidence) -> tuple[str | None, ...]:
    return dedupe_key(e.kind, e.level, e.independence, e.happened_on, e.note)


def _near(first: date, last: date, day: date) -> bool:
    """`day` within 7 days of the span [first, last] (clamped at the calendar's ends)."""
    low = first - _NEAR if first > date.min + _NEAR else date.min
    high = last + _NEAR if last < date.max - _NEAR else date.max
    return low <= day <= high


def _outside(calendar: Calendar | None, semester: int | None, first: date, last: date) -> bool:
    """The span [first, last] misses the semester's weeks (or the semester can't be checked)."""
    if calendar is None or semester is None:
        return False
    if semester not in calendar.semesters:
        return True
    start, weeks = calendar.semesters[semester]
    return last < start or first >= start + timedelta(weeks=weeks)


# --- step 3: the write (one consolidation run per file) ---

IMPORT_PROVIDER = "study-import"


@dataclass(frozen=True)
class Imported:
    """What a write did. `run_id` None: nothing to write, so no run was made. `refused`: rows
    the write scan refused (skipped, their rules in the run's `rejections`). `names_added`:
    aliases and keywords added to concepts that existed by the row's turn (cycle 4b);
    `names_not_added`: rows with an alias that leads to another concept or a keyword past the
    limit."""

    review: Review
    run_id: int | None
    domains: int
    concepts: int
    evidence: int
    refused: int
    names_added: int
    names_not_added: int
    refusals: tuple[tuple[int, str], ...]  # the write scan's: (line, rules), in line order
    episodes: int = 0
    facts: int = 0
    records_refused: int = 0


def write_plan(
    conn: sqlite3.Connection,
    plan: Plan,
    *,
    clock: Clock,
    calendar: Calendar | None,
    model: str | None = None,
    program: int | None = None,
    ongoing: bool = False,
    zone: tzinfo | None = None,
) -> Imported:
    """Write a course file's plan as one consolidation run (provider `study-import`), all in
    one transaction at one instant. The plan is reviewed again inside it, so a stale dry run
    is never trusted; only its targets are written, each as evidence by writer `importer` with
    no session, on its found concept or a new one (with the row's aliases and keywords). A
    target the write scan refuses is skipped alone (its domain, concept and evidence go
    together), and its rule is kept, never its text. The file's records (cycle 5: episodes and
    the exam fact, as `review` plans them) are written first, all or none: a refusal skips
    them and keeps the evidence. Any other error rolls everything back. Nothing to write: no
    run."""
    if model is not None and not model:
        raise ValueError("model must be a name or None")
    now = clock.now()
    at = format_instant(now)
    kn = Knowledge(conn, FixedClock(now), savepoints=True)
    with transaction(conn):
        checked = review(
            conn, plan, now=now, calendar=calendar, program=program, ongoing=ongoing, zone=zone
        )
        flagged = [(f.line, f.rule or "") for f in checked.flags if f.reason == "refused"]
        if not checked.targets and not _new_records(checked.records):
            return Imported(checked, None, 0, 0, 0, len(flagged), 0, 0, tuple(flagged))
        cur = conn.execute(
            "INSERT INTO consolidation_runs (uuid, started_at, provider, model) "
            "VALUES (?, ?, ?, ?)",
            (new_uuid(), at, IMPORT_PROVIDER, model),
        )
        assert cur.lastrowid is not None
        run_id = cur.lastrowid
        counts = Counter[str]()
        # (the file's line, the rule): never row text, which may hold what a rule caught
        scanned: list[tuple[int, str]] = list(flagged)
        counts["refused"] = len(flagged)
        memory = Memory(conn, FixedClock(now), zone, savepoints=True)
        counts.update(_write_records(conn, memory, checked.records, program, run_id))
        created: dict[NewKey, int] = {}
        planned: set[NewKey] = set()
        for target in checked.targets:
            if target.new is not None and target.new not in created:
                if target.new in planned:  # its concept's first row was refused: so is this
                    scanned.append((target.piece.line, "earlier_row"))
                    counts["refused"] += 1
                    continue
                planned.add(target.new)
            conn.execute("SAVEPOINT study_row")
            try:
                made = _write_target(kn, target, run_id, created)
            except Refused as exc:
                conn.execute("ROLLBACK TO study_row")
                rule = ", ".join(sorted({str(f.rule) for f in exc.findings}))
                scanned.append((target.piece.line, rule))
                counts["refused"] += 1
            else:
                counts.update(made)
            conn.execute("RELEASE study_row")
        stats = {
            "domains": counts["domains"],
            "concepts": counts["concepts"],
            "evidence": counts["evidence"],
            "rejected": len(plan.rejected),
            "refused": counts["refused"],
            "names_not_added": counts["names_not_added"],
            "aliases_added": counts["aliases_added"],
            "keywords_added": counts["keywords_added"],
            "episodes": counts["episodes"],
            "facts": counts["facts"],
            "records_refused": counts["records_refused"],
            "exams_held": len(plan.exams)
            if counts["records_refused"]
            else checked.records.exams_held,
            "outside_semester": sum(f.reason == "outside_semester" for f in checked.flags),
        }
        for flag in checked.flags:
            if flag.reason not in ("outside_semester", "refused"):  # counted above
                key = f"skipped_{flag.reason}"
                stats[key] = stats.get(key, 0) + 1
        refused = sorted([(r.line, r.rule) for r in plan.rejected] + scanned)
        rejections = [{"op": "row", "line": line, "rule": rule} for line, rule in refused]
        conn.execute(
            "UPDATE consolidation_runs SET status = 'done', finished_at = ?, stats = ?, "
            "rejections = ? WHERE id = ?",
            (at, json.dumps(stats, sort_keys=True), json.dumps(rejections), run_id),
        )
    return Imported(
        checked,
        run_id,
        counts["domains"],
        counts["concepts"],
        counts["evidence"],
        counts["refused"],
        counts["aliases_added"] + counts["keywords_added"],
        counts["names_not_added"],
        tuple(sorted(scanned)),
        counts["episodes"],
        counts["facts"],
        counts["records_refused"],
    )


def _new_records(records: Records) -> bool:
    planned = (records.semester, records.course)
    new_episode = any(p is not None and p.episode_id is None for p in planned)
    return new_episode or (records.exam is not None and records.exam.fact_id is None)


def _write_records(
    conn: sqlite3.Connection,
    memory: Memory,
    records: Records,
    program: int | None,
    run_id: int,
) -> Counter[str]:
    """The planned episodes (each new one made, then ended at its planned end) and the exam
    fact, in one savepoint: a refusal leaves none of them (`records_refused`)."""
    made = Counter[str]()
    if not _new_records(records):
        return made
    provenance = Provenance(Source.STATED, run_id=run_id)
    conn.execute("SAVEPOINT study_records")
    try:
        parent = program
        for planned in (records.semester, records.course):
            if planned is None:
                continue
            if planned.episode_id is not None:
                parent = planned.episode_id
                continue
            kind = EpisodeKind.EDUCATION if records.semester is not None else EpisodeKind.PROJECT
            episode = memory.add_episode(
                kind,
                planned.title,
                provenance=provenance,
                parent_id=parent,
                valid_from=planned.valid_from,
            )
            if planned.valid_to is not None:
                memory.end(
                    RecordKind.EPISODE, episode.id, provenance=provenance, at=planned.valid_to
                )
            parent = episode.id
            made["episodes"] += 1
        exam = records.exam
        if exam is not None and exam.fact_id is None:
            memory.add_fact(
                exam.text,
                Category.OTHER,
                provenance=Provenance(exam.source, excerpt=exam.excerpt, run_id=run_id),
                confidence=EXAM_CONFIDENCE,
                episode_id=parent,
                valid_from=exam.on,
            )
            made["facts"] += 1
    except Refused:
        conn.execute("ROLLBACK TO study_records")
        made = Counter(records_refused=1)
    conn.execute("RELEASE study_records")
    return made


def _write_target(
    kn: Knowledge, target: Target, run_id: int, created: dict[NewKey, int]
) -> Counter[str]:
    """One target as the review planned it: its domain and concept if new (`created` keeps
    the file's new concepts by key), the names it adds, and its evidence; what it did."""
    piece = target.piece
    made = Counter[str]()
    provenance = Provenance(piece.source, excerpt=piece.excerpt, run_id=run_id)
    concept_id = target.concept_id
    taken = bool(target.taken or target.too_long)
    if concept_id is None:
        assert target.new is not None
        concept_id = created.get(target.new)
    if concept_id is None:
        domain_id = target.domain_id
        if domain_id is None:
            if kn.domain_named(piece.domain) is None:
                made["domains"] += 1
            domain_id = kn.find_or_add_domain(piece.domain, provenance=provenance).id
        if kn.find_concept(piece.concept, domain_id) is not None:
            raise InvalidOperation(f"line {piece.line}: the review and the write disagree")
        concept_id = kn.find_or_add_concept(
            piece.concept,
            domain_id,
            aliases=target.aliases,
            keywords=", ".join(target.keywords) or None,
            provenance=provenance,
        ).id
        made["concepts"] += 1
    elif target.aliases or target.keywords:
        added = kn.add_names(
            concept_id, aliases=target.aliases, keywords=target.keywords, provenance=provenance
        )
        made["aliases_added"] += len(added.aliases)
        made["keywords_added"] += len(added.keywords)
        taken = taken or bool(added.taken or added.too_long)
    if taken:
        made["names_not_added"] += 1
    kn.add_evidence(
        concept_id,
        piece.kind,
        piece.level,
        note=piece.note,
        writer=_IMPORTER,
        independence=piece.independence,
        happened_on=piece.happened_on,
        provenance=provenance,
    )
    made["evidence"] += 1
    if made["concepts"]:
        assert target.new is not None
        created[target.new] = concept_id  # only once its row is written whole
    return made
