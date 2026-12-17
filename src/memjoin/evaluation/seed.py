"""Load a seed file into a database through the write API (docs/plans/eval-0.md), so seeded
records pass the same scans and rules as production. Returns seed name -> display ref.

- Sections run in a fixed order: `domains`, `episodes`, `facts`, `people`, `concepts`,
  `tasks`; a reference names an item of an earlier section, or an earlier item of the same
  section.
- `tasks` (phase 5, 2026-11-17) go through `core.tasks.Tasks` in the seed session, whose
  folder is no project's, so a seeded task has none. Under the fixed clock a done task ends
  as it starts (`active_s` 0); an active one stays active.
  Titles must be unique: a repeated open title would return the first task.
- Names, keys and references are checked for the whole file before anything is written.
  A write the core refuses (the content scan, a key clash) stops the load part-way: the
  database is then unusable, which is fine for a database built for one run.
- Every write has the seed session's provenance; `source` is `stated` (default) or
  `observed`, never anything else (web content never writes, not even here).
- Generated names: a corrected fact's old version is `<name>.old`; a concept's evidence pieces
  are `<name>.v1`, `.v2`, …; user names may not look like these. Domains have no display id
  and get no ref.
"""

import re
import sqlite3
from collections.abc import Mapping
from datetime import date, tzinfo
from pathlib import Path
from typing import Any

from memjoin.core.clock import Clock
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge import Knowledge
from memjoin.core.marker import MAX_TITLE, TaskChange, TaskStart
from memjoin.core.memory import CONFIDENCE, Category, EpisodeKind, Memory, Provenance, Source
from memjoin.core.queue import Queue
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.task_kinds import PACES, TASK_KINDS
from memjoin.core.tasks import Tasks

SEED_SESSION = "eval-seed"
SEED_CWD = "/eval-seed"  # its own folder, so excluding it excludes nothing else
WRITER = "eval-seed"

_ORDER = ("domains", "episodes", "facts", "people", "concepts", "tasks")
_FIELDS: dict[str, tuple[set[str], set[str]]] = {  # section: (required, optional)
    "domains": ({"name", "domain"}, {"keywords"}),
    "episodes": (
        {"name", "kind", "title"},
        {"parent", "path", "valid_from", "expected_end", "keywords", "sensitive", "ended"},
    ),
    "facts": (
        {"name", "text", "category"},
        {
            "key",
            "episode",
            "domain",
            "keywords",
            "sensitive",
            "valid_from",
            "expected_end",
            "source",
            "confidence",
            "ended",
            "corrected_to",
        },
    ),
    "people": ({"name", "person", "role", "episode"}, set()),
    "concepts": ({"name", "concept", "domain"}, {"aliases", "keywords", "evidence"}),
    "tasks": ({"name", "title", "kind", "minutes", "status"}, {"pace"}),
}
_EVIDENCE = ({"kind", "note"}, {"level", "independence"})
_CORRECTION: tuple[set[str], set[str]] = ({"text", "reason"}, set())
_REFS = {"episodes": {"parent": "episodes"}, "facts": {"episode": "episodes", "domain": "domains"}}
_REFS |= {"people": {"episode": "episodes"}, "concepts": {"domain": "domains"}}
_RESERVED = re.compile(r".*\.(old|v[0-9]+)")
_SOURCES = {"stated": Source.STATED, "observed": Source.OBSERVED}


def load_seed(
    conn: sqlite3.Connection, clock: Clock, zone: tzinfo | None, data: Mapping[str, Any]
) -> dict[str, str]:
    _validate(data)
    sessions = Sessions(conn, clock, zone)
    session = sessions.start(
        SEED_SESSION, cwd=SEED_CWD, transcript_src=None, source=StartSource.STARTUP
    )
    refs = _Loader(conn, clock, zone, session.id).load(data)
    # Closed and skipped through the queue's own exclude rule, so no sweep or consolidation
    # run ever offers it (it has no transcript).
    sessions.end(SEED_SESSION, reason="other", cwd=SEED_CWD, transcript_src=None)
    Queue(conn, clock, Path(SEED_CWD)).prefilter([SEED_CWD])
    return refs


def _validate(data: Mapping[str, Any]) -> None:
    unknown = set(data) - set(_ORDER) - {"_about"}
    if unknown:
        raise ValueError(f"unknown seed sections: {', '.join(sorted(unknown))}")
    seen: dict[str, str] = {}  # name -> section
    titles: set[str] = set()
    for section in _ORDER:
        for item in data.get(section, []):
            name = item.get("name") if isinstance(item, Mapping) else None
            where = f"seed {section} {name!r}"
            if not isinstance(name, str) or not name:
                raise ValueError(f"seed {section}: an item without a name")
            _check_fields(item, _FIELDS[section], where)
            if name in seen:
                raise ValueError(f"{where}: the name is used twice")
            if _RESERVED.fullmatch(name):
                raise ValueError(f"{where}: names ending .old or .vN are reserved")
            for field, target in _REFS.get(section, {}).items():
                ref = item.get(field)
                if ref is not None and seen.get(ref) != target:
                    raise ValueError(f"{where}: {field} {ref!r} is not an earlier {target} item")
            source = item.get("source", "stated")
            if source not in _SOURCES:
                raise ValueError(f"{where}: source {source!r} (only stated or observed)")
            if "corrected_to" in item:
                _check_fields(item["corrected_to"], _CORRECTION, f"{where} corrected_to")
            for piece in item.get("evidence", []):
                _check_fields(piece, _EVIDENCE, f"{where} evidence")
            if section == "tasks":
                _check_task(item, where, titles)
            seen[name] = section


def _check_task(item: Mapping[str, Any], where: str, titles: set[str]) -> None:
    """Before any write: what core would refuse part-way through the load."""
    title = item["title"]
    if (
        not isinstance(title, str)
        or not title
        or title != title.strip()
        or not title.isprintable()
        or len(title) > MAX_TITLE
    ):
        raise ValueError(f"{where}: title is 1 to {MAX_TITLE} printable characters, trimmed")
    if title in titles:
        raise ValueError(f"{where}: the title is used twice")
    titles.add(title)
    if not isinstance(item["kind"], str) or item["kind"] not in TASK_KINDS:
        raise ValueError(f"{where}: kind {item['kind']!r} is not a task kind")
    if "pace" in item and (not isinstance(item["pace"], str) or item["pace"] not in PACES):
        raise ValueError(f"{where}: pace {item['pace']!r} (claude or user)")
    minutes = item["minutes"]
    if type(minutes) is not int or not 1 <= minutes <= 1440:
        raise ValueError(f"{where}: minutes is a whole number from 1 to 1440")
    if item["status"] not in ("active", "done"):
        raise ValueError(f"{where}: status {item['status']!r} (active or done)")


def _check_fields(item: Any, fields: tuple[set[str], set[str]], where: str) -> None:
    if not isinstance(item, Mapping):
        raise ValueError(f"{where}: not a table")
    required, optional = fields
    missing, unknown = required - set(item), set(item) - required - optional
    if missing:
        raise ValueError(f"{where}: missing {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{where}: unknown {', '.join(sorted(unknown))}")


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value) if value is not None else None


class _Loader:
    def __init__(
        self, conn: sqlite3.Connection, clock: Clock, zone: tzinfo | None, session_id: int
    ) -> None:
        self.memory = Memory(conn, clock, zone)
        self.knowledge = Knowledge(conn, clock)
        self.tasks = Tasks(conn, clock, zone, Path(SEED_CWD))  # no transcript is ever read
        self.session_id = session_id
        self.refs: dict[str, str] = {}
        self.ids: dict[str, int] = {}  # every name, domains included

    def load(self, data: Mapping[str, Any]) -> dict[str, str]:
        for section in _ORDER:
            for item in data.get(section, []):
                try:
                    getattr(self, f"_{section}")(item)
                except (InvalidOperation, ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"seed {section} {item['name']!r}: {exc}") from exc
        return self.refs

    def _provenance(self, source: str = "stated") -> Provenance:
        return Provenance(_SOURCES[source], session_id=self.session_id)

    def _name(self, name: str, kind: RecordKind | None, record_id: int) -> None:
        self.ids[name] = record_id
        if kind is not None:
            self.refs[name] = display_id(kind, record_id)

    def _domains(self, item: Mapping[str, Any]) -> None:
        domain = self.knowledge.find_or_add_domain(
            item["domain"], provenance=self._provenance(), keywords=item.get("keywords")
        )
        self._name(item["name"], None, domain.id)

    def _episodes(self, item: Mapping[str, Any]) -> None:
        episode = self.memory.add_episode(
            EpisodeKind(item["kind"]),
            item["title"],
            provenance=self._provenance(),
            parent_id=self.ids[item["parent"]] if "parent" in item else None,
            path=item.get("path"),
            valid_from=_day(item.get("valid_from")),
            expected_end=_day(item.get("expected_end")),
            sensitive=bool(item.get("sensitive", False)),
            keywords=item.get("keywords"),
        )
        self._name(item["name"], RecordKind.EPISODE, episode.id)
        if "ended" in item:
            self.memory.end(
                RecordKind.EPISODE,
                episode.id,
                provenance=self._provenance(),
                at=_day(item["ended"]),
            )

    def _facts(self, item: Mapping[str, Any]) -> None:
        source = item.get("source", "stated")
        fact = self.memory.add_fact(
            item["text"],
            Category(item["category"]),
            provenance=self._provenance(source),
            confidence=float(item.get("confidence", CONFIDENCE[_SOURCES[source]])),
            key=item.get("key"),
            episode_id=self.ids[item["episode"]] if "episode" in item else None,
            keywords=item.get("keywords"),
            sensitive=bool(item.get("sensitive", False)),
            valid_from=_day(item.get("valid_from")),
            expected_end=_day(item.get("expected_end")),
            domain_id=self.ids[item["domain"]] if "domain" in item else None,
        ).fact
        name, fact_id = item["name"], fact.id
        if "corrected_to" in item:
            change = item["corrected_to"]
            self._name(f"{name}.old", RecordKind.FACT, fact_id)
            fact_id = self.memory.correct_fact(
                fact_id, provenance=self._provenance(), reason=change["reason"], text=change["text"]
            ).id
        self._name(name, RecordKind.FACT, fact_id)
        if "ended" in item:
            self.memory.end(
                RecordKind.FACT, fact_id, provenance=self._provenance(), at=_day(item["ended"])
            )

    def _people(self, item: Mapping[str, Any]) -> None:
        person = self.memory.add_person(
            item["person"],
            item["role"],
            episode_id=self.ids[item["episode"]],
            provenance=self._provenance(),
        )
        self._name(item["name"], RecordKind.PERSON, person.id)

    def _concepts(self, item: Mapping[str, Any]) -> None:
        concept = self.knowledge.find_or_add_concept(
            item["concept"],
            self.ids[item["domain"]],
            provenance=self._provenance(),
            aliases=item.get("aliases", ()),
            keywords=item.get("keywords"),
        )
        self._name(item["name"], RecordKind.CONCEPT, concept.id)
        for number, piece in enumerate(item.get("evidence", []), start=1):
            added = self.knowledge.add_evidence(
                concept.id,
                piece["kind"],
                piece.get("level"),
                note=piece["note"],
                writer=WRITER,
                provenance=self._provenance(),
                independence=piece.get("independence", "unaided"),
            )
            self._name(f"{item['name']}.v{number}", RecordKind.EVIDENCE, added.id)

    def _tasks(self, item: Mapping[str, Any]) -> None:
        start = TaskStart(item["title"], item["kind"], item["minutes"], pace=item.get("pace"))
        task_id = self.tasks.start(start, session_id=self.session_id).task.id
        if item["status"] == "done":
            self.tasks.apply(TaskChange(task_id, "done"), session_id=self.session_id)
        self._name(item["name"], RecordKind.TASK, task_id)
