"""Facts and episodes: add, end, correct, retract, confirm, and read with states (design chunk 1).

Nothing is overwritten or deleted: a change ends, corrects or retracts a record, and every
change writes a `record_events` row in the same transaction. A corrected episode keeps its
facts and child episodes; reads follow `corrected_by` to the live successor, so no link is
rewritten. Content checks (key scopes, never-store, instruction scan) live in their own module.
"""

import re
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, tzinfo
from enum import Enum, StrEnum
from typing import Any

from memjoin.core.checks import (
    Field,
    Finding,
    Refused,
    check_key,
    check_person,
    key_scope,
    normalise_person_text,
    scan,
)
from memjoin.core.clock import Clock, format_instant, local_date, parse_instant
from memjoin.core.db import savepoint, transaction
from memjoin.core.errors import InvalidOperation, RecordNotFound, StorageError
from memjoin.core.folders import Places, places, same_folder
from memjoin.core.ids import RecordKind, display_id, new_uuid
from memjoin.core.records import Period, State, state_of


class Category(StrEnum):
    IDENTITY = "identity"
    SITUATION = "situation"
    PREFERENCE = "preference"
    TOOLING = "tooling"
    GOAL = "goal"
    CONSTRAINT = "constraint"
    INTEREST = "interest"
    LEARNING = "learning"
    OTHER = "other"


class EpisodeKind(StrEnum):
    EDUCATION = "education"
    WORK = "work"
    PROJECT = "project"
    ACTIVITY = "activity"
    OTHER = "other"


class Source(StrEnum):
    """Who vouches for a change. There is deliberately no `web` value."""

    STATED = "stated"
    OBSERVED = "observed"
    CONFIRMED = "confirmed"


class EventAction(StrEnum):
    CREATED = "created"
    CONFIRMED = "confirmed"
    ENDED = "ended"
    CORRECTED = "corrected"
    RETRACTED = "retracted"
    REOPENED = "reopened"  # undo of a run (chunk 9)
    RESTORED = "restored"  # undo of a run (chunk 9)


class RecordStatus(StrEnum):
    CURRENT = "current"
    CORRECTED = "corrected"
    RETRACTED = "retracted"


class _Keep(Enum):
    KEEP = "keep"


KEEP = _Keep.KEEP
"""Default for `correct_*` fields: keep the old record's value."""

LIVE = frozenset({State.CURRENT, State.CHECK})


# A new fact's confidence by source (design chunk 4, "Evidence and confidence").
CONFIDENCE = {Source.STATED: 0.9, Source.OBSERVED: 0.4, Source.CONFIRMED: 1.0}
# An observed fact seen again in another session: +0.2 per session, below stated.
SIGHTING_STEP = 0.2
OBSERVED_CAP = 0.8
# Below this a fact is never injected (card, push, learning settings) and recall marks it unsure.
MIN_CONFIDENCE = 0.6


_CALLER = re.compile(r"[a-z][a-z0-9_-]{0,39}", re.ASCII)
MAIN_CALLER = "main"


def _is_outside(caller: str | None) -> bool:
    return caller is not None and caller != MAIN_CALLER


@dataclass(frozen=True)
class Provenance:
    """Who vouches for a change. `caller` (whole-system item 4) names who asked when the
    calling side says so: `main` for the user's own chat, another system's name (`tasks`).
    It is a free label from the calling model, so it can only lower trust: any other name is
    `outside`, not the user's word, and `main` gives nothing an unnamed call lacks. Null means
    not stated (the user's chat, the hooks, consolidation, revert, older rows)."""

    source: Source
    session_id: int | None = None
    excerpt: str | None = None
    run_id: int | None = None  # the consolidation run that made the change
    caller: str | None = None

    def __post_init__(self) -> None:
        if self.caller is not None and not _CALLER.fullmatch(self.caller):
            raise InvalidOperation(
                "a caller is an agent name: a-z first, then a-z, 0-9, _ or -, max 40"
            )

    @property
    def outside(self) -> bool:
        """Another system asked, so this isn't the user's own word (phase 4 cycle 5)."""
        return _is_outside(self.caller)


def remembered_as(caller: str | None, session_id: int | None) -> tuple[Provenance, float]:
    """How a `remember` is stored: the user's own chat is their word (stated, 1.0); from any
    other caller it is observed at the low confidence that keeps it hidden until they confirm."""
    if _is_outside(caller):
        source, confidence = Source.OBSERVED, CONFIDENCE[Source.OBSERVED]
    else:
        source, confidence = Source.STATED, 1.0
    return Provenance(source, session_id=session_id, caller=caller), confidence


def _check_outside_fact(key: str | None, sensitive: bool, valid_from: date | None) -> None:
    """What another caller's fact may not carry. A date on a key would refuse the user's own
    write for that key until that day."""
    if sensitive:
        raise InvalidOperation("another caller can't store a sensitive fact")
    if key is not None and valid_from is not None:
        raise InvalidOperation("another caller can't date a keyed fact: leave valid_from out")


@dataclass(frozen=True)
class Fact:
    id: int
    uuid: str
    text: str
    category: Category
    key: str | None
    episode_id: int | None
    keywords: str | None
    sensitive: bool
    confidence: float
    period: Period
    record_status: RecordStatus
    corrected_by: int | None
    recorded_at: datetime
    domain_id: int | None = None  # learning facts only: the domain an exception applies to


@dataclass(frozen=True)
class Episode:
    id: int
    uuid: str
    kind: EpisodeKind
    parent_id: int | None
    title: str
    path: str | None
    period: Period
    sensitive: bool
    record_status: RecordStatus
    corrected_by: int | None
    recorded_at: datetime
    keywords: str | None = None  # hidden search words (migration 0003); searched, never injected
    also: tuple[str, ...] = ()  # a project's further folders (`memjoin add-folder`)

    @property
    def folders(self) -> tuple[str, ...]:
        return self.also if self.path is None else (self.path, *self.also)


@dataclass(frozen=True)
class Event:
    id: int
    action: EventAction
    source: Source
    session_id: int | None
    excerpt: str | None
    reason: str | None
    recorded_at: datetime


@dataclass(frozen=True)
class Person:
    """Someone in one of the user's episodes: a name and a role, nothing else."""

    id: int
    uuid: str
    name: str
    role: str
    episode_id: int
    period: Period  # never an expected end
    record_status: RecordStatus
    corrected_by: int | None
    recorded_at: datetime


@dataclass(frozen=True)
class Added:
    fact: Fact
    ended: Fact | None
    corrected: Fact | None = None  # the same day's holder it replaced (wave 2, A5.1/A4.3)


class _SameDay(Exception):
    """The key slot's holder starts on the new fact's start day: correct it instead."""

    def __init__(self, holder_id: int) -> None:
        super().__init__(holder_id)
        self.holder_id = holder_id


_TABLE = {RecordKind.FACT: "facts", RecordKind.EPISODE: "episodes", RecordKind.PERSON: "people"}
_EVENT_COLUMN = {
    RecordKind.FACT: "fact_id",
    RecordKind.EPISODE: "episode_id",
    RecordKind.PERSON: "person_id",
}
_COPIED = {
    RecordKind.FACT: (
        "text",
        "category",
        "key",
        "episode_id",
        "keywords",
        "sensitive",
        "confidence",
        "valid_from",
        "valid_to",
        "expected_end",
        "domain_id",
    ),
    RecordKind.EPISODE: (
        "kind",
        "parent_id",
        "title",
        "path",
        "sensitive",
        "valid_from",
        "valid_to",
        "expected_end",
        "keywords",
    ),
}


# Correction fields that leave the value as the user gave it (an observation may change them).
_KEEPS_THE_VALUE = frozenset({"episode_id", "keywords", "expected_end"})


class Memory:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock,
        zone: tzinfo | None = None,
        *,
        savepoints: bool = False,
    ) -> None:
        """`savepoints=True`: each write joins the caller's open transaction as a savepoint
        (consolidation apply); by default each write is its own transaction."""
        self._savepoints = savepoints
        self._conn = conn
        self._clock = clock
        self._zone = zone

    def today(self) -> date:
        """The local calendar date now (configured zone, else the OS zone)."""
        return local_date(self._clock.now(), self._zone)

    def now(self) -> datetime:
        return self._clock.now()

    def local_day(self, instant: datetime) -> date:
        """The local calendar date of `instant`, in the same zone as `today`."""
        return local_date(instant, self._zone)

    # --- writes ---

    def add_episode(
        self,
        kind: EpisodeKind,
        title: str,
        *,
        provenance: Provenance,
        parent_id: int | None = None,
        path: str | None = None,
        valid_from: date | None = None,
        expected_end: date | None = None,
        sensitive: bool = False,
        keywords: str | None = None,
    ) -> Episode:
        with self._write() as now:
            _refuse(_scanned(provenance, title=title, path=path, keywords=keywords))
            _check_period(valid_from, None, expected_end)
            if parent_id is not None:
                self._require_live_episode(parent_id)
            row = {
                "kind": kind,
                "parent_id": parent_id,
                "title": title,
                "path": path,
                "valid_from": valid_from,
                "expected_end": expected_end,
                "sensitive": sensitive,
                "keywords": keywords,
            }
            episode_id = self._insert("episodes", row, now)
            self._event(RecordKind.EPISODE, episode_id, EventAction.CREATED, provenance, now)
        return self.episode(episode_id)

    def add_fact(
        self,
        text: str,
        category: Category,
        *,
        provenance: Provenance,
        confidence: float,
        key: str | None = None,
        episode_id: int | None = None,
        keywords: str | None = None,
        sensitive: bool = False,
        valid_from: date | None = None,
        expected_end: date | None = None,
        domain_id: int | None = None,
        said_at: datetime | None = None,
    ) -> Added:
        """Insert a fact. A keyed fact ends the slot's open holder at its own start.

        `domain_id`: a learning exception for one domain (design chunk 4); the key slot is per
        (key, episode, domain), so a domain value and the global one coexist. Another caller
        (`Provenance.outside`) never ends a fact: a held slot refuses it.

        A holder that starts the same day can't be ended (days are whole, a period can't be
        empty), so it is corrected with the new value: the newest value wins and the old one
        stays in the history as corrected (wave 2, A5.1/A4.3; owner, 2026-11-11). A holder
        starting later refuses. `said_at` (consolidation: when the cited line was said): a
        value said before the holder was goes to history, ended where the next live value of
        the slot starts, and the holder stays; refused when that time is already covered
        (wave 2, A4.R6; owner, 2026-11-13; second re-hunt C.R2.1-3)."""
        values: dict[str, Any] = {
            "provenance": provenance,
            "confidence": confidence,
            "key": key,
            "episode_id": episode_id,
            "keywords": keywords,
            "sensitive": sensitive,
            "valid_from": valid_from,
            "expected_end": expected_end,
            "domain_id": domain_id,
            "said_at": said_at,
        }
        try:
            return self._add_fact(text, category, **values)
        except _SameDay as same:
            # A second transaction: another process may change the slot in between, which
            # ends in a clean refusal ("not live", "already holds"), never in damage.
            fact = self.correct_fact(
                same.holder_id,
                provenance=provenance,
                reason="a new value the same day",
                text=text,
                category=category,
                keywords=keywords,
                # never clears a sensitive holder's flag: the safe side, and `correct` would
                # refuse clearing it without the user's statement
                sensitive=sensitive if sensitive else KEEP,
                confidence=confidence,
                expected_end=expected_end,
            )
            return Added(fact, None, corrected=self.fact(same.holder_id))

    def _add_fact(
        self,
        text: str,
        category: Category,
        *,
        provenance: Provenance,
        confidence: float,
        key: str | None,
        episode_id: int | None,
        keywords: str | None,
        sensitive: bool,
        valid_from: date | None,
        expected_end: date | None,
        domain_id: int | None,
        said_at: datetime | None = None,
    ) -> Added:
        _check_domain(category, key, domain_id)
        if provenance.outside:
            _check_outside_fact(key, sensitive, valid_from)
        ended_id = None
        valid_to: date | None = None
        with self._write() as now:
            findings = _scanned(provenance, text=text, keywords=keywords)
            if episode_id is not None:
                self._require_live_episode(episode_id)
            if domain_id is not None:
                self._require_live_domain(domain_id)
            if key is not None:
                findings += self._key_findings(key, category, episode_id)
            _refuse(findings)
            _check_period(valid_from, None, expected_end)
            holder = self._open_holder(key, episode_id, domain_id) if key is not None else None
            if holder is not None:
                if provenance.outside:
                    raise InvalidOperation(
                        f"f{holder.id} holds {key}; another caller can't replace it, "
                        "leave the key out"
                    )
                if provenance.source is Source.OBSERVED and self._on_users_word(holder.id):
                    # design chunk 9 rule 8, now in core (wave 2, A4.5): it ended the stated
                    # holder and stored a hidden 0.4 fact, so the user's value was lost
                    raise InvalidOperation(
                        f"f{holder.id} holds {key} on the user's own word; an observation "
                        "can't replace it"
                    )
                start = valid_from or local_date(now, self._zone)
                # A sensitive value's neighbour in the slot stays sensitive (owner, 2026-11-13,
                # A4.R7): only the user's own words unflag it, by a correction.
                sensitive = sensitive or holder.sensitive
                if said_at is not None and said_at < self._said_from(holder):
                    # Said before the holder was (wave 2, A4.R6; second re-hunt C.R2.1-3): it
                    # goes to history if that time is free, else it is outdated.
                    valid_to, shortened = self._free_until(holder, start, said_at)
                    valid_from = start
                    if shortened is not None:  # an older past value ends where this starts
                        self._set("facts", shortened, valid_to=start)
                        ended_id = shortened
                else:
                    if holder.period.valid_from == start:
                        raise _SameDay(holder.id)  # nothing written yet: corrected below
                    if holder.period.valid_from is not None and holder.period.valid_from > start:
                        raise InvalidOperation(
                            f"f{holder.id} holds {key} from {holder.period.valid_from}, not "
                            f"before {start}; correct it instead"
                        )
                    valid_from = start
                    # The holder closes before the new fact takes the slot (partial unique
                    # index).
                    self._set("facts", holder.id, valid_to=start)
                    ended_id = holder.id
            row = {
                "text": text,
                "category": category,
                "key": key,
                "episode_id": episode_id,
                "keywords": keywords,
                "sensitive": sensitive,
                "confidence": confidence,
                "valid_from": valid_from,
                "valid_to": valid_to,
                "expected_end": expected_end,
                "domain_id": domain_id,
            }
            fact_id = self._insert("facts", row, now)
            self._event(RecordKind.FACT, fact_id, EventAction.CREATED, provenance, now)
            if ended_id is not None:
                reason = f"replaced by {display_id(RecordKind.FACT, fact_id)}"
                self._event(RecordKind.FACT, ended_id, EventAction.ENDED, provenance, now, reason)
        return Added(self.fact(fact_id), self.fact(ended_id) if ended_id is not None else None)

    def end(
        self,
        kind: RecordKind,
        record_id: int,
        *,
        provenance: Provenance,
        at: date | None = None,
        reason: str | None = None,
    ) -> None:
        """Set `valid_to` (exclusive) to `at`, default today: the world changed."""
        with self._write() as now:
            _refuse(_scanned(provenance, reason=reason))
            period = self._live(kind, record_id).period
            if kind is RecordKind.FACT:
                self._guard_users_word(record_id, provenance, "end")
            at = at or local_date(now, self._zone)
            ref = display_id(kind, record_id)
            if period.valid_to is not None:
                raise InvalidOperation(f"{ref} already ended {period.valid_to}")
            if period.valid_from is not None and at <= period.valid_from:
                raise InvalidOperation(
                    f"{ref} starts {period.valid_from}, so it can't end {at}; "
                    "correct or retract it instead"
                )
            self._set(_TABLE[kind], record_id, valid_to=at)
            self._event(kind, record_id, EventAction.ENDED, provenance, now, reason)

    def correct_fact(
        self,
        fact_id: int,
        *,
        provenance: Provenance,
        reason: str,
        text: str | _Keep = KEEP,
        category: Category | _Keep = KEEP,
        key: str | _Keep | None = KEEP,
        episode_id: int | _Keep | None = KEEP,
        keywords: str | _Keep | None = KEEP,
        sensitive: bool | _Keep = KEEP,
        confidence: float | _Keep = KEEP,
        valid_from: date | _Keep | None = KEEP,
        valid_to: date | _Keep | None = KEEP,
        expected_end: date | _Keep | None = KEEP,
        domain_id: int | _Keep | None = KEEP,
    ) -> Fact:
        """Replace a wrong fact with a corrected copy; the old one points to it. A kept domain
        isn't checked again (it may have been merged since); a newly given one must be live.
        A `stated` correction without a confidence is a statement: at least the stated
        confidence, never lower than the old one (slice 6 fix 17a). Not from another caller:
        that keeps the old confidence, so it can't make a hidden fact visible."""
        changes = _given(
            text=text,
            category=category,
            key=key,
            episode_id=episode_id,
            keywords=keywords,
            sensitive=sensitive,
            confidence=confidence,
            valid_from=valid_from,
            valid_to=valid_to,
            expected_end=expected_end,
            domain_id=domain_id,
        )
        if set(changes) - _KEEPS_THE_VALUE:
            self._guard_users_word(fact_id, provenance, "change")
        is_statement = provenance.source is Source.STATED and not provenance.outside
        if changes and "confidence" not in changes and is_statement:
            old = self.fact(fact_id).confidence
            if old < CONFIDENCE[Source.STATED]:
                changes["confidence"] = CONFIDENCE[Source.STATED]
        return self.fact(self._correct(RecordKind.FACT, fact_id, changes, reason, provenance))

    def correct_episode(
        self,
        episode_id: int,
        *,
        provenance: Provenance,
        reason: str,
        kind: EpisodeKind | _Keep = KEEP,
        title: str | _Keep = KEEP,
        parent_id: int | _Keep | None = KEEP,
        path: str | _Keep | None = KEEP,
        sensitive: bool | _Keep = KEEP,
        valid_from: date | _Keep | None = KEEP,
        valid_to: date | _Keep | None = KEEP,
        expected_end: date | _Keep | None = KEEP,
        keywords: str | _Keep | None = KEEP,
    ) -> Episode:
        """Replace a wrong episode; its facts and children follow it when read."""
        changes = _given(
            kind=kind,
            title=title,
            keywords=keywords,
            parent_id=parent_id,
            path=path,
            sensitive=sensitive,
            valid_from=valid_from,
            valid_to=valid_to,
            expected_end=expected_end,
        )
        return self.episode(
            self._correct(RecordKind.EPISODE, episode_id, changes, reason, provenance)
        )

    def retract(
        self, kind: RecordKind, record_id: int, *, provenance: Provenance, reason: str
    ) -> None:
        """Mark a record as never true."""
        with self._write() as now:
            _require_reason(reason)
            _refuse(_scanned(provenance, reason=reason))
            self._live(kind, record_id)
            if kind is RecordKind.FACT:
                self._guard_users_word(record_id, provenance, "retract")
            self._set(_TABLE[kind], record_id, record_status=RecordStatus.RETRACTED)
            self._event(kind, record_id, EventAction.RETRACTED, provenance, now, reason)

    def confirm(
        self,
        kind: RecordKind,
        record_id: int,
        *,
        provenance: Provenance,
        expected_end: date | None = None,
        counts_as: Source | None = None,
    ) -> None:
        """Record that the user confirmed it, or that it was seen again; optionally move its
        soft end. A fact's confidence rises, never falls (design chunk 4): `confirmed` → 1.0,
        `stated` → 0.9, `observed` → 0.4 + 0.2 per further session that created or confirmed
        it (capped at 0.8; the same session or none adds nothing). A raise is logged as the
        event's reason (`raise_reason`). `counts_as` overrides the source the raise is judged
        by (default: the provenance's), while the event keeps the provenance's source. Only
        the user's side confirms: another caller is refused, and a sighting doesn't raise a
        fact another caller wrote.

        The user's explicit confirm (provenance source `confirmed`, whatever `counts_as` says:
        `fix confirm`, the consolidator's `confirm`) without a new date of a fact or episode
        that is overdue (`expected_end` before today, not ended) clears `expected_end`, so it
        is current again, not `check?` forever; the event's reason says so (wave 2, A6.10;
        owner, 2026-11-12). A repeat sighting (`stated`, `observed`) keeps the date."""
        if provenance.outside:
            raise InvalidOperation("another caller can't confirm: only the user's own chat can")
        with self._write() as now:
            _refuse(_scanned(provenance))
            record = self._live(kind, record_id)
            period = record.period
            if expected_end is not None:
                if kind is RecordKind.PERSON:
                    raise InvalidOperation("people have no expected end; they end with the episode")
                if period.valid_from is not None and expected_end < period.valid_from:
                    raise InvalidOperation(
                        f"expected end {expected_end} is before the start {period.valid_from}"
                    )
                self._set(_TABLE[kind], record_id, expected_end=expected_end)
            notes = []
            if (
                expected_end is None
                and provenance.source is Source.CONFIRMED
                and kind is not RecordKind.PERSON
                and period.valid_to is None
                and period.expected_end is not None
                and period.expected_end < self.today()
            ):
                self._set(_TABLE[kind], record_id, expected_end=None)
                notes.append(EXPECTED_END_CLEARED)
            if isinstance(record, Fact):
                target = self._sighting(record_id, provenance, counts_as or provenance.source)
                if target > record.confidence:
                    self._set("facts", record_id, confidence=target)
                    notes.insert(0, raise_reason(record.confidence, target))
            reason = "; ".join(notes) or None
            self._event(kind, record_id, EventAction.CONFIRMED, provenance, now, reason)

    def restore_confidence(
        self, fact_id: int, confidence: float, *, provenance: Provenance, reason: str
    ) -> None:
        """Set a fact's confidence back after its raise is undone: only a run revert uses this.
        Logged as `restored` with the reason."""
        with self._write() as now:
            _require_reason(reason)
            fact = self._live(RecordKind.FACT, fact_id)
            if not 0.0 <= confidence <= 1.0:
                raise InvalidOperation(f"confidence {confidence} is outside 0..1")
            if fact.record_status is not RecordStatus.CURRENT:
                raise InvalidOperation(f"f{fact_id} is {fact.record_status}")
            self._set("facts", fact_id, confidence=confidence)
            self._event(RecordKind.FACT, fact_id, EventAction.RESTORED, provenance, now, reason)

    def _sighting(self, fact_id: int, provenance: Provenance, source: Source) -> float:
        """The confidence this confirmation stands for (the caller keeps the higher one)."""
        if source is not Source.OBSERVED:
            return CONFIDENCE[source]
        created = self._conn.execute(
            "SELECT caller FROM record_events WHERE fact_id = ? AND action = 'created' "
            "ORDER BY id LIMIT 1",
            (fact_id,),
        ).fetchone()
        if created is not None and _is_outside(created["caller"]):
            return 0.0  # hidden until the user confirms: seeing it again isn't that
        # a reverted run's events are no sightings (wave 2, A1.7: they still counted)
        rows = self._conn.execute(
            "SELECT DISTINCT session_id FROM record_events WHERE fact_id = ? "
            "AND action IN ('created', 'confirmed') AND session_id IS NOT NULL "
            "AND (run_id IS NULL OR run_id NOT IN "
            "(SELECT id FROM consolidation_runs WHERE status = 'reverted'))",
            (fact_id,),
        )
        sessions = {r["session_id"] for r in rows}
        if provenance.session_id is not None:
            sessions.add(provenance.session_id)
        steps = max(len(sessions) - 1, 0)
        observed = CONFIDENCE[Source.OBSERVED]
        # Rounded, so a 0.6 threshold holds (0.4 + 0.2 is 0.6000000000000001).
        return round(min(observed + SIGHTING_STEP * steps, OBSERVED_CAP), 2)

    def reopen(
        self, kind: RecordKind, record_id: int, *, provenance: Provenance, reason: str
    ) -> None:
        """Clear an end (`valid_to`): only a run revert uses this (chunk 9). A key slot
        someone else holds by now, in any version of the episode, is refused before anything
        is written (wave 2, A1.4: the index compares raw episode ids)."""
        with self._write() as now:
            _require_reason(reason)
            if self._live(kind, record_id).period.valid_to is None:
                raise InvalidOperation(f"{display_id(kind, record_id)} is not ended")
            if kind is RecordKind.FACT:
                self._refuse_taken_slot(record_id)
            self._set(_TABLE[kind], record_id, valid_to=None)
            self._event(kind, record_id, EventAction.REOPENED, provenance, now, reason)

    def restore(
        self, kind: RecordKind, record_id: int, *, provenance: Provenance, reason: str
    ) -> None:
        """Make a corrected or retracted record current again: only a run revert uses this.
        A corrected record's successor chain must no longer end in a current record. A record
        that corrected another (`corrects`, facts and episodes) comes back only while that one
        is not current and still names it (or nothing): once the old record was restored, or
        corrected to something else, both would be live (error review 8.1). A record under a
        retracted episode can be restored; reads keep hiding it."""
        with self._write() as now:
            _require_reason(reason)
            record = self._record(kind, record_id)
            ref = display_id(kind, record_id)
            if record.record_status is RecordStatus.CURRENT:
                raise InvalidOperation(f"{ref} is current")
            successor = record.corrected_by
            seen = {record_id}
            while successor is not None:
                if successor in seen:
                    raise StorageError(f"broken correction chain at {ref}")
                seen.add(successor)
                later = self._record(kind, successor)
                if later.record_status is RecordStatus.CURRENT:
                    raise InvalidOperation(
                        f"{display_id(kind, successor)} still replaces {ref}; retract it first"
                    )
                successor = later.corrected_by
            if kind is not RecordKind.PERSON:
                self._refuse_restored_predecessor(kind, record_id)
            if kind is RecordKind.FACT and record.period.valid_to is None:
                self._refuse_taken_slot(record_id)  # an ended one takes no slot (A1.4)
            self._set(
                _TABLE[kind], record_id, record_status=RecordStatus.CURRENT, corrected_by=None
            )
            self._event(kind, record_id, EventAction.RESTORED, provenance, now, reason)

    def _refuse_taken_slot(self, fact_id: int) -> None:
        """A keyed fact about to hold its slot again (reopen, restore): another open holder
        in the episode's lineage and the same domain refuses it."""
        fact = self.fact(fact_id)
        if fact.key is None:
            return
        holder = self._open_holder(fact.key, fact.episode_id, fact.domain_id)
        if holder is not None and holder.id != fact_id:
            raise InvalidOperation(f"f{holder.id} already holds {fact.key}")

    def _refuse_restored_predecessor(self, kind: RecordKind, record_id: int) -> None:
        corrects = self._row(_TABLE[kind], record_id)["corrects"]
        if corrects is None:
            return
        before = self._record(kind, corrects)
        if before.record_status is RecordStatus.CURRENT or before.corrected_by not in (
            None,
            record_id,
        ):
            old, ref = display_id(kind, corrects), display_id(kind, record_id)
            raise InvalidOperation(
                f"{old} came back in place of {ref} (or was corrected since); "
                f"correct {old} again instead"
            )

    # --- reads ---

    def fact(self, fact_id: int) -> Fact:
        return _fact(self._row("facts", fact_id))

    def episode(self, episode_id: int) -> Episode:
        return self._episodes([self._row("episodes", episode_id)])[0]

    def person(self, person_id: int) -> Person:
        return _person(self._row("people", person_id))

    def add_person(
        self,
        name: str,
        role: str,
        *,
        episode_id: int,
        provenance: Provenance,
        valid_from: date | None = None,
    ) -> Person:
        """Another person as a name and a role in one of the user's episodes, nothing else."""
        name, role = normalise_person_text(name), normalise_person_text(role)
        with self._write() as now:
            _refuse(check_person(name, role) + _scanned(provenance))
            self._require_live_episode(episode_id)
            row = {"name": name, "role": role, "episode_id": episode_id, "valid_from": valid_from}
            person_id = self._insert("people", row, now)
            self._event(RecordKind.PERSON, person_id, EventAction.CREATED, provenance, now)
        return self.person(person_id)

    def people(
        self,
        on: date | None = None,
        states: frozenset[State] = LIVE,
        *,
        include_sensitive: bool = False,
    ) -> list[tuple[Person, State]]:
        """Current-status people in `states`, ordered by id. A person ends with the episode;
        people in a retracted episode are hidden, and so are people in a sensitive episode
        unless asked: the episode alone can reveal a special category (a church group)."""
        today = on or self.today()
        episode_state = self._episode_states(today)
        hidden: dict[int, bool] = {}
        result = []
        rows = self._conn.execute(
            "SELECT * FROM people WHERE record_status = 'current' ORDER BY id"
        )
        for row in rows:
            person = _person(row)
            within = episode_state(person.episode_id)
            if within is None:
                continue
            if person.episode_id not in hidden:
                chain = self.episode_context(person.episode_id)
                hidden[person.episode_id] = any(e.sensitive for e in chain)
            if not include_sensitive and hidden[person.episode_id]:
                continue
            state = state_of(person.period, today, within)
            if state in states:
                result.append((person, state))
        return result

    def facts(
        self, on: date | None = None, states: frozenset[State] = LIVE
    ) -> list[tuple[Fact, State]]:
        """Current-status facts in `states` on date `on` (default today), ordered by id."""
        today = on or self.today()
        episode_state = self._episode_states(today)
        result = []
        rows = self._conn.execute("SELECT * FROM facts WHERE record_status = 'current' ORDER BY id")
        for row in rows:
            fact = _fact(row)
            within = None
            if fact.episode_id is not None:
                within = episode_state(fact.episode_id)
                if within is None:  # its episode was retracted: never true
                    continue
            state = state_of(fact.period, today, within)
            if state in states:
                result.append((fact, state))
        return result

    def episodes(
        self, on: date | None = None, states: frozenset[State] = LIVE
    ) -> list[tuple[Episode, State]]:
        """Current-status episodes in `states` on date `on` (default today), ordered by id."""
        episode_state = self._episode_states(on or self.today())
        result = []
        rows = self._conn.execute(
            "SELECT * FROM episodes WHERE record_status = 'current' ORDER BY id"
        )
        for episode in self._episodes(rows):
            state = episode_state(episode.id)
            if state is not None and state in states:
                result.append((episode, state))
        return result

    # Every row, whatever its status, by id (the export's history; callers apply the
    # sensitivity rule).
    def fact_versions(self) -> list[Fact]:
        return [_fact(r) for r in self._conn.execute("SELECT * FROM facts ORDER BY id")]

    def episode_versions(self) -> list[Episode]:
        return self._episodes(self._conn.execute("SELECT * FROM episodes ORDER BY id"))

    def _episodes(self, rows: Iterable[sqlite3.Row]) -> list[Episode]:
        """With the folders that were added to any version of the project."""
        found = [_episode(row) for row in rows]
        if not any(e.kind is EpisodeKind.PROJECT for e in found):
            return found
        added = self._conn.execute(
            "SELECT episode_id, path FROM project_folders WHERE ended_at IS NULL ORDER BY id"
        ).fetchall()
        if not added:
            return found
        successors, also = self._successors(), dict[int, list[str]]()
        for row in added:
            also.setdefault(self._resolve(row["episode_id"], successors), []).append(row["path"])

        def complete(e: Episode) -> Episode:
            if e.kind is not EpisodeKind.PROJECT:
                return e
            more: list[str] = []
            for path in also.get(self._resolve(e.id, successors), ()):
                if not any(same_folder(path, known) for known in (e.path, *more) if known):
                    more.append(path)
            return replace(e, also=tuple(more))

        return [complete(e) for e in found]

    def folder_versions(self) -> list[tuple[int, str]]:
        """Every folder ever added to a project, with the version it was added to."""
        rows = self._conn.execute("SELECT episode_id, path FROM project_folders")
        return [(row["episode_id"], row["path"]) for row in rows]

    def places(self) -> Places:
        """Where else each folder is, on the PCs that send here."""
        return places(self._conn)

    def add_folder(self, episode_id: int, folder: str, *, provenance: Provenance) -> None:
        """A further folder of a project. It counts for the whole correction chain."""
        with self._write() as now:
            self._live(RecordKind.EPISODE, episode_id)
            _refuse(_scanned(provenance, path=folder))
            self._conn.execute(
                "INSERT INTO project_folders (episode_id, path, added_at) VALUES (?, ?, ?)",
                (episode_id, folder, format_instant(now)),
            )

    def end_folder(self, episode_id: int, folder: str) -> int:
        """Take an added folder away; how many rows had it. They stay, ended."""
        with self._write() as now:
            self._live(RecordKind.EPISODE, episode_id)
            lineage = set(self._lineage(episode_id))
            rows = self._conn.execute(
                "SELECT id, episode_id, path FROM project_folders WHERE ended_at IS NULL"
            ).fetchall()
            ids = [
                row["id"]
                for row in rows
                if row["episode_id"] in lineage and same_folder(row["path"], folder)
            ]
            for row_id in ids:
                self._conn.execute(
                    "UPDATE project_folders SET ended_at = ? WHERE id = ?",
                    (format_instant(now), row_id),
                )
        return len(ids)

    def person_versions(self) -> list[Person]:
        return [_person(r) for r in self._conn.execute("SELECT * FROM people ORDER BY id")]

    def is_sensitive(self, fact: Fact) -> bool:
        """Flagged itself, or inside a sensitive episode (its live chain)."""
        if fact.sensitive:
            return True
        return fact.episode_id is not None and any(
            e.sensitive for e in self.episode_context(fact.episode_id)
        )

    def episode_context(self, episode_id: int) -> list[Episode]:
        """The live version of an episode, then its live ancestors up to the root."""
        successors = self._successors()
        chain: list[Episode] = []
        current: int | None = episode_id
        while current is not None:
            episode = self.episode(self._resolve(current, successors))
            if any(e.id == episode.id for e in chain):
                raise StorageError(f"episode parents form a loop at e{episode.id}")
            chain.append(episode)
            current = episode.parent_id
        return chain

    def last_touched(self, fact_ids: list[int]) -> dict[int, datetime]:
        """When each fact was last created or confirmed (for ordering by recency)."""
        if not fact_ids:
            return {}
        marks = ", ".join("?" * len(fact_ids))
        rows = self._conn.execute(
            f"SELECT f.id, coalesce(max(e.recorded_at), f.recorded_at) AS touched FROM facts f "
            f"LEFT JOIN record_events e ON e.fact_id = f.id AND e.action IN "
            f"('created', 'confirmed') WHERE f.id IN ({marks}) GROUP BY f.id",
            fact_ids,
        )
        return {r["id"]: parse_instant(r["touched"]) for r in rows}

    def events(self, kind: RecordKind, record_id: int) -> list[Event]:
        """The record's history, oldest first (insertion order)."""
        if kind not in _TABLE:
            raise InvalidOperation(f"{kind} records have no history here")
        self._row(_TABLE[kind], record_id)
        rows = self._conn.execute(
            f"SELECT * FROM record_events WHERE {_EVENT_COLUMN[kind]} = ? ORDER BY id",
            (record_id,),
        )
        return [
            Event(
                id=r["id"],
                action=EventAction(r["action"]),
                source=Source(r["source"]),
                session_id=r["session_id"],
                excerpt=r["excerpt"],
                reason=r["reason"],
                recorded_at=parse_instant(r["recorded_at"]),
            )
            for r in rows
        ]

    # --- helpers ---

    @contextmanager
    def _write(self) -> Iterator[datetime]:
        """One immediate transaction (or a savepoint in the caller's, with `savepoints=True`);
        database rule violations become InvalidOperation."""
        now = self._clock.now()
        try:
            with savepoint(self._conn) if self._savepoints else transaction(self._conn):
                yield now
        except sqlite3.IntegrityError as exc:
            raise InvalidOperation(f"refused by the database: {exc}") from exc

    def _correct(
        self,
        kind: RecordKind,
        record_id: int,
        changes: dict[str, Any],
        reason: str,
        provenance: Provenance,
    ) -> int:
        table = _TABLE[kind]
        with self._write() as now:
            _require_reason(reason)
            if not changes:
                raise InvalidOperation("a correction must change something")
            self._live(kind, record_id)
            for link in ("episode_id", "parent_id"):
                if changes.get(link) is not None:
                    self._require_live_episode(changes[link])
            if changes.get("parent_id") is not None:
                self._refuse_parent_loop(record_id, changes["parent_id"])
            old = self._row(table, record_id)
            if old["sensitive"] and changes.get("sensitive") is False:
                _require_stated(provenance, "clearing sensitive")
            row: dict[str, Any] = {column: old[column] for column in _COPIED[kind]} | changes
            if kind is RecordKind.FACT:
                _check_domain(row["category"], row["key"], row["domain_id"])
                if changes.get("domain_id") is not None:
                    self._require_live_domain(changes["domain_id"])
            findings = _scanned(
                provenance,
                reason=reason,
                **{c: changes[c] for c in ("text", "keywords", "title", "path") if c in changes},
            )
            if kind is RecordKind.FACT and row["key"] is not None and changes.keys() & _SCOPED:
                findings += self._key_findings(row["key"], row["category"], row["episode_id"])
            if kind is RecordKind.EPISODE and "kind" in changes:
                findings += self._episode_key_findings(record_id, str(changes["kind"]))
            _refuse(findings)
            _check_period(*(_as_date(row[c]) for c in ("valid_from", "valid_to", "expected_end")))
            # The old fact still holds its key slot until it is marked corrected.
            key = row.pop("key", None)
            if key is not None and row["valid_to"] is None:
                holder = self._open_holder(key, row["episode_id"], row["domain_id"])
                if holder is not None and holder.id != record_id:
                    raise InvalidOperation(f"f{holder.id} already holds {key}")
            new_id = self._insert(table, row | {"corrects": record_id}, now)
            self._set(table, record_id, record_status=RecordStatus.CORRECTED, corrected_by=new_id)
            if key is not None:
                try:
                    self._set(table, new_id, key=key)
                except sqlite3.IntegrityError as exc:
                    raise InvalidOperation(f"another open fact already holds {key}") from exc
            self._event(kind, record_id, EventAction.CORRECTED, provenance, now, reason)
            self._event(kind, new_id, EventAction.CREATED, provenance, now)
        return new_id

    def _key_findings(self, key: str, category: str, episode_id: int | None) -> list[Finding]:
        kind = None
        if episode_id is not None:
            kind = self.episode(self._resolve(episode_id, self._successors())).kind
        return check_key(key, key_scope(str(category), kind))

    def _episode_key_findings(self, episode_id: int, new_kind: str) -> list[Finding]:
        """Keys of the episode's live facts must still fit after its kind changes."""
        lineage = self._lineage(episode_id)
        rows = self._conn.execute(
            f"SELECT key, category FROM facts WHERE key IS NOT NULL "
            f"AND record_status = 'current' AND episode_id IN ({', '.join('?' * len(lineage))})",
            lineage,
        )
        return [f for r in rows for f in check_key(r["key"], key_scope(r["category"], new_kind))]

    def _episode_states(self, today: date) -> Callable[[int], State | None]:
        """State per episode id, following corrections; None = retracted, so never true."""
        rows = {r["id"]: _episode(r) for r in self._conn.execute("SELECT * FROM episodes")}
        memo: dict[int, State | None] = {}

        def resolve(episode_id: int) -> Episode:
            episode, seen = rows[episode_id], set()
            while episode.record_status is RecordStatus.CORRECTED:
                if episode.id in seen or episode.corrected_by is None:
                    raise StorageError(f"broken correction chain at e{episode.id}")
                seen.add(episode.id)
                episode = rows[episode.corrected_by]
            return episode

        def state(episode_id: int, depth: int = 0) -> State | None:
            if depth > len(rows):
                raise StorageError(f"episode parents form a loop at e{episode_id}")
            if episode_id not in memo:
                episode = resolve(episode_id)
                result = None
                if episode.record_status is RecordStatus.CURRENT:
                    within = None
                    if episode.parent_id is not None:
                        within = state(episode.parent_id, depth + 1)
                    if episode.parent_id is None or within is not None:
                        result = state_of(episode.period, today, within)
                memo[episode_id] = result
            return memo[episode_id]

        return state

    def _guard_users_word(self, fact_id: int, provenance: Provenance, what: str) -> None:
        """Design chunk 9 rule 8 (wave 2, A4.5, A4.R3): an observation never changes, ends or
        retracts a keyed value the user stated or confirmed; after an observed end the key was
        free for an observed value, and an observed correction took it at the old confidence."""
        if provenance.source is not Source.OBSERVED:
            return
        key = self._row("facts", fact_id)["key"]
        if key is not None and self._on_users_word(fact_id):
            raise InvalidOperation(
                f"f{fact_id} holds {key} on the user's own word; an observation can't {what} it"
            )

    def _said_from(self, fact: Fact) -> datetime:
        """When the fact was said, at the earliest. A consolidated one (its `created` event has
        a run): the start of its session, a lower bound only, which is safe because a
        consolidated keyed value carries a `valid_from` and a later-starting holder refuses.
        Any other (`remember`, `fix`, written live): when it was stored, since the session's
        start could be days earlier (review of C.R2.1: an older line then ended it)."""
        row = self._conn.execute(
            "SELECT e.run_id, s.started_at FROM record_events e "
            "LEFT JOIN sessions s ON s.id = e.session_id "
            "WHERE e.fact_id = ? AND e.action = 'created' ORDER BY e.id LIMIT 1",
            (fact.id,),
        ).fetchone()
        if row is not None and row[0] is not None and row[1] is not None:
            return parse_instant(row[1])
        return fact.recorded_at

    def _free_until(self, holder: Fact, start: date, said_at: datetime) -> tuple[date, int | None]:
        """For a value said before the slot's holder: the day its history period ends (the
        next live value's start), and the past value it shortens, if any. A past value that
        covers `start` but was said before this one ends at `start`, as a key ends its holder
        (third re-hunt, R3.1: a backlog of older sessions kept only the oldest). Refused when
        the time is taken by a newer statement: the holder or a value said later covers
        `start`, or the period would be empty (second re-hunt, C.R2.3: an upcoming holder
        left two current values). A holder without a start begins the day it was said."""
        since = holder.period.valid_from or self.local_day(self._said_from(holder))
        ends = [since]
        shortened = None
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE record_status = 'current' AND key = ? "
            "AND episode_id IS ? AND domain_id IS ? AND id != ?",
            (holder.key, holder.episode_id, holder.domain_id, holder.id),
        ).fetchall()
        for row in rows:
            other = _fact(row)
            begins, stops = other.period.valid_from, other.period.valid_to
            if (begins is None or begins <= start) and (stops is None or stops > start):
                if (
                    begins is not None
                    and begins < start
                    and stops is not None
                    and self._said_from(other) <= said_at
                ):
                    shortened = other.id  # it ends where this one starts
                    ends.append(stops)
                else:
                    ends.append(start)  # taken by a newer statement: refused below
            elif begins is not None and begins > start:
                ends.append(begins)
        end = min(ends)
        if end <= start:
            raise InvalidOperation(
                f"f{holder.id} holds {holder.key} with a newer statement for that time"
            )
        return end, shortened

    def _on_users_word(self, fact_id: int) -> bool:
        """Whether the user stated or confirmed this fact or a version it corrects: a creation
        or a confirmation with a stated or confirmed source anywhere in its `corrects` chain
        (an observed correction, e.g. moving it into an episode, keeps the user's word)."""
        row = self._conn.execute(
            "WITH RECURSIVE chain(id) AS (SELECT ? UNION "
            "SELECT f.corrects FROM facts f JOIN chain c ON f.id = c.id "
            "WHERE f.corrects IS NOT NULL) "
            "SELECT 1 FROM record_events e JOIN chain c ON e.fact_id = c.id "
            "WHERE e.action IN ('created', 'confirmed') AND e.source IN ('stated', 'confirmed') "
            "LIMIT 1",
            (fact_id,),
        ).fetchone()
        return row is not None

    def _open_holder(self, key: str, episode_id: int | None, domain_id: int | None) -> Fact | None:
        """The open current fact for `key` in the episode (including its corrected versions)
        and in the domain (exactly; None = global)."""
        if episode_id is None:
            args: list[object]
            scope, args = "episode_id IS NULL", [key]
        else:
            lineage = self._lineage(episode_id)
            scope = f"episode_id IN ({', '.join('?' * len(lineage))})"
            args = [key, *lineage]
        row = self._conn.execute(
            f"SELECT * FROM facts WHERE key = ? AND {scope} AND domain_id IS ? "
            "AND record_status = 'current' AND valid_to IS NULL",
            [*args, domain_id],
        ).fetchone()
        return _fact(row) if row is not None else None

    def _successors(self) -> dict[int, int | None]:
        rows = self._conn.execute("SELECT id, corrected_by FROM episodes")
        return {r["id"]: r["corrected_by"] for r in rows}

    def _resolve(self, episode_id: int, successors: dict[int, int | None]) -> int:
        """The live end of an episode's correction chain."""
        seen = set()
        current: int | None = episode_id
        while current is not None and successors.get(current) is not None:
            if current in seen:
                raise StorageError(f"broken correction chain at e{episode_id}")
            seen.add(current)
            current = successors[current]
        assert current is not None
        return current

    def _lineage(self, episode_id: int) -> list[int]:
        """Every id of the same episode: the live record and all versions it corrected."""
        successors = self._successors()
        live = self._resolve(episode_id, successors)
        return sorted(e for e in successors if self._resolve(e, successors) == live)

    def _refuse_parent_loop(self, episode_id: int, parent_id: int) -> None:
        successors = self._successors()
        parents = {
            r["id"]: r["parent_id"]
            for r in self._conn.execute("SELECT id, parent_id FROM episodes")
        }
        current: int | None = self._resolve(parent_id, successors)
        steps = 0
        while current is not None:
            if current == episode_id or steps > len(parents):
                raise InvalidOperation(f"e{parent_id} as parent of e{episode_id} makes a loop")
            parent = parents.get(current)
            current = self._resolve(parent, successors) if parent is not None else None
            steps += 1

    def _record(self, kind: RecordKind, record_id: int) -> Fact | Episode | Person:
        if kind not in _TABLE:
            raise InvalidOperation(f"{kind} records can't be changed here")
        if kind is RecordKind.FACT:
            return self.fact(record_id)
        if kind is RecordKind.EPISODE:
            return self.episode(record_id)
        return self.person(record_id)

    def _live(self, kind: RecordKind, record_id: int) -> Fact | Episode | Person:
        """The record if it exists and is neither corrected nor retracted."""
        record = self._record(kind, record_id)
        if record.record_status is not RecordStatus.CURRENT:
            raise InvalidOperation(f"{display_id(kind, record_id)} is {record.record_status}")
        return record

    def _require_live_domain(self, domain_id: int) -> None:
        """Domains belong to `Knowledge`; one read here keeps memory.py free of it."""
        row = self._conn.execute(
            "SELECT record_status FROM domains WHERE id = ?", (domain_id,)
        ).fetchone()
        if row is None:
            raise InvalidOperation(f"no domain {domain_id}")
        if row["record_status"] != RecordStatus.CURRENT:
            raise InvalidOperation(f"domain {domain_id} is {row['record_status']}")

    def _require_live_episode(self, episode_id: int) -> None:
        try:
            self._live(RecordKind.EPISODE, episode_id)
        except RecordNotFound as exc:
            raise InvalidOperation(f"no episode e{episode_id}") from exc

    def _row(self, table: str, record_id: int) -> sqlite3.Row:
        row: sqlite3.Row | None = self._conn.execute(
            f"SELECT * FROM {table} WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise RecordNotFound(f"no {table} record with id {record_id}")
        return row

    def _insert(self, table: str, row: dict[str, Any], now: datetime) -> int:
        values = {"uuid": new_uuid(), **row, "recorded_at": format_instant(now)}
        columns, marks = ", ".join(values), ", ".join("?" * len(values))
        cur = self._conn.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({marks})",
            [_stored(v) for v in values.values()],
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def _set(self, table: str, record_id: int, **values: Any) -> None:
        assignments = ", ".join(f"{column} = ?" for column in values)
        self._conn.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ?",
            [*(_stored(v) for v in values.values()), record_id],
        )

    def _event(
        self,
        kind: RecordKind,
        record_id: int,
        action: EventAction,
        provenance: Provenance,
        now: datetime,
        reason: str | None = None,
    ) -> None:
        self._conn.execute(
            f"INSERT INTO record_events (uuid, {_EVENT_COLUMN[kind]}, action, session_id, "
            "run_id, source, excerpt, reason, recorded_at, caller) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                new_uuid(),
                record_id,
                action,
                provenance.session_id,
                provenance.run_id,
                provenance.source,
                provenance.excerpt,
                reason,
                format_instant(now),
                provenance.caller,
            ),
        )


_SCOPED = {"key", "category", "episode_id"}
EXPECTED_END_CLEARED = "expected end cleared"  # wave 2, A6.10
_RAISE = re.compile(rf"confidence (\S+) -> (\S+)(?:; {EXPECTED_END_CLEARED})?")
_MODE_KEY = "learning.mode"


def _scanned(provenance: Provenance, **fields: str | None) -> list[Finding]:
    """Content findings for the given fields plus the provenance excerpt."""
    values = dict(fields, excerpt=provenance.excerpt)
    return [f for name, v in values.items() if v is not None for f in scan(Field(name), v)]


def raise_reason(old: float, new: float) -> str:
    """The `confirmed` event's reason when a sighting raised the confidence. Load-bearing:
    revert reads it back with `parse_raise` to undo the raise (no column holds the old value)."""
    return f"confidence {old!r} -> {new!r}"


def parse_raise(reason: str | None) -> tuple[float, float] | None:
    """(old, new) from a `raise_reason` text; None for any other reason."""
    match = _RAISE.fullmatch(reason or "")
    if match is None:
        return None
    try:
        return float(match[1]), float(match[2])
    except ValueError:
        return None


def _check_domain(category: str, key: str | None, domain_id: int | None) -> None:
    """A domain only on learning facts, and never on `learning.mode` (per project or global)."""
    if domain_id is None:
        return
    if category != Category.LEARNING:
        raise InvalidOperation("only learning facts have a domain")
    if key == _MODE_KEY:
        raise InvalidOperation(f"{_MODE_KEY} has no domain: it is per project or global")


def _refuse(findings: list[Finding]) -> None:
    if findings:
        raise Refused(findings)


def _given(**fields: object) -> dict[str, Any]:
    return {name: value for name, value in fields.items() if value is not KEEP}


def _check_period(
    valid_from: date | None, valid_to: date | None, expected_end: date | None
) -> None:
    if valid_from is None:
        return
    if expected_end is not None and expected_end < valid_from:
        raise InvalidOperation(f"expected end {expected_end} is before the start {valid_from}")
    if valid_to is not None and valid_to <= valid_from:
        raise InvalidOperation(f"end {valid_to} is not after the start {valid_from}")


def _as_date(value: object) -> date | None:
    """A date column as read (text) or as given (date)."""
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _require_reason(reason: str) -> None:
    if not reason.strip():
        raise InvalidOperation("a reason is required")


def _require_stated(provenance: Provenance, what: str) -> None:
    """Only the user's own statement may lower a protection (a sensitive record leaving the
    protected set would be injected without the user asking)."""
    if provenance.source is not Source.STATED:
        raise InvalidOperation(f"{what} needs source stated, not {provenance.source}")


def _stored(value: object) -> object:
    """Python values as stored: dates as YYYY-MM-DD, bools as 0/1."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


def _date(text: str | None) -> date | None:
    return date.fromisoformat(text) if text is not None else None


def _period(row: sqlite3.Row) -> Period:
    return Period(_date(row["valid_from"]), _date(row["valid_to"]), _date(row["expected_end"]))


def _fact(row: sqlite3.Row) -> Fact:
    return Fact(
        id=row["id"],
        uuid=row["uuid"],
        text=row["text"],
        category=Category(row["category"]),
        key=row["key"],
        episode_id=row["episode_id"],
        keywords=row["keywords"],
        sensitive=bool(row["sensitive"]),
        confidence=row["confidence"],
        period=_period(row),
        record_status=RecordStatus(row["record_status"]),
        corrected_by=row["corrected_by"],
        recorded_at=parse_instant(row["recorded_at"]),
        domain_id=row["domain_id"],
    )


def _person(row: sqlite3.Row) -> Person:
    return Person(
        id=row["id"],
        uuid=row["uuid"],
        name=row["name"],
        role=row["role"],
        episode_id=row["episode_id"],
        period=Period(_date(row["valid_from"]), _date(row["valid_to"]), None),
        record_status=RecordStatus(row["record_status"]),
        corrected_by=row["corrected_by"],
        recorded_at=parse_instant(row["recorded_at"]),
    )


def _episode(row: sqlite3.Row) -> Episode:
    return Episode(
        id=row["id"],
        uuid=row["uuid"],
        kind=EpisodeKind(row["kind"]),
        parent_id=row["parent_id"],
        title=row["title"],
        path=row["path"],
        period=_period(row),
        sensitive=bool(row["sensitive"]),
        record_status=RecordStatus(row["record_status"]),
        corrected_by=row["corrected_by"],
        recorded_at=parse_instant(row["recorded_at"]),
        keywords=row["keywords"],
    )
