"""Undo a consolidation run with compensating events; put a session back in the queue
(design chunk 9, "Revert").

`revert(run)` is all or nothing, in one transaction:
- Only a `done` run (a failed run never wrote anything; a reverted one is done with).
- **Refused** when undoing would rewrite something that happened since, naming the ids:
  a record the run changed (other than by only confirming it) has a later event from anyone
  else (an event of a run reverted since, or that revert's own compensating event, doesn't
  count: wave 2, A1.R2); a record from outside the run hangs under an episode the run
  created; or a session of the run is `running` (claimed, even past its lease until `next`
  frees it) or was read further by a later run (revert that first). A session still going
  may be reverted (slice 6b, owner Q2).
  A key slot taken since then is refused by the database, and everything rolls back.
- **Pass 1:** every record the run created that is still current is retracted. **Pass 2:** the
  run's other events, newest first: `ended` → reopened, `corrected` / `retracted` → restored,
  `confirmed` → nothing, unless it raised a fact's confidence (`parse_raise`): then, if the fact
  is current and still at the raised value, the old value comes back (`restored`), going on
  past earlier raises of runs already reverted. A later raise or confirmation is kept.
  Pass 1 comes first so a key-slot holder can reopen once the new holder is gone. Revert
  events say `run rN reverted`, source `stated` (the user asked), and carry no `run_id`, so
  they are never mistaken for the run's own.
- **Knowledge records** (slice 4 cycle 8): pass 1 retracts the run's evidence and relations
  first (recomputing levels), then its concepts, then its domains, then facts, episodes and
  people. Pass 2 reopens a misconception the run resolved (clears `resolved_at`) and takes
  back the aliases and keywords the run added to a concept, those still there (a later run's
  stay; a name a later run also wanted but found held goes: a known limit). Any other
  knowledge event of a run (a merge, which no op makes yet) refuses the revert. Links that
  refuse: a live record from outside the run in a run-created episode or domain, or on a
  run-created concept (evidence, a relation end, a concept merged into it).
- Known limit: a `confirm` that moved an `expected_end`, or cleared an overdue one (wave 2,
  A6.10), keeps the new date or none (events don't store the old one); its raise is undone.
  The same holds for such a date moved by a later run reverted since: the earlier run's
  revert then keeps it.
- The run → `reverted` (`stats.reverted_at`); its sessions → `skipped`, `read_upto` rewound to
  where the run started reading and the summary cleared, so a `requeue` re-reads those lines.
  Such a session is **held**: it isn't reopened by later activity or a resume, and no end,
  sweep or checkpoint queues it (`Sessions`), so the undone lines never come back by
  themselves; new work in it also waits for the `requeue`. A going one stays going (the MCP
  link follows going).

`requeue(session)` puts a `skipped` or `failed` session back to `pending` with attempts reset,
if its transcript copy still exists; for a going session it is a checkpoint (`checkpoint_at`
= now, so `uncopied()` makes a fresh copy). `read_upto` is unchanged: revert is the only rewind.
`requeue_run(run)` does that for every skipped or failed session of the run, all or nothing.
The revert line counts the summaries it cleared (parts read from line 0).
"""

import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import tzinfo
from pathlib import Path

from memjoin.core.clock import Clock, format_instant
from memjoin.core.db import transaction
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge import Knowledge, parse_added
from memjoin.core.memory import (
    Memory,
    Provenance,
    RecordStatus,
    Source,
    parse_raise,
    raise_reason,
)
from memjoin.core.retention import past_retention
from memjoin.core.sessions import Session, session_from_row
from memjoin.core.transcripts import copy_path

SESSIONS_SHOWN = 5
_REVERT_REASON = re.compile(r"run r(\d+) reverted(?: · |$)")  # a revert's own events
IDS_SHOWN = 5
# A session (`s`) `requeue_run` takes back: the review offers the requeue only while a run has
# one (wave 2, A6.20).
REQUEUABLE = "s.status IN ('skipped', 'failed') AND s.forgotten_at IS NULL"
_COLUMNS = {
    "fact_id": RecordKind.FACT,
    "episode_id": RecordKind.EPISODE,
    "person_id": RecordKind.PERSON,
}
_COLUMN_OF = {kind: column for column, kind in _COLUMNS.items()}
# Every record column of `record_events` (0004), with its table. The memory kinds above go
# through `Memory`; the knowledge ones through `Knowledge`.
_TABLES = {
    "fact_id": "facts",
    "episode_id": "episodes",
    "person_id": "people",
    "domain_id": "domains",
    "concept_id": "concepts",
    "evidence_id": "concept_evidence",
    "relation_id": "concept_relations",
}
# Pass 1 order: what hangs on a record is retracted before it (evidence and relations, then
# concepts, then domains), so every recompute runs on the run's last state.
_RANK = {"evidence_id": 0, "relation_id": 0, "concept_id": 1, "domain_id": 2}
# (parent column, child table, child column, link column, child status): a child from outside
# the run in that status, linked to a parent the run created, refuses the revert.
_LINKS = (
    ("episode_id", "facts", "fact_id", "episode_id", "current"),
    ("episode_id", "people", "person_id", "episode_id", "current"),
    ("episode_id", "episodes", "episode_id", "parent_id", "current"),
    ("episode_id", "tasks", "task_id", "episode_id", "current"),  # wave 2, A1.3
    ("domain_id", "facts", "fact_id", "domain_id", "current"),
    ("domain_id", "concepts", "concept_id", "domain_id", "current"),
    ("concept_id", "concept_evidence", "evidence_id", "concept_id", "current"),
    ("concept_id", "concept_relations", "relation_id", "from_id", "current"),
    ("concept_id", "concept_relations", "relation_id", "to_id", "current"),
    ("concept_id", "concepts", "concept_id", "corrected_by", "corrected"),
)

Record = tuple[str, int]  # (record_events column, id)


@dataclass(frozen=True)
class Reverted:
    run_id: int
    retracted: int
    reopened: int
    restored: int
    sessions: list[int]
    summaries: int = 0  # session summaries cleared (parts read from line 0)
    going: tuple[int, ...] = ()  # every session of the run that is still going

    def render(self) -> str:
        counts = [
            f"{n} {what}"
            for n, what in (
                (self.retracted, "retracted"),
                (self.reopened, "reopened"),
                (self.restored, "restored"),
            )
            if n
        ]
        if self.summaries:
            noun = "summary" if self.summaries == 1 else "summaries"
            counts.append(f"{self.summaries} {noun} cleared")
        out = [f"reverted r{self.run_id}", ", ".join(counts) or "no records changed"]
        if self.sessions:
            ids = _session_ids(self.sessions)
            out.append(f"{ids} on hold until memjoin requeue r{self.run_id}")
        if set(self.going) == set(self.sessions) and self.going:
            out.append("still going")
        elif self.going:
            out.append(f"still going: {_session_ids(self.going)}")
        return " · ".join(out)


def _session_ids(ids: Sequence[int]) -> str:
    """`s1, s2` up to `SESSIONS_SHOWN`, then `+N`."""
    shown = ", ".join(f"s{i}" for i in ids[:SESSIONS_SHOWN])
    rest = len(ids) - SESSIONS_SHOWN
    return shown + (f" +{rest}" if rest > 0 else "")


@dataclass(frozen=True)
class Origin:
    """The done run that created a record, and the records it created that are still current."""

    run_id: int
    others: tuple[tuple[RecordKind, int], ...]

    def render(self, shown: int = IDS_SHOWN) -> str:
        """`from r7, which also saved f13, e3 +2`; `from r7` when nothing else is left."""
        if not self.others:
            return f"from r{self.run_id}"
        listed = ", ".join(display_id(kind, i) for kind, i in self.others[:shown])
        rest = len(self.others) - shown
        return f"from r{self.run_id}, which also saved {listed}" + (f" +{rest}" if rest > 0 else "")


def origin(conn: sqlite3.Connection, kind: RecordKind, record_id: int) -> Origin | None:
    """The `done` run whose `created` event made the record, if any (read-only).

    `others` are the records that run created that are still current, in creation order, minus
    the asked one: what the user may want to check, or undo with the run."""
    column = _COLUMN_OF.get(kind)
    if column is None:
        return None  # sessions, runs, tasks …: not records with a history
    row = conn.execute(
        "SELECT e.run_id FROM record_events e JOIN consolidation_runs r ON r.id = e.run_id "
        f"WHERE e.{column} = ? AND e.action = 'created' AND r.status = 'done'",
        (record_id,),
    ).fetchone()
    if row is None:
        return None
    run_id: int = row["run_id"]
    others: list[tuple[RecordKind, int]] = []
    for event in conn.execute(
        "SELECT * FROM record_events WHERE run_id = ? AND action = 'created' ORDER BY id",
        (run_id,),
    ):
        record = _record(event)
        if record[0] not in _COLUMNS or record == (column, record_id):
            continue  # knowledge records have no `fix` by id yet (slice 4 cycle 14)
        status = conn.execute(
            f"SELECT record_status FROM {_TABLES[record[0]]} WHERE id = ?", (record[1],)
        ).fetchone()[0]
        if status == "current":
            others.append((_COLUMNS[record[0]], record[1]))
    return Origin(run_id, tuple(others))


class Reverter:
    def __init__(
        self,
        conn: sqlite3.Connection,
        clock: Clock,
        transcripts: Path,
        zone: tzinfo | None = None,
    ) -> None:
        self._conn = conn
        self._clock = clock
        self._transcripts = transcripts
        self._zone = zone

    def revert(self, run_id: int) -> Reverted:
        """Undo every change of a `done` run; see the module doc."""
        memory = Memory(self._conn, self._clock, self._zone, savepoints=True)
        knowledge = Knowledge(self._conn, self._clock, savepoints=True)
        provenance = Provenance(Source.STATED)
        reason = f"run r{run_id} reverted"
        with transaction(self._conn):
            stats = self._done_run(run_id)
            parts = self._conn.execute(
                "SELECT * FROM run_sessions WHERE run_id = ? ORDER BY session_id, from_line",
                (run_id,),
            ).fetchall()
            events = self._conn.execute(
                "SELECT * FROM record_events WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
            created = {_record(e) for e in events if e["action"] == "created"}
            self._check_sessions(run_id, parts)
            self._check_later_changes(run_id, events)
            self._check_links(run_id, created)
            self._check_undoable(run_id, events, created)
            retracted = reopened = restored = 0
            # Ranked (see _RANK); within a rank any fixed order works.
            for record in sorted(sorted(created, reverse=True), key=lambda r: _RANK.get(r[0], 3)):
                if self._status(*record) == "current":
                    _retract(memory, knowledge, record, provenance, reason)
                    retracted += 1
            for event in reversed(events):
                column, record_id = _record(event)
                # Created by the run: retracted in pass 1, or corrected or ended in the run (a
                # later change of the list followed a correction, wave 2, A4.R1) with its
                # successor retracted.
                if (column, record_id) in created:
                    continue
                if column == "evidence_id":  # a resolve: _check_undoable allows nothing else
                    knowledge.reopen_misconception(record_id, reason, provenance=provenance)
                    reopened += 1
                    continue
                if column == "concept_id":  # names added: _check_undoable allows nothing else
                    if knowledge.remove_names(
                        record_id, event["reason"], provenance=provenance, reason=reason
                    ):
                        restored += 1
                    continue
                kind = _COLUMNS[column]
                if event["action"] == "ended":
                    memory.reopen(kind, record_id, provenance=provenance, reason=reason)
                    reopened += 1
                elif event["action"] in ("corrected", "retracted"):
                    memory.restore(kind, record_id, provenance=provenance, reason=reason)
                    restored += 1
                elif event["action"] == "confirmed" and kind is RecordKind.FACT:
                    restored += self._undo_raise(memory, event, provenance, reason)
            summaries = 0
            for part in parts:
                if part["from_line"] == 0:
                    summaries += self._conn.execute(
                        "SELECT summary IS NOT NULL FROM sessions WHERE id = ?",
                        (part["session_id"],),
                    ).fetchone()[0]
                # A part after line 0 follows a run that still stands: keep its summary.
                self._conn.execute(
                    "UPDATE sessions SET status = 'skipped', read_upto = ?, claimed_at = NULL, "
                    "summary = CASE WHEN ? = 0 THEN NULL ELSE summary END WHERE id = ?",
                    (part["from_line"], part["from_line"], part["session_id"]),
                )
            stats["reverted_at"] = format_instant(self._clock.now())
            self._conn.execute(
                "UPDATE consolidation_runs SET status = 'reverted', stats = ? WHERE id = ?",
                (json.dumps(stats), run_id),
            )
        sessions = sorted({p["session_id"] for p in parts})
        marks = ", ".join("?" * len(sessions))
        going = tuple(
            r[0]
            for r in self._conn.execute(
                f"SELECT id FROM sessions WHERE ended_at IS NULL AND id IN ({marks}) ORDER BY id",
                sessions,
            )
        )
        return Reverted(run_id, retracted, reopened, restored, sessions, summaries, going)

    def requeue_run(self, run_id: int) -> list[Session]:
        """Every skipped or failed session of run `run_id` back to pending, in id order; all or
        nothing (a session that can't be requeued refuses the lot). Sessions of the run in any
        other state (re-read since, in use) are left alone."""
        with transaction(self._conn):
            if not self._conn.execute(
                "SELECT 1 FROM consolidation_runs WHERE id = ?", (run_id,)
            ).fetchone():
                raise RecordNotFound(f"no run r{run_id}")
            ids = [
                r[0]
                for r in self._conn.execute(
                    "SELECT DISTINCT s.id FROM run_sessions rs JOIN sessions s "
                    f"ON s.id = rs.session_id WHERE rs.run_id = ? AND {REQUEUABLE} "
                    "ORDER BY s.id",
                    (run_id,),
                )
            ]
            if not ids:
                raise InvalidOperation(f"r{run_id} has no skipped or failed sessions")
            return [self._requeue(session_id) for session_id in ids]

    def requeue(self, session_id: int) -> Session:
        """A skipped or failed session back to pending, attempts reset."""
        with transaction(self._conn):
            return self._requeue(session_id)

    def _requeue(self, session_id: int) -> Session:
        row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise RecordNotFound(f"no session s{session_id}")
        if row["forgotten_at"] is not None:
            raise InvalidOperation(f"s{session_id} was forgotten; it can't be read again")
        if row["status"] not in ("skipped", "failed"):
            raise InvalidOperation(
                f"s{session_id} is {row['status']}; only skipped or failed sessions can be requeued"
            )
        copy = copy_path(self._transcripts, row["ext_id"])
        # slice 6 fix 17c: never copied is not "expired"; expiry clears copied_at too, so a
        # NULL one is "expired" only once the session is past retention
        if row["copied_at"] is None and not past_retention(
            self._conn, session_id, clock=self._clock
        ):
            raise InvalidOperation(f"s{session_id}: no transcript copy was made, can't re-read")
        if row["copied_at"] is None or not copy.is_file():
            raise InvalidOperation(
                f"s{session_id}: the transcript copy is gone (expired), can't re-read"
            )
        # A going session is queued only with a checkpoint (slice 6b): the requeue is one.
        self._conn.execute(
            "UPDATE sessions SET status = 'pending', attempts = 0, claimed_at = NULL, "
            "checkpoint_at = CASE WHEN ended_at IS NULL THEN ? ELSE checkpoint_at END "
            "WHERE id = ?",
            (format_instant(self._clock.now()), session_id),
        )
        row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return session_from_row(row)

    # --- checks ---

    def _done_run(self, run_id: int) -> dict[str, object]:
        row = self._conn.execute(
            "SELECT status, stats FROM consolidation_runs WHERE id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise RecordNotFound(f"no run r{run_id}")
        if row["status"] != "done":
            raise InvalidOperation(f"r{run_id} is {row['status']}; only a done run can be reverted")
        stats: dict[str, object] = json.loads(row["stats"])
        return stats

    def _check_sessions(self, run_id: int, parts: list[sqlite3.Row]) -> None:
        for part in parts:
            row = self._conn.execute(
                "SELECT status, read_upto FROM sessions WHERE id = ?",
                (part["session_id"],),
            ).fetchone()
            ref = f"s{part['session_id']}"
            # A going session may be reverted (slice 6b, owner Q2): it is then held (module doc).
            if row["status"] == "running":
                raise InvalidOperation(f"{ref} is running; revert r{run_id} later")
            if row["read_upto"] != part["to_line"] and self._read_by_a_later_run(run_id, part):
                raise InvalidOperation(
                    f"{ref} was read further by a later run; revert that run first"
                )

    def _read_by_a_later_run(self, run_id: int, part: sqlite3.Row) -> bool:
        """Whether a later run (done or running) read on from this part. The prefilter also
        moves `read_upto`, past lines with no prompt text, and that undoes nothing a revert
        could need (wave 2, A4.6: such a run could never be reverted)."""
        row = self._conn.execute(
            "SELECT 1 FROM run_sessions rs JOIN consolidation_runs r ON r.id = rs.run_id "
            "WHERE rs.session_id = ? AND rs.run_id > ? AND rs.from_line >= ? "
            "AND r.status IN ('done', 'running')",
            (part["session_id"], run_id, part["to_line"]),
        ).fetchone()
        return row is not None

    @staticmethod
    def _check_undoable(run_id: int, events: list[sqlite3.Row], created: set[Record]) -> None:
        """Knowledge events a revert can undo: creations, resolves (evidence `ended`) and names
        added to a concept (`confirmed` with a `parse_added` reason, study import cycle 4b).
        No op writes anything else yet (merges are not an op or a `fix` action yet)."""
        for event in events:
            record = _record(event)
            if record[0] in _COLUMNS or record in created or event["action"] == "created":
                continue
            if record[0] == "evidence_id" and event["action"] == "ended":
                continue
            if (
                record[0] == "concept_id"
                and event["action"] == "confirmed"
                and parse_added(event["reason"]) is not None
            ):
                continue
            raise InvalidOperation(f"r{run_id}: can't undo a {event['action']} of {_label(record)}")

    def _undo_raise(
        self, memory: Memory, event: sqlite3.Row, provenance: Provenance, reason: str
    ) -> int:
        """Undo a confirmation's confidence raise; 1 if it was undone."""
        raised = parse_raise(event["reason"])
        if raised is None:
            return 0
        fact = memory.fact(event["fact_id"])
        # Exact compare: raises are rounded to 2 decimals and stored as REAL unchanged.
        if fact.record_status is not RecordStatus.CURRENT or fact.confidence != raised[1]:
            return 0  # retracted in pass 1, or raised or confirmed again since
        value = raised[0]
        earlier = self._conn.execute(
            "SELECT e.reason, r.status FROM record_events e "
            "LEFT JOIN consolidation_runs r ON r.id = e.run_id "
            "WHERE e.fact_id = ? AND e.action = 'confirmed' AND e.id < ? ORDER BY e.id DESC",
            (fact.id, event["id"]),
        ).fetchall()
        for row in earlier:
            before = parse_raise(row["reason"])
            if before is None:
                continue  # a confirmation that raised nothing
            if before[1] != value or row["status"] != "reverted":
                break
            value = before[0]  # that raise's run is reverted too
        memory.restore_confidence(
            fact.id,
            value,
            provenance=provenance,
            reason=f"{reason} · {raise_reason(fact.confidence, value)}",
        )
        return 1

    def _check_later_changes(self, run_id: int, events: list[sqlite3.Row]) -> None:
        """A record the run changed (not only confirmed) that anyone else changed since."""
        first: dict[Record, int] = {}
        changed: set[Record] = set()
        for event in events:
            record = _record(event)
            first.setdefault(record, event["id"])
            if event["action"] != "confirmed":
                changed.add(record)
        conflicts = []
        for column, record_id in sorted(changed):
            later = self._conn.execute(
                f"SELECT run_id, reason FROM record_events WHERE {column} = ? AND id > ? "
                "AND (run_id IS NULL OR run_id != ?)",
                (record_id, first[(column, record_id)], run_id),
            ).fetchall()
            if any(not self._undone(event, column, record_id) for event in later):
                conflicts.append(_label((column, record_id)))
        if conflicts:
            raise InvalidOperation(
                f"{_ids(conflicts)} changed since r{run_id}; undo those changes first"
            )

    def _undone(self, event: sqlite3.Row, column: str, record_id: int) -> bool:
        """An event of a run that is reverted itself, or a revert's compensating event (no
        `run_id`, reason `run rN reverted…`, and rN has an event of its own on the record, so
        a user's reason spelled that way still counts): undone already, so no later change
        (wave 2, A1.R2: reverting the later run first still refused the earlier one forever)."""
        if event["run_id"] is None:
            match = _REVERT_REASON.match(event["reason"] or "")
            if match is None:
                return False
            other = int(match[1])
            own = self._conn.execute(
                f"SELECT 1 FROM record_events WHERE {column} = ? AND run_id = ? LIMIT 1",
                (record_id, other),
            ).fetchone()
            if own is None:
                return False
        else:
            other = int(event["run_id"])
        row = self._conn.execute(
            "SELECT status FROM consolidation_runs WHERE id = ?", (other,)
        ).fetchone()
        return row is not None and row["status"] == "reverted"

    def _check_links(self, run_id: int, created: set[Record]) -> None:
        """A live record from outside the run that hangs on a record the run created: in its
        episode or domain, or on its concept (evidence, a relation end, a concept merged in)."""
        conflicts: set[Record] = set()
        for parent, table, own, link, status in _LINKS:
            ids = sorted(i for c, i in created if c == parent)
            if not ids:
                continue
            marks = ", ".join("?" * len(ids))
            rows = self._conn.execute(
                f"SELECT id, {link} AS link FROM {table} "
                f"WHERE record_status = ? AND {link} IN ({marks})",
                (status, *ids),
            )
            conflicts |= {(parent, r["link"]) for r in rows if (own, r["id"]) not in created}
        if conflicts:
            shown = _ids([_label(r) for r in sorted(conflicts)])
            raise InvalidOperation(f"{shown} holds records added since r{run_id}")

    def _status(self, column: str, record_id: int) -> str:
        row = self._conn.execute(
            f"SELECT record_status FROM {_TABLES[column]} WHERE id = ?", (record_id,)
        ).fetchone()
        return str(row["record_status"])


def _retract(
    memory: Memory, knowledge: Knowledge, record: Record, provenance: Provenance, reason: str
) -> None:
    column, record_id = record
    if column == "evidence_id":
        knowledge.retract_evidence(record_id, reason, provenance=provenance)
    elif column == "relation_id":
        knowledge.retract_relation(record_id, reason, provenance=provenance)
    elif column == "concept_id":
        knowledge.retract_concept(record_id, reason, provenance=provenance)
    elif column == "domain_id":
        knowledge.retract_domain(record_id, reason, provenance=provenance)
    else:
        memory.retract(_COLUMNS[column], record_id, provenance=provenance, reason=reason)


def _record(event: sqlite3.Row) -> Record:
    for column in _TABLES:
        if event[column] is not None:
            return column, int(event[column])
    raise AssertionError("an event is about exactly one record")  # pragma: no cover - CHECK


def _label(record: Record) -> str:
    """`f12`, `c3`; records without a display id by word: `domain 2`, `evidence 5`."""
    column, record_id = record
    if column in _COLUMNS:
        return display_id(_COLUMNS[column], record_id)
    if column == "concept_id":
        return display_id(RecordKind.CONCEPT, record_id)
    return f"{column.removesuffix('_id')} {record_id}"


def _ids(ids: list[str]) -> str:
    shown = ", ".join(ids[:IDS_SHOWN])
    return shown + (f" +{len(ids) - IDS_SHOWN}" if len(ids) > IDS_SHOWN else "")
