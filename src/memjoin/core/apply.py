"""Apply a consolidator's change list to memory (design chunk 9, "Apply" and "The report").

The LLM proposes, `core` decides: `parse_change_list` is the first gate, `Memory` the second.

- **Refused as a whole** (nothing written, the run stays as it was): a missing run, a run not
  `running`, a run past its lease (even before `expire()` has marked it, so a late apply can't
  race a re-batch of the same sessions), an unusable list (`InvalidChangeList`; the agent may
  retry within the lease), or a session of the run that is no longer claimed by it (released,
  or its `read_upto` moved).
- **One transaction**, each change in list order in its own savepoint. A change `Memory`
  refuses (`Refused`, `InvalidOperation`, `RecordNotFound`) becomes a rejection and leaves no
  trace. An `add_episode` that fails marks its label failed, and every later change naming it
  is rejected too, so nothing binds to the wrong episode.
- **Provenance** per change: its source (`confirm` → confirmed), the session of its ref, its
  evidence as the excerpt, and the run. New facts get their confidence from the source.
- **Dedupe** (slice 2: exact text only; search comes in slice 3): an `add_*` matching a live
  record (same normalised text or title or name and role, same category or kind, same episode
  or parent, same sensitive flag; a keyed add only matches the same key) becomes a `confirm` of
  it with the add's own source, never upgraded to `confirmed`. A label then names the existing
  episode. A new value for a key is not a duplicate: the key slot ends the holder. A fact
  with a domain matches only facts of the same domain.
- **Knowledge ops** (slice 4 cycle 8): domains are named, never created implicitly: every op
  names a current domain or one an earlier `add_domain` added (an existing name is a find
  that writes nothing). `add_evidence` and `relate` find or add their concepts by name (so a
  merged name lands on its head); evidence is written by `consolidator`, with source `stated`
  for `said` and `observed` otherwise, and the note as excerpt. The same piece (kind, level,
  independence, normalised note) again in the same session is deduped; in another session it
  is new evidence. `resolve_misconception` resolves every open misconception of the concept's
  merge tree with that normalised note (one belief), never creates a concept, and is listed
  as a change. Added counts come from the run's `created` events, so a find counts nothing.
- **Close:** a part that reached the copy's end (read inside the transaction), with the copy
  made at or after the session's last end or checkpoint (`QUEUE_KEY`) → `done`, else
  `pending`; both move `read_upto` to the part's end and clear the lease; attempts unchanged.
  A summary replaces the session's earlier one; a part with user text must have one (the
  list is refused before any write), and a part without keeps the old summary. The run →
  `done` with its counts merged into its stats, and its rejections stored as op and rule only.
"""

import contextlib
import json
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from enum import StrEnum
from pathlib import Path
from typing import Any

from memjoin.core.changes import (
    AddDomain,
    AddEpisode,
    AddEvidence,
    AddFact,
    AddPerson,
    Change,
    ChangeList,
    Confirm,
    Correct,
    End,
    EpisodeRef,
    InvalidChangeList,
    Label,
    RecordRef,
    Ref,
    Relate,
    ResolveMisconception,
    Retract,
    Summary,
    parse_change_list,
)
from memjoin.core.checks import Refused, normalise_person_text
from memjoin.core.clock import Clock, format_instant, parse_instant
from memjoin.core.db import savepoint, transaction
from memjoin.core.errors import InvalidOperation, RecordNotFound
from memjoin.core.forks import Forks
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge import Concept, Domain, Knowledge, normalise_name
from memjoin.core.memory import (
    CONFIDENCE,
    Episode,
    Fact,
    Memory,
    Person,
    Provenance,
    RecordStatus,
    Source,
)
from memjoin.core.queue import RunPart, check_running, is_prompt_text, run_parts
from memjoin.core.records import State
from memjoin.core.sessions import QUEUE_KEY, session_from_row
from memjoin.core.tokens import HeuristicTokenCounter, TokenCounter
from memjoin.core.transcript_reader import line_count, line_time, read_transcript
from memjoin.core.transcripts import copy_path

REPORT_BUDGET = 300  # tokens
SENSITIVE = "(sensitive)"
COUNTS = (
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
    "domains_added",
    "concepts_added",
    "evidence_added",
    "resolved",
    "relations_added",
)
DEPENDS = "depends on rejected change"
WRITER = "consolidator"  # the `writer` of evidence from consolidation (decision A)
_NO_DOMAIN = "is not a known domain; add it with add_domain first"
_LIVE = frozenset({State.CURRENT, State.CHECK, State.UPCOMING})
_CLIP = 60
_OPS: dict[type[Change], str] = {
    AddFact: "add_fact",
    AddEpisode: "add_episode",
    AddPerson: "add_person",
    Confirm: "confirm",
    End: "end",
    Correct: "correct",
    Retract: "retract",
    AddDomain: "add_domain",
    AddEvidence: "add_evidence",
    ResolveMisconception: "resolve_misconception",
    Relate: "relate",
    Summary: "summary",
}


class Action(StrEnum):
    ENDED = "ended"
    CORRECTED = "corrected"
    RETRACTED = "retracted"
    RESOLVED = "resolved"


@dataclass(frozen=True)
class Changed:
    """A change to a record that existed before the change, for the report."""

    action: Action
    target: str  # display id, `f12`
    text: str  # clipped; `(sensitive)` for a sensitive record
    by: str | None = None  # the record that replaced it, `f31`
    reason: str | None = None


@dataclass(frozen=True)
class Rejection:
    index: int
    op: str | None
    reason: str


@dataclass(frozen=True)
class Report:
    run_id: int
    sessions: int
    counts: Mapping[str, int]
    changed: list[Changed]
    rejected: list[Rejection]
    waiting: int  # sessions the next batch can take (pending, with a copy)

    def render(self, budget: int = REPORT_BUDGET, counter: TokenCounter | None = None) -> str:
        """Compact text; lines between the head and the footer (queue line, undo line) are cut
        from the end with `… +N more` to fit `budget` tokens. Head and footer always stay."""
        counter = counter or HeuristicTokenCounter()
        head = self._head()
        if self.waiting:
            noun = "session" if self.waiting == 1 else "sessions"
            queue = f"queue: {self.waiting} {noun} waiting"
        else:
            queue = "queue: empty"
        footer = f"{queue}\nundo: memjoin revert r{self.run_id}"
        body = [_changed_line(c) for c in self.changed]
        if self.rejected:
            body.append(f"rejected: {len(self.rejected)}")
            body += [f"#{r.index} {r.op or '?'}: {_clean(r.reason)}" for r in self.rejected]

        def text(keep: int) -> str:
            more = [f"… +{len(body) - keep} more"] if keep < len(body) else []
            return "\n".join([head, *body[:keep], *more, footer])

        keep = len(body)
        while keep > 0 and counter.count(text(keep)) > budget:
            keep -= 1
        return text(keep)

    def _head(self) -> str:
        c = self.counts
        parts = [
            _count(c.get("facts_added", 0), "+{} fact", "+{} facts"),
            _count(c.get("episodes_added", 0), "+{} episode", "+{} episodes"),
            _count(c.get("people_added", 0), "+{} person", "+{} people"),
            _count(c.get("domains_added", 0), "+{} domain", "+{} domains"),
            _count(c.get("concepts_added", 0), "+{} concept", "+{} concepts"),
            _count(c.get("evidence_added", 0), "+{} evidence", "+{} evidence"),
            _count(c.get("relations_added", 0), "+{} relation", "+{} relations"),
            _count(c.get("resolved", 0), "{} resolved", "{} resolved"),
            _count(c.get("confirmed", 0), "{} confirmed", "{} confirmed"),
            _count(c.get("deduped", 0), "{} deduped", "{} deduped"),
            _count(c.get("summaries", 0), "{} summary", "{} summaries"),
        ]
        said = ", ".join(p for p in parts if p) or "no changes"
        sessions = _count(self.sessions, "{} session", "{} sessions") or "0 sessions"
        return f"run r{self.run_id} · {sessions} · {said}"


class Applier:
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
        self._forks = Forks(conn, transcripts)

    def apply(self, run_id: int, text: str) -> Report:
        """Validate and write the change list `text` for run `run_id`; see the module doc."""
        check_running(self._conn, self._clock, run_id)
        parts = run_parts(self._conn, run_id)
        user_lines = self._user_lines(parts)  # each copy read once, for both checks
        changes = parse_change_list(
            text,
            run_id=run_id,
            parts=parts,
            user_lines={sid: lines for sid, lines in user_lines.items() if lines is not None},
        )
        self._require_summaries(parts, changes, user_lines)
        memory = Memory(self._conn, self._clock, self._zone, savepoints=True)
        knowledge = Knowledge(self._conn, self._clock, savepoints=True)
        with transaction(self._conn):
            check_running(self._conn, self._clock, run_id)
            ext_ids = self._check_sessions(run_id, parts)
            work = _Work(self._conn, memory, knowledge, run_id, transcripts=self._transcripts)
            for index, change in changes.changes:
                work.apply(index, change)
            for part in parts:
                self._close(part, ext_ids[part.session_id], work)
            work.counts["rejected"] = len(changes.rejected) + len(work.rejected)
            rejected = sorted(
                [(r.index, r.op, r.reason, r.reason) for r in changes.rejected] + work.rejected
            )
            self._finish(run_id, work.counts, [(op, rule) for _, op, _, rule in rejected])
        return Report(
            run_id=run_id,
            sessions=len({p.session_id for p in parts}),
            counts=dict(work.counts),
            changed=work.changed,
            rejected=[Rejection(i, op, reason) for i, op, reason, _ in rejected],
            waiting=self._waiting(),
        )

    def _waiting(self) -> int:
        """After the commit: the sessions the next batch can take (pending, with a copy), the
        rest of a split session included. Sessions claimed by another running run don't
        count. An excluded session counts until `next` marks it skipped (one round)."""
        row = self._conn.execute(
            "SELECT count(*) FROM sessions WHERE status = 'pending' AND copied_at IS NOT NULL"
        ).fetchone()
        return int(row[0])

    # --- checks ---

    def _require_summaries(
        self,
        parts: Sequence[RunPart],
        changes: ChangeList,
        user_lines: Mapping[int, frozenset[int] | None],
    ) -> None:
        """Refuse the whole list when a session with user text has no valid summary, so its
        lines aren't marked read after an empty answer. Before any write: a refused list can
        be fixed and sent again, and one never fixed fails when its lease passes."""
        summed = {c.session_id for _, c in changes.changes if isinstance(c, Summary)}
        missing = [
            _missing(part.session_id, changes.refused_summaries)
            for part in parts
            if part.session_id not in summed and user_lines.get(part.session_id)
        ]
        if missing:
            refused = all(
                part.session_id in changes.refused_summaries
                for part in parts
                if part.session_id not in summed and user_lines.get(part.session_id)
            )
            raise (RefusedSummaries if refused else InvalidChangeList)(
                f"no valid summary for {'; '.join(missing)}: every session with user text "
                "needs one, at most 300 characters (`nothing kept` only when nothing in that "
                "session may be kept); a refused one names its rule: say it another way"
            )

    def _user_lines(self, parts: Sequence[RunPart]) -> dict[int, frozenset[int] | None]:
        """Per session, the part's lines the user wrote as prompt text (forgotten entries
        left out); None when the copy can't be read: no check can tell then, and closing
        handles it. Used for the summary rule and the change list's ref roles (wave 2, 0.7)."""
        forgotten = frozenset(
            r[0] for r in self._conn.execute("SELECT entry_uuid FROM forgotten_entries")
        )
        found: dict[int, frozenset[int] | None] = {}
        for part in parts:
            session = session_from_row(
                self._conn.execute(
                    "SELECT * FROM sessions WHERE id = ?", (part.session_id,)
                ).fetchone()
            )
            try:  # a fork's inherited lines aren't its own (wave 2, A2.3)
                reading = read_transcript(
                    copy_path(self._transcripts, session.ext_id),
                    part.from_line,
                    skip_uuids=forgotten | self._forks.inherited(session),
                )
            except OSError, ValueError:
                found[part.session_id] = None
                continue
            found[part.session_id] = frozenset(
                line.line
                for line in reading.lines
                if line.role == "user" and line.line < part.to_line and is_prompt_text(line.text)
            )
        return found

    def _check_sessions(self, run_id: int, parts: list[RunPart]) -> dict[int, str]:
        # One part per session in a run: the batch builder plans each session once.
        ext_ids = {}
        for part in parts:
            row = self._conn.execute(
                "SELECT ext_id, status, read_upto FROM sessions WHERE id = ?", (part.session_id,)
            ).fetchone()
            if row is None or row["status"] != "running" or row["read_upto"] != part.from_line:
                raise InvalidOperation(f"s{part.session_id} is no longer claimed by r{run_id}")
            ext_ids[part.session_id] = row["ext_id"]
        return ext_ids

    # --- closing ---

    def _close(self, part: RunPart, ext_id: str, work: _Work) -> None:
        summary = work.summaries.get(part.session_id)
        if summary is not None:
            index, text = summary
            with work.attempt(index, "summary"):
                try:
                    with savepoint(self._conn):
                        self._conn.execute(
                            "UPDATE sessions SET summary = ? WHERE id = ?",
                            (text, part.session_id),
                        )
                except sqlite3.IntegrityError as exc:
                    raise InvalidOperation(f"summary refused by the database: {exc}") from exc
                work.counts["summaries"] += 1
        status = "done" if self._read_to_the_end(part, ext_id) else "pending"
        self._conn.execute(
            "UPDATE sessions SET status = ?, read_upto = ?, claimed_at = NULL WHERE id = ?",
            (status, part.to_line, part.session_id),
        )

    def _read_to_the_end(self, part: RunPart, ext_id: str) -> bool:
        """The part reached the end of a copy made at or after the session's last end or
        checkpoint. A session that ended (or was checkpointed) during the run may not have its
        new copy yet: it stays pending, so `uncopied()` retries the copy and the next batch
        reads the rest (or the prefilter skips it when nothing is left)."""
        row = self._conn.execute(
            f"SELECT copied_at >= {QUEUE_KEY} FROM sessions WHERE id = ?", (part.session_id,)
        ).fetchone()
        # NULL: no end or checkpoint to wait for, or no copy at all (then `_copy_end` is None).
        # Known limit: instants are whole seconds, so a copy made in the end's own second
        # counts as fresh; lines it missed wait for the next checkpoint or end.
        fresh = bool(row[0]) if row[0] is not None else True
        return fresh and self._copy_end(ext_id, part.from_line) == part.to_line

    def _copy_end(self, ext_id: str, start: int) -> int | None:
        """The copy's end now (never before `start`, as a read from there ends); None if it
        can't be read (the session then stays pending). Counted, not parsed (A4.16)."""
        try:
            return max(start, line_count(copy_path(self._transcripts, ext_id)))
        except OSError:
            return None

    def _finish(
        self, run_id: int, counts: Mapping[str, int], rules: list[tuple[str | None, str]]
    ) -> None:
        row = self._conn.execute(
            "SELECT stats FROM consolidation_runs WHERE id = ?", (run_id,)
        ).fetchone()
        stats = json.loads(row["stats"]) | dict(counts)
        self._conn.execute(
            "UPDATE consolidation_runs SET status = 'done', finished_at = ?, stats = ?, "
            "rejections = ? WHERE id = ?",
            (
                format_instant(self._clock.now()),
                json.dumps(stats),
                json.dumps([{"op": op, "rule": rule} for op, rule in rules]),
                run_id,
            ),
        )


class _Dependant(Exception):
    """The change names an episode whose add_episode was rejected."""


@dataclass
class _Work:
    conn: sqlite3.Connection
    memory: Memory
    knowledge: Knowledge
    run_id: int
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTS, 0))
    changed: list[Changed] = field(default_factory=list)
    rejected: list[tuple[int, str | None, str, str]] = field(default_factory=list)
    summaries: dict[int, tuple[int, str]] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    failed: set[str] = field(default_factory=set)
    # A record an earlier `correct` of this list corrected → its new version: the batch shows
    # only the old id, so later changes naming it follow (wave 2, A4.R1: they were refused as
    # "e1 is corrected" and their facts, people and sub-episodes lost). Not followed: a
    # `confirm` (its evidence was about the old value) and a holder a same-day keyed add
    # corrected (the list named the value it just replaced): both are still refused.
    successors: dict[tuple[RecordKind, int], int] = field(default_factory=dict)
    transcripts: Path | None = None  # the copies, for when a cited line was said

    @contextmanager
    def attempt(self, index: int, op: str) -> Iterator[None]:
        """Turn a refusal into a rejection; the caller's savepoint undid its writes."""
        try:
            yield
        except _Dependant:
            self.rejected.append((index, op, "refers to a rejected change", DEPENDS))
        except Refused as e:
            rule = ",".join(sorted({str(f.rule) for f in e.findings}))
            self.rejected.append((index, op, str(e), rule))
        except InvalidOperation as e:
            self.rejected.append((index, op, str(e), "invalid"))
        except RecordNotFound as e:
            self.rejected.append((index, op, str(e), "not_found"))

    def apply(self, index: int, change: Change) -> None:
        if isinstance(change, Summary):
            self.summaries[change.session_id] = (index, change.text)
            return
        op = _OPS[type(change)]
        counts = dict.fromkeys(COUNTS, 0)  # both kept only if the change succeeds
        changed: list[Changed] = []
        moved: dict[tuple[RecordKind, int], int] = {}  # kept only if the change succeeds
        before = len(self.rejected)
        with self.attempt(index, op):
            with savepoint(self.conn):
                self._write(change, counts, changed, moved)
            for name, n in counts.items():
                self.counts[name] += n
            self.changed += changed
            self.successors |= moved
        if len(self.rejected) > before and isinstance(change, AddEpisode) and change.label:
            self.failed.add(change.label.name)

    # --- one change ---

    def _write(
        self,
        change: Change,
        counts: dict[str, int],
        changed: list[Changed],
        moved: dict[tuple[RecordKind, int], int],
    ) -> None:
        mem = self.memory
        match change:
            case AddFact():
                self._add_fact(change, counts, changed)
            case AddEpisode():
                self._add_episode(change, counts)
            case AddPerson():
                self._add_person(change, counts)
            case Confirm(target=target):
                # not followed: evidence for the old value doesn't raise the corrected one
                prov = self._provenance(Source.CONFIRMED, change.ref.session_id, change.evidence)
                # The consolidator's `confirm` also means "the same value again" (its rule 12),
                # so it raises like a repeat sighting; only `fix confirm` gives 1.0 (cycle 7).
                mem.confirm(
                    target.kind,
                    target.id,
                    provenance=prov,
                    expected_end=change.expected_end,
                    counts_as=Source.OBSERVED,
                )
                counts["confirmed"] += 1
            case End():
                target = self._live(change.target)
                text = self._describe(target)
                prov = self._provenance(change.source, change.ref.session_id, change.evidence)
                mem.end(target.kind, target.id, provenance=prov, at=change.at, reason=change.reason)
                counts["ended"] += 1
                changed.append(Changed(Action.ENDED, _id(target), text, reason=change.reason))
            case Correct():
                target = self._live(change.target)
                text = self._describe(target)
                prov = self._provenance(change.source, change.ref.session_id, change.evidence)
                values = self._correction(change.changes)
                new: Fact | Episode
                if target.kind is RecordKind.FACT:
                    new = mem.correct_fact(
                        target.id, provenance=prov, reason=change.reason, **values
                    )
                else:
                    new = mem.correct_episode(
                        target.id, provenance=prov, reason=change.reason, **values
                    )
                counts["corrected"] += 1
                moved[(target.kind, target.id)] = new.id
                by = display_id(target.kind, new.id)
                changed.append(Changed(Action.CORRECTED, _id(target), text, by, change.reason))
            case Retract():
                target = self._live(change.target)
                text = self._describe(target)
                prov = self._provenance(change.source, change.ref.session_id, change.evidence)
                mem.retract(target.kind, target.id, provenance=prov, reason=change.reason)
                counts["retracted"] += 1
                changed.append(Changed(Action.RETRACTED, _id(target), text, reason=change.reason))
            case AddDomain():
                prov = self._provenance(Source.OBSERVED, change.ref.session_id, None)
                with self._counting("domain_id", counts, "domains_added"):
                    self.knowledge.find_or_add_domain(
                        change.name, provenance=prov, keywords=change.keywords
                    )
            case AddEvidence():
                self._add_evidence(change, counts)
            case ResolveMisconception():
                self._resolve(change, counts, changed)
            case Relate():
                self._relate(change, counts)
            case _:  # pragma: no cover - Summary is handled before
                raise AssertionError(change)

    # --- knowledge ---

    def _add_evidence(self, change: AddEvidence, counts: dict[str, int]) -> None:
        kn = self.knowledge
        domain = self._domain(change.domain, "domain")
        source = Source.STATED if change.kind == "said" else Source.OBSERVED
        prov = self._provenance(source, change.ref.session_id, change.note)
        concept = self._concept(change.concept, domain, prov, counts)
        note = normalise_name(change.note)
        for piece in kn.tree_evidence(concept.id):
            if (
                piece.record_status is RecordStatus.CURRENT
                and piece.session_id == change.ref.session_id
                and (piece.kind, piece.level, piece.independence)
                == (change.kind, change.level, change.independence)
                and normalise_name(piece.note) == note
            ):
                # The same piece again in one session is no new support; a misconception
                # resolved since stays resolved.
                counts["deduped"] += 1
                return
        kn.add_evidence(
            concept.id,
            change.kind,
            change.level,
            note=change.note,
            writer=WRITER,
            provenance=prov,
            independence=change.independence,
        )
        counts["evidence_added"] += 1

    def _resolve(
        self, change: ResolveMisconception, counts: dict[str, int], changed: list[Changed]
    ) -> None:
        kn = self.knowledge
        domain = self._domain(change.domain, "domain")
        concept = kn.find_concept(change.concept, domain.id)
        if concept is None:
            raise InvalidOperation("concept is not a known concept of the domain")
        wanted = normalise_name(change.misconception)
        matches = [
            m
            for m in kn.concept_view(concept.id).misconceptions
            if normalise_name(m.note) == wanted
        ]
        if not matches:
            raise InvalidOperation("no open misconception with that note on the concept")
        prov = self._provenance(Source.OBSERVED, change.ref.session_id, change.evidence)
        for piece in matches:  # one belief, recorded more than once: resolved together
            kn.resolve_misconception(piece.id, provenance=prov)
        counts["resolved"] += 1
        target = display_id(RecordKind.CONCEPT, concept.id)
        changed.append(Changed(Action.RESOLVED, target, _clip(_clean(matches[0].note))))

    def _relate(self, change: Relate, counts: dict[str, int]) -> None:
        domain = self._domain(change.domain, "domain")
        to_domain = (
            domain if change.to_domain is None else self._domain(change.to_domain, "to_domain")
        )
        source = Source.STATED if change.source == "stated" else Source.OBSERVED
        prov = self._provenance(source, change.ref.session_id, None)
        start = self._concept(change.from_, domain, prov, counts)
        end = self._concept(change.to, to_domain, prov, counts)
        with self._counting("relation_id", counts, "relations_added"):
            self.knowledge.relate(
                start.id, change.kind, end.id, source=change.source, provenance=prov
            )

    def _domain(self, name: str, field_name: str) -> Domain:
        domain = self.knowledge.domain_named(name)
        if domain is None:
            raise InvalidOperation(f"{field_name} {_NO_DOMAIN}")
        return domain

    def _concept(
        self, name: str, domain: Domain, prov: Provenance, counts: dict[str, int]
    ) -> Concept:
        with self._counting("concept_id", counts, "concepts_added"):
            return self.knowledge.find_or_add_concept(name, domain.id, provenance=prov)

    @contextmanager
    def _counting(self, column: str, counts: dict[str, int], name: str) -> Iterator[None]:
        """Count the records of one kind the block created (a find creates none)."""
        before = self._created(column)
        yield
        counts[name] += self._created(column) - before

    def _created(self, column: str) -> int:
        row = self.conn.execute(
            f"SELECT count(*) FROM record_events WHERE run_id = ? AND action = 'created' "
            f"AND {column} IS NOT NULL",
            (self.run_id,),
        ).fetchone()
        return int(row[0])

    def _add_fact(self, change: AddFact, counts: dict[str, int], changed: list[Changed]) -> None:
        mem = self.memory
        episode_id = self._episode(change.episode)
        domain_id = None if change.domain is None else self._domain(change.domain, "domain").id
        prov = self._provenance(change.source, change.ref.session_id, change.evidence)
        duplicate = self._fact_duplicate(change, episode_id, domain_id)
        if duplicate is not None:
            mem.confirm(
                RecordKind.FACT, duplicate.id, provenance=prov, expected_end=change.expected_end
            )
            counts["deduped"] += 1
            return
        said = self._said_at(change.ref) if change.key and change.valid_from is None else None
        if said is not None:  # a clock skewed ahead must not make the value upcoming
            said = min(said, self.memory.now())
        added = mem.add_fact(
            change.text,
            change.category,
            provenance=prov,
            confidence=CONFIDENCE[change.source],
            key=change.key,
            episode_id=episode_id,
            keywords=change.keywords,
            sensitive=change.sensitive,
            # A keyed value starts when its cited line was said, not on the run's day, so a
            # value said before the holder lands in history instead of ending a newer one
            # (wave 2, A4.R6; owner, 2026-11-13; second re-hunt C.R2.1-3)
            valid_from=change.valid_from or (self.memory.local_day(said) if said else None),
            expected_end=change.expected_end,
            domain_id=domain_id,
            said_at=said,
        )
        counts["facts_added"] += 1
        if added.corrected is not None:  # the same day's holder (wave 2, A5.1/A4.3)
            old = RecordRef(RecordKind.FACT, added.corrected.id)
            by = display_id(RecordKind.FACT, added.fact.id)
            counts["corrected"] += 1
            changed.append(Changed(Action.CORRECTED, _id(old), self._describe(old), by, "same day"))
        if added.ended is not None:
            old = RecordRef(RecordKind.FACT, added.ended.id)
            by = display_id(RecordKind.FACT, added.fact.id)
            counts["ended"] += 1
            changed.append(
                Changed(Action.ENDED, _id(old), self._describe(old), by, f"replaced by {by}")
            )

    def _add_episode(self, change: AddEpisode, counts: dict[str, int]) -> None:
        mem = self.memory
        parent_id = self._episode(change.parent)
        prov = self._provenance(change.source, change.ref.session_id, change.evidence)
        duplicate = self._episode_duplicate(change, parent_id)
        if duplicate is not None:
            mem.confirm(
                RecordKind.EPISODE, duplicate.id, provenance=prov, expected_end=change.expected_end
            )
            episode_id = duplicate.id
            counts["deduped"] += 1
        else:
            episode_id = mem.add_episode(
                change.kind,
                change.title,
                provenance=prov,
                parent_id=parent_id,
                path=change.path,
                valid_from=change.valid_from,
                expected_end=change.expected_end,
                sensitive=change.sensitive,
                keywords=change.keywords,
            ).id
            counts["episodes_added"] += 1
        if change.label is not None:
            self.labels[change.label.name] = episode_id

    def _add_person(self, change: AddPerson, counts: dict[str, int]) -> None:
        mem = self.memory
        episode_id = self._episode(change.episode)
        assert episode_id is not None  # required by the parser
        prov = self._provenance(change.source, change.ref.session_id, change.evidence)
        duplicate = self._person_duplicate(change, episode_id)
        if duplicate is not None:
            mem.confirm(RecordKind.PERSON, duplicate.id, provenance=prov)
            counts["deduped"] += 1
            return
        mem.add_person(
            change.name,
            change.role,
            episode_id=episode_id,
            provenance=prov,
            valid_from=change.valid_from,
        )
        counts["people_added"] += 1

    # --- dedupe ---

    def _fact_duplicate(
        self, change: AddFact, episode_id: int | None, domain_id: int | None
    ) -> Fact | None:
        text, within = _norm(change.text), self._live_episode(episode_id)
        for fact, _ in self.memory.facts(states=_LIVE):
            if (
                fact.category == change.category
                and fact.domain_id == domain_id  # a domain value never dedupes a global one
                # a keyed repeat of a sensitive holder is that holder (A4.R7: it ended it and
                # stored the same text visible)
                and (fact.sensitive == change.sensitive or (change.key and fact.sensitive))
                and (change.key is None or fact.key == change.key)
                and _norm(fact.text) == text
                and self._live_episode(fact.episode_id) == within
            ):
                return fact
        return None

    def _episode_duplicate(self, change: AddEpisode, parent_id: int | None) -> Episode | None:
        title, parent = _norm(change.title), self._live_episode(parent_id)
        for episode, _ in self.memory.episodes(states=_LIVE):
            if (
                episode.kind == change.kind
                and episode.sensitive == change.sensitive
                and _norm(episode.title) == title
                and self._live_episode(episode.parent_id) == parent
            ):
                return episode
        return None

    def _person_duplicate(self, change: AddPerson, episode_id: int) -> Person | None:
        name, role = _person_norm(change.name), _person_norm(change.role)
        within = self._live_episode(episode_id)
        for person, _ in self.memory.people(states=_LIVE, include_sensitive=True):
            if (
                _person_norm(person.name) == name
                and _person_norm(person.role) == role
                and self._live_episode(person.episode_id) == within
            ):
                return person
        return None

    def _live_episode(self, episode_id: int | None) -> int | None:
        if episode_id is None:
            return None
        try:
            return self.memory.episode_context(episode_id)[0].id
        except RecordNotFound:
            return episode_id  # Memory refuses the write with its own message

    # --- helpers ---

    def _provenance(self, source: Source, session_id: int, evidence: str | None) -> Provenance:
        return Provenance(source, session_id=session_id, excerpt=evidence, run_id=self.run_id)

    def _episode(self, ref: EpisodeRef | None) -> int | None:
        if ref is None:
            return None
        if isinstance(ref, Label):
            if ref.name in self.failed:
                raise _Dependant(ref.name)
            return self.labels[ref.name]  # the parser checked it was declared earlier
        return self._live(ref).id

    def _said_at(self, ref: Ref) -> datetime | None:
        """When the cited line was said: its own timestamp in the copy, else when its session
        started (second re-hunt, C.R2.1: a long session dated a new value by its start)."""
        row = self.conn.execute(
            "SELECT ext_id, started_at FROM sessions WHERE id = ?", (ref.session_id,)
        ).fetchone()
        if row is None:
            return None
        if self.transcripts is not None:
            with contextlib.suppress(ValueError):  # an id that is no file name
                at = line_time(copy_path(self.transcripts, row["ext_id"]), ref.line)
                if at is not None:
                    return at
        return parse_instant(row["started_at"])

    def _live(self, ref: RecordRef) -> RecordRef:
        """`ref`, or the version an earlier change of this list corrected it into."""
        record_id = ref.id
        while (ref.kind, record_id) in self.successors:
            record_id = self.successors[(ref.kind, record_id)]
        return ref if record_id == ref.id else RecordRef(ref.kind, record_id)

    def _correction(self, changes: Mapping[str, object]) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name, value in changes.items():
            if name in ("episode", "parent"):
                ref = value if isinstance(value, RecordRef | Label) else None
                values[f"{name}_id"] = self._episode(ref)
            else:
                values[name] = value
        return values

    def _describe(self, ref: RecordRef) -> str:
        """The record's text for the report, clipped; `(sensitive)` if it or its episode is."""
        mem = self.memory
        record: Fact | Episode | Person
        if ref.kind is RecordKind.FACT:
            record = mem.fact(ref.id)
            text, episode_id, sensitive = record.text, record.episode_id, record.sensitive
        elif ref.kind is RecordKind.EPISODE:
            record = mem.episode(ref.id)
            text, episode_id, sensitive = record.title, record.parent_id, record.sensitive
        else:
            record = mem.person(ref.id)
            text, episode_id, sensitive = f"{record.name}, {record.role}", record.episode_id, False
        if episode_id is not None:
            sensitive = sensitive or any(e.sensitive for e in mem.episode_context(episode_id))
        return SENSITIVE if sensitive else _clip(_clean(text))


def _id(ref: RecordRef) -> str:
    return display_id(ref.kind, ref.id)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _person_norm(text: str) -> str:
    return normalise_person_text(text).casefold()


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _clip(text: str, limit: int = _CLIP) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


class RefusedSummaries(InvalidChangeList):
    """Every missing summary was written but refused by the write scan; the message names the
    rules only. `--auto` retries such a list once with the message (wave 2, A4.R4)."""


def _missing(session_id: int, refused: Mapping[int, str]) -> str:
    """`s41`, or `s41 (refused: directive)` when the write scan refused its summary (wave 2,
    A4.2: the refusal spoke of length only, so the agent resent the same text)."""
    rules = refused.get(session_id)
    return f"s{session_id}" + (f" (refused: {rules})" if rules else "")


def _count(n: int, one: str, many: str) -> str:
    if n == 0:
        return ""
    return (one if n == 1 else many).format(n)


def _changed_line(c: Changed) -> str:
    text = c.text if c.text == SENSITIVE else f'"{_clip(_clean(c.text))}"'
    line = f"{c.action}: {c.target} {text}"
    if c.by is not None:
        line += f" → by {c.by}" if c.action is Action.ENDED else f" → {c.by}"
    if c.reason:
        line += f" ({_clip(_clean(c.reason), 80)})"
    return line
