"""Export renderers 2 (design chunk 10, "Export"): `profile.md`, `knowledge.md`, `learning.md`
and `time.md`. `export.export_files` assembles them; the rules there apply here too.

- `profile.md` is the card the CLI passes in, line by line (blank lines dropped): it is not a
  pure function of the database (the card carries today's date and the queue and hook-error
  notices).
- **Knowledge has no sensitivity:** concepts carry no flag and no episode link, so concept
  names and misconception notes are committed to the export's git like other records.
- **Tasks of a sensitive project** (`tasks.in_sensitive_project`, whatever their status) go
  only to `sensitive.md`. The calibration table still counts their finished tasks: numbers per
  kind, no titles (a kind with one task can hint at it).
- Measured minutes round half up from seconds (29 s → 0 min, 30 s → 1 min).
"""

import sqlite3
from collections.abc import Callable
from datetime import tzinfo

from memjoin.core.calibration import samples, table
from memjoin.core.clock import local_date, parse_instant
from memjoin.core.export_text import Section, Split, join, one_line, quote
from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge import Concept, Knowledge
from memjoin.core.knowledge_lines import global_learning, setting_name
from memjoin.core.learning import ModeSetting, learning_settings
from memjoin.core.memory import EpisodeKind, Memory
from memjoin.core.records import State
from memjoin.core.sensitivity import Sensitivity
from memjoin.core.tasks import in_sensitive_project, task_folder

ALL_STATES = frozenset(State)
PROFILE_INTRO = "The card Claude sees at a session start outside any project."


def profile(card: str) -> list[Section]:
    return [("## Card", [line for line in card.split("\n") if line.strip()])]


# --- knowledge.md ---------------------------------------------------------------------------


def knowledge(conn: sqlite3.Connection, kn: Knowledge, zone: tzinfo | None) -> list[Section]:
    reasons = {
        (r["concept_id"], r["domain_id"]): r["reason"]
        for r in conn.execute(
            "SELECT concept_id, domain_id, reason FROM record_events "
            "WHERE action = 'retracted' AND (concept_id IS NOT NULL OR domain_id IS NOT NULL) "
            "ORDER BY id"
        )
    }
    relations = _relation_lines(conn, kn)
    sections: list[Section] = []
    current_domains = kn.domains()
    for domain in current_domains:
        lines: list[str] = []
        for concept in sorted(kn.domain_concepts(domain.id), key=lambda c: (c.name, c.id)):
            view = kn.concept_view(concept.id)
            lines.append(
                join(
                    f"- {_ref(concept)} {one_line(concept.name)}",
                    concept.level or "none",
                    f"basis {view.basis}" if view.basis else "",
                    f"confidence {concept.confidence:.2f}"
                    if concept.confidence is not None
                    else "",
                    f"last evidence {local_date(concept.last_evidence_at, zone).isoformat()}"
                    if concept.last_evidence_at
                    else "",
                    "aliases " + ", ".join(one_line(a) for a in concept.aliases)
                    if concept.aliases
                    else "",
                    f"uuid {concept.uuid}",
                )
            )
            lines += [
                f"  - open misconception {display_id(RecordKind.EVIDENCE, m.id)}: {quote(m.note)}"
                for m in view.misconceptions
            ]
            lines += [f"  - {text}" for text in relations.get(concept.id, [])]
        sections.append(
            (f"## Domain: {one_line(domain.name)} ({_dref(domain.id)})", lines or ["- no concepts"])
        )

    history: list[str] = []
    domain_status = {
        r["id"]: r["record_status"] for r in conn.execute("SELECT id, record_status FROM domains")
    }
    for row in conn.execute("SELECT * FROM domains WHERE record_status != 'current' ORDER BY id"):
        what = (
            f"corrected by {_dref(row['corrected_by'])}"
            if row["record_status"] == "corrected"
            else _retracted(reasons.get((None, row["id"])))
        )
        history.append(
            join(f"- {_dref(row['id'])} {one_line(row['name'])}", what, f"uuid {row['uuid']}")
        )
    for row in conn.execute("SELECT * FROM concepts ORDER BY id"):
        concept = kn.concept(row["id"])
        if row["record_status"] == "corrected":
            head = kn.head(concept.id)
            gone = " (retracted)" if head.record_status != "current" else ""
            what = f"merged into {_ref(head)}{gone}"
        elif row["record_status"] == "retracted":
            what = _retracted(reasons.get((concept.id, None)))
        elif domain_status.get(concept.domain_id) != "current":
            status = domain_status.get(concept.domain_id, "missing")
            what = f"in {status} {_dref(concept.domain_id)}"
        else:
            continue
        history.append(
            join(f"- {_ref(concept)} {one_line(concept.name)}", what, f"uuid {concept.uuid}")
        )
    sections.append(("## History", history))
    return sections


def _relation_lines(conn: sqlite3.Connection, kn: Knowledge) -> dict[int, list[str]]:
    """Per current concept head: `requires c7 x`, `required by c3 y`, `related to c9 z`, from
    current relations with both ends followed to their heads (self-loops after a merge left
    out); a retracted end is marked."""
    found: dict[int, set[str]] = {}
    for row in conn.execute("SELECT * FROM concept_relations WHERE record_status = 'current'"):
        a, b = kn.head(row["from_id"]), kn.head(row["to_id"])
        if a.id == b.id:
            continue
        if row["kind"] == "requires":
            pairs = [(a, "requires", b), (b, "required by", a)]
        else:
            pairs = [(a, "related to", b), (b, "related to", a)]
        for owner, verb, other in pairs:
            gone = " (retracted)" if other.record_status != "current" else ""
            found.setdefault(owner.id, set()).add(
                f"{verb} {_ref(other)} {one_line(other.name)}{gone}"
            )
    return {k: sorted(v) for k, v in found.items()}


def _ref(concept: Concept) -> str:
    return display_id(RecordKind.CONCEPT, concept.id)


def _dref(domain_id: int) -> str:
    return f"d{domain_id}"


def _retracted(reason: str | None) -> str:
    return f"retracted: {quote(reason)}" if reason else "retracted"


# --- learning.md ----------------------------------------------------------------------------


def learning_part(memory: Memory, kn: Knowledge, sensitive: Callable[[int], bool]) -> Split:
    """Modes (outside projects, then each project with its own mode fact), the global settings,
    then each domain's own values (one call per domain). Project-scoped learning facts other
    than the mode stay in `facts.md` only."""
    out = Split()
    glob = learning_settings(memory)
    modes = [f"- outside projects: {_mode(glob.mode)}"]
    private: list[str] = []
    for episode, _ in memory.episodes(states=ALL_STATES):
        if episode.kind is not EpisodeKind.PROJECT:
            continue
        mode = learning_settings(memory, project_id=episode.id).mode
        if mode.scope != "project":
            continue
        line = f"- project {display_id(RecordKind.EPISODE, episode.id)} "
        line += f"{one_line(episode.title)}: {_mode(mode)}"
        (private if sensitive(episode.id) else modes).append(line)
    out.public.append(("## Mode", modes))
    out.private.append(("## Learning mode", private))
    out.public.append(
        ("## Settings", [f"- {text}" for text, _ in global_learning(glob, show_default=True)])
    )
    for domain in kn.domains():
        mine = learning_settings(memory, domain_ids=[domain.id])
        lines = [
            f"- {setting_name(s)} {one_line(s.value)}"
            + (f" ({display_id(RecordKind.FACT, s.fact_id)})" if s.fact_id is not None else "")
            for s in mine.exceptions.get(domain.id, ())
        ]
        lines += [
            f"- {one_line(f.text)} ({display_id(RecordKind.FACT, f.id)})"
            for f in mine.domain_notes.get(domain.id, ())
        ]
        out.public.append((f"## Domain: {one_line(domain.name)} ({_dref(domain.id)})", lines))
    return out


def _mode(mode: ModeSetting) -> str:
    where = display_id(RecordKind.FACT, mode.fact_id) if mode.fact_id is not None else "default"
    until = f", until {mode.until.isoformat()}" if mode.until else ""
    return f"{mode.mode} ({where}{until})"


# --- time.md --------------------------------------------------------------------------------


def time_part(conn: sqlite3.Connection, memory: Memory, zone: tzinfo | None) -> Split:
    domains = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM domains")}
    groups: dict[int | None, tuple[list[str], list[str]]] = {}
    retracted = ([], [])  # type: tuple[list[str], list[str]]
    reasons = {
        r["task_id"]: r["reason"]
        for r in conn.execute(
            "SELECT task_id, reason FROM record_events WHERE task_id IS NOT NULL "
            "AND action = 'retracted' ORDER BY id"
        )
    }
    context: dict[int | None, tuple[int | None, bool]] = {}
    folders: Sensitivity | None = None  # built on the first task with no project
    for row in conn.execute("SELECT * FROM tasks ORDER BY id"):
        episode_id = row["episode_id"]
        if episode_id is None:  # no project: its first span's folder decides (A5.R8)
            folders = folders or Sensitivity(memory)
            project_id = None
            secret = in_sensitive_project(
                memory, None, task_folder(conn, row["id"]), folders.folder
            )
        else:
            if episode_id not in context:  # once per project, not per task
                live = memory.episode_context(episode_id)[0].id
                context[episode_id] = (live, in_sensitive_project(memory, episode_id))
            project_id, secret = context[episode_id]
        line = _task_line(row, domains, zone)
        if row["record_status"] == "retracted":
            line = join(line, _retracted(reasons.get(row["id"])))
            retracted[1 if secret else 0].append(line)
            continue
        groups.setdefault(project_id, ([], []))[1 if secret else 0].append(line)
    out = Split()
    for project_id in sorted(groups, key=lambda k: (k is None, k or 0)):
        public, private = groups[project_id]
        if project_id is None:
            heading = "## Tasks: no project"
        else:
            episode = memory.episode(project_id)
            gone = " (retracted)" if episode.record_status != "current" else ""
            heading = (
                f"## Tasks: {one_line(episode.title)} "
                f"({display_id(RecordKind.EPISODE, project_id)}){gone}"
            )
        out.public.append((heading, public))
        out.private.append((heading, private))
    out.public.append(("## Retracted tasks", retracted[0]))
    out.private.append(("## Retracted tasks", retracted[1]))
    found, dropped = samples(conn)
    out.public.append(("## Calibration", table(found, dropped).split("\n")))
    return out


def _task_line(row: sqlite3.Row, domains: dict[int, str], zone: tzinfo | None) -> str:
    minutes = (int(row["active_s"] or 0) + 30) // 60
    active = row["status"] == "active"
    start = local_date(parse_instant(row["started_at"]), zone).isoformat()
    end = local_date(parse_instant(row["ended_at"]), zone).isoformat() if row["ended_at"] else ""
    estimate = row["estimate_min"]
    return join(
        f"- t{row['id']} {one_line(row['title'])}",
        row["kind"],
        row["mode"] or "",
        row["status"],
        f"estimate {int(estimate)} min" if estimate is not None else "no estimate",
        f"measured so far {minutes} min" if active else f"measured {minutes} min",
        f"{start} → {end}" if end else f"{start} →",
        f"domain {domains[row['domain_id']]}" if row["domain_id"] in domains else "",
        f"to-do {row['todo_uuid']}" if row["todo_uuid"] else "",
        f"uuid {row['uuid']}",
        f"pace {row['pace']}",
    )
