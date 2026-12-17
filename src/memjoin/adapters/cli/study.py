"""`memjoin study-import FILE [--calendar FILE] [--write]` (study import cycle 6): a course
file from the study history, as a dry run (the default, nothing written) or written as one
consolidation run that `memjoin revert` undoes.

Stdlib and `memjoin.core` only. Stdout: the report (`report`); a file or calendar that can't
be read is one line on stderr, exit 1. The report names the user's own topics; refused rows
show only their rule, never their text.
"""

import re
import sqlite3
from collections.abc import Mapping
from datetime import tzinfo
from pathlib import Path
from typing import IO

from memjoin.core.checks import Field, scan
from memjoin.core.clock import Clock
from memjoin.core.errors import InvalidOperation
from memjoin.core.study_import import (
    Calendar,
    Imported,
    Planned,
    Records,
    Review,
    parse_calendar_file,
    plan_file,
    review,
    write_plan,
)


def run_study_import(
    *,
    conn: sqlite3.Connection,
    clock: Clock,
    file: Path,
    calendar_file: Path | None,
    write: bool,
    out: IO[str],
    err: IO[str],
    program: str | None = None,
    ongoing: bool = False,
    zone: tzinfo | None = None,
    sent: Mapping[str, str] | None = None,
) -> int:
    """`sent`: the contents of `file` and `calendar`, which are on a PC; nothing is read here
    then. By those names, as a path reads differently on another system."""

    def read(path: Path, name: str) -> str | None:
        if sent is None:
            return read_file(path, err)
        if (text := sent.get(name)) is None:
            err.write(f"the contents of {path} didn't come along\n")
        return text

    program_id = None
    if program is not None:
        match = _EPISODE.fullmatch(program)
        if match is None:
            err.write("--program: give the education episode's id, like e1\n")
            return 1
        program_id = int(match[1])
    text = read(file, "file")
    if text is None:
        return 1
    calendar: Calendar | None = None
    if calendar_file is not None:
        calendar_text = read(calendar_file, "calendar")
        if calendar_text is None:
            return 1
        try:
            calendar = parse_calendar_file(calendar_text)
        except ValueError as exc:
            err.write(f"{calendar_file}: {exc}\n")
            return 1
    plan = plan_file(text)
    try:
        if write:
            imported = write_plan(
                conn, plan, clock=clock, calendar=calendar, program=program_id,
                ongoing=ongoing, zone=zone,
            )  # fmt: skip
            out.write(report(imported.review, calendar is not None, imported))
        else:
            checked = review(
                conn, plan, now=clock.now(), calendar=calendar, program=program_id,
                ongoing=ongoing, zone=zone,
            )  # fmt: skip
            out.write(report(checked, calendar is not None))
    except InvalidOperation as exc:
        err.write(f"{exc}\n")
        return 1
    return 0


_EPISODE = re.compile(r"e?([1-9][0-9]*)")


MAX_LINES = 30  # per section; the counts stay exact
MAX_BYTES = 5_000_000  # a course file is far smaller; anything bigger is the wrong file


def report(checked: Review, has_calendar: bool, imported: Imported | None = None) -> str:
    """The dry run's report, or the write's with `imported`; empty sections are left out and
    each is cut at `MAX_LINES` with a marker. A refused row shows its rule only."""
    plan = checked.plan
    lines = [" · ".join(_head(checked, has_calendar, imported))]
    if imported is not None:
        scanned = list(imported.refusals)
    else:
        scanned = [(f.line, f.rule or "") for f in checked.flags if f.reason == "refused"]
    refused = sorted([(r.line, r.rule) for r in plan.rejected] + scanned)
    exams = checked.records.exams_held
    if imported is not None and imported.records_refused:
        exams = len(plan.exams)
    rows = [f"{len(checked.targets)} to write"]
    if exams:
        rows.append(f"{exams} exam{'' if exams == 1 else 's'} held for later")
    if refused:
        rows.append(f"{len(refused)} refused")
    lines.append("rows: " + ", ".join(rows))
    _listed(lines, "refused", [f"line {n} {rule}" for n, rule in refused])
    left_out = [f for f in checked.flags if f.reason not in ("refused", "outside_semester")]
    warned = [f for f in checked.flags if f.reason == "outside_semester"]
    _listed(lines, "left out", [f"line {f.line} {f.reason}" for f in left_out])
    _listed(lines, "warnings", [f"line {f.line} {f.reason}" for f in warned])
    if checked.new_domains:
        new = _cut(list(checked.new_domains))
        held = _cut(list(checked.held_domains)) or ["none"]
        lines.append(f"new domains: {', '.join(new)} · held: {', '.join(held)}")
    concepts = []
    for c in checked.new_concepts:
        numbers = ", ".join(str(n) for n in c.lines)
        line = f"- {c.domain}: {c.name} · {c.level or 'none'} · line"
        line += f"{'s' if len(c.lines) > 1 else ''} {numbers}"
        if c.near:
            line += " · near: " + "; ".join(c.near)
        concepts.append(line + _not_added(c.taken, c.too_long))
    _block(lines, "new concepts", concepts)
    names = []
    for n in checked.name_changes:
        line = f"- {n.domain}: {n.name}"
        if n.aliases:
            line += " · aliases " + ", ".join(n.aliases)
        if n.keywords:
            line += " · keywords " + ", ".join(n.keywords)
        names.append(line + _not_added(n.taken, n.too_long))
    _block(lines, "names to add", names)
    lines.append("records: " + _records(checked.records, written=imported is not None))
    _block(
        lines,
        "level changes",
        [
            f"- {c.domain}: {c.name} · {c.before or 'none'} → {c.after or 'none'}"
            for c in checked.level_changes
        ],
    )
    lines.append(_last(checked, imported))
    return "\n".join(lines) + "\n"


def _head(checked: Review, has_calendar: bool, imported: Imported | None) -> list[str]:
    plan = checked.plan
    if plan.course is None:
        what = "no valid rows"
    elif any(scan(Field.TITLE, plan.course)):
        what = "the course name is refused by the write scan"
    elif plan.semester is None:
        what = f"{plan.course} · {'project' if plan.has_project else 'no semester'}"
    else:
        what = f"{plan.course}, semester {plan.semester}"
    head = [f"study import · {what}"]
    if imported is None:
        head.append("dry run, nothing written")
    elif imported.run_id is not None:
        head.append(f"written as r{imported.run_id}")
    else:
        head.append("nothing to write")
    if not has_calendar and plan.semester is not None:
        head.append("no calendar: semesters not checked")
    return head


def _records(records: Records, *, written: bool = False) -> str:
    """The file's episodes and exam fact, new or kept, on one line; or why none are written."""
    if records.held is not None:
        return f"held ({records.held})"
    parts = [_planned(p) for p in (records.semester, records.course) if p is not None]
    if records.course is not None and records.course.elsewhere:
        ids = ", ".join(f"e{i}" for i in records.course.elsewhere)
        parts.append(f"same title elsewhere: {ids} (not reused)")
    exam = records.exam
    if exam is not None:
        if exam.fact_id is not None:
            parts.append(f"fact f{exam.fact_id} (kept)")
        else:
            parts.append(f"new fact: {exam.text} ({exam.on.isoformat()})")
    if records.note is not None and not written:  # a written episode is final: no hint
        parts.append(records.note)
    return " · ".join(parts)


def _planned(planned: Planned) -> str:
    if planned.episode_id is not None:
        return f"{planned.title} e{planned.episode_id} (kept)"
    under = f" under e{planned.under}" if planned.under is not None else ""
    start = planned.valid_from.isoformat() if planned.valid_from else "?"
    end = planned.valid_to.isoformat() if planned.valid_to else "ongoing"
    return f"new {planned.title}{under} ({start} → {end})"


def _new_records(records: Records) -> tuple[int, int]:
    """(episodes, facts) the write would make."""
    planned = (records.semester, records.course)
    episodes = sum(p is not None and p.episode_id is None for p in planned)
    facts = int(records.exam is not None and records.exam.fact_id is None)
    return episodes, facts


def _last(checked: Review, imported: Imported | None) -> str:
    if imported is None:
        would = _counted(
            len(checked.targets),
            len(checked.new_concepts),
            len(checked.new_domains),
            *_new_records(checked.records),
        )
        return f"would add {would} · write with --write, undo with memjoin revert"
    if imported.run_id is None:
        return "nothing written"
    done = [
        "wrote "
        + _counted(
            imported.evidence,
            imported.concepts,
            imported.domains,
            imported.episodes,
            imported.facts,
        )
    ]
    if imported.records_refused:
        done.append("records refused by the write scan")
    if imported.refused:
        done.append(f"{imported.refused} refused by the write scan")
    if imported.names_added:
        word = "name" if imported.names_added == 1 else "names"
        done.append(f"{imported.names_added} {word} added")
    if imported.names_not_added:
        rows_word = "row's" if imported.names_not_added == 1 else "rows'"
        done.append(f"{imported.names_not_added} {rows_word} names not added (taken or too long)")
    done.append(f"undo: memjoin revert r{imported.run_id}")
    return " · ".join(done)


def _not_added(taken: tuple[str, ...], too_long: tuple[str, ...]) -> str:
    """The names a concept doesn't get: an alias of another concept, a keyword past the limit."""
    text = ""
    if taken:
        text += " · taken: " + ", ".join(taken)
    if too_long:
        text += " · too long: " + ", ".join(too_long)
    return text


def _cut(items: list[str]) -> list[str]:
    if len(items) <= MAX_LINES:
        return items
    return [*items[:MAX_LINES], f"… {len(items) - MAX_LINES} more"]


def _listed(lines: list[str], title: str, items: list[str]) -> None:
    if items:
        lines.append(f"{title}: " + ", ".join(_cut(items)))


def _block(lines: list[str], title: str, items: list[str]) -> None:
    if items:
        lines.append(f"{title}:")
        lines.extend(_cut(items))


def _counted(evidence: int, concepts: int, domains: int, episodes: int = 0, facts: int = 0) -> str:
    text = (
        f"{evidence} evidence, {concepts} concept{'' if concepts == 1 else 's'}, "
        f"{domains} domain{'' if domains == 1 else 's'}"
    )
    if episodes:
        text += f", {episodes} episode{'' if episodes == 1 else 's'}"
    if facts:
        text += f", {facts} fact{'' if facts == 1 else 's'}"
    return text


def read_file(path: Path, err: IO[str]) -> str | None:
    try:
        if path.stat().st_size > MAX_BYTES:
            err.write(f"can't read {path} (over {MAX_BYTES // 1_000_000} MB)\n")
            return None
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        why = "not UTF-8" if isinstance(exc, UnicodeDecodeError) else type(exc).__name__
        err.write(f"can't read {path} ({why})\n")
        return None
