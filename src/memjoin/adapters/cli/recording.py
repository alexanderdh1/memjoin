"""What a hook stores (plan 0015, slice 1): `see` turns a payload into plain data, `record`
does every write of the five events from that data, and `record_shown` logs what Claude got.

Where a step's effects outside the database go (logs, notices, the sweep's stamp) is a
`places.Place`: at once on this machine, or collected when another PC's hook is applied.

Apart from showing (`showing.py`, reads only), so that a PC can send what its hooks saw and the
server can run this same code on it. So `record` takes nothing from the environment: what it
needs of the PC is in `Seen`. It still reads the session's transcript, so the same `Seen` gives
the same rows only while that file says the same: the place bounds it (`transcript_end`).

Stdlib and `memjoin.core` only. Each step that fails costs only itself: `Place.failed`.
"""

import sqlite3
from dataclasses import dataclass
from datetime import tzinfo
from pathlib import Path
from typing import Any

from memjoin.adapters.cli.places import Jobs, Local, Notice, Place
from memjoin.adapters.cli.showing import Shown
from memjoin.core.clock import Clock, FixedClock, local_date
from memjoin.core.injections import record_injection
from memjoin.core.marker import Marker, parse_marker
from memjoin.core.modes import ModeRefused, apply_mode
from memjoin.core.paths import UNTIMED_NOTE
from memjoin.core.sessions import (
    DAILY_CHECKPOINT,
    Session,
    Sessions,
    StartSource,
    is_hand_back,
)
from memjoin.core.tasks import Tasks, apply_marker_tasks, apply_turn_lines
from memjoin.core.transcript_end import Upto

FAILURE_WINDOW_S = 1  # a failed turn's reply window: the wait for the user counts nothing


@dataclass(frozen=True)
class Seen:
    """What one hook saw, as plain data. The prompt's text is not in it: only whether Claude
    Code wrote that prompt itself (`hand_back`)."""

    event: str
    ext_id: str
    # The event's folder: the card's at SessionStart, else only the fallback for a session
    # row first created by this event. Project scope after start uses the row's own `cwd`.
    cwd: str = ""
    transcript_src: str | None = None
    user_home: str | None = None  # for a mode switch's too-broad check
    source: StartSource = StartSource.STARTUP
    model: str | None = None
    hand_back: bool = False
    message: str | None = None  # the reply's last text; None after a failed turn
    reason: str = "other"
    subagent: bool = False


def see(event: str, payload: dict[str, Any], user_home: str | None) -> Seen:
    """The payload's fields, with today's fallback for each one missing or of another type."""

    def text(name: str) -> str | None:
        value = payload.get(name)
        return value if isinstance(value, str) else None

    try:
        source = StartSource(str(payload.get("source")))
    except ValueError:
        source = StartSource.STARTUP  # a source from a newer Claude Code still gets the card
    prompt = text("prompt")
    return Seen(
        event=event,
        ext_id=payload["session_id"],
        cwd=text("cwd") or "",
        transcript_src=text("transcript_path") or None,
        user_home=user_home,
        source=source,
        model=text("model"),
        hand_back=prompt is not None and is_hand_back(prompt),
        # StopFailure's `last_assistant_message` is the error text: never read as a reply
        message=None if event == "StopFailure" else text("last_assistant_message"),
        reason=text("reason") or "other",
        subagent=bool(payload.get("agent_id")),
    )


def record(
    seen: Seen,
    conn: sqlite3.Connection,
    home: Path,
    clock: FixedClock,
    zone: tzinfo | None,
    place: Place | None = None,
) -> Jobs:
    """Store one event; returns the detached jobs it asks for."""
    place = place or Local(home, clock)
    sessions = Sessions(conn, clock, zone, device=place.device, transcript=place.transcript)
    if seen.event == "SessionStart":
        sessions.start(
            seen.ext_id,
            cwd=seen.cwd,
            transcript_src=seen.transcript_src,
            source=seen.source,
            model=seen.model,
        )
        # After a compaction the transcript is copied again (it may have lagged at PreCompact);
        # every other start sweeps orphans.
        compact = seen.source is StartSource.COMPACT
        return [["_copy" if compact else "_sweep", seen.ext_id]]
    if seen.event == "UserPromptSubmit":
        sessions.prompt(
            seen.ext_id,
            cwd=seen.cwd,
            transcript_src=seen.transcript_src,
            hand_back=seen.hand_back,
        )
        try:  # a turn left without a Stop is bounded now: tasks ended in it (wave 2, A3.R2)
            tasks = Tasks(conn, clock, zone, home / "transcripts", ends=place.ends(seen.ext_id))
            tasks.settle_unclosed(sessions.get(seen.ext_id).id)
        except Exception as exc:
            place.failed("UserPromptSubmit", "settle", exc)
        return []
    if seen.event in ("Stop", "StopFailure"):
        return _stop(seen, sessions, conn, home, clock, zone, place)
    if seen.event == "PreCompact":
        # The checkpoint (slice 6b): a session that never ends is still consolidated. The copy
        # runs either way (the file keeps growing; `_copy` skips a forgotten session).
        try:
            sessions.checkpoint(seen.ext_id, cwd=seen.cwd, transcript_src=seen.transcript_src)
        except Exception as exc:
            place.failed("PreCompact", "checkpoint", exc)
        return [["_copy", seen.ext_id]]
    if seen.event == "SessionEnd":
        sessions.end(
            seen.ext_id, reason=seen.reason, cwd=seen.cwd, transcript_src=seen.transcript_src
        )
        try:
            place.clear_notices(sessions.get(seen.ext_id).id)  # no next prompt to tell
        except Exception as exc:
            place.failed("SessionEnd", "tasks", exc)
        # the spans close in the detached job: that reads transcripts, which could pass this
        # hook's short timeout (wave 2, A2.5); the sweep closes any it leaves open
        return [["_end", seen.ext_id]]
    raise ValueError("unknown hook event")


def _stop(
    seen: Seen,
    sessions: Sessions,
    conn: sqlite3.Connection,
    home: Path,
    clock: FixedClock,
    zone: tzinfo | None,
    place: Place,
) -> Jobs:
    # StopFailure fires instead of Stop when the turn ends on an API error (wave 2, A3.15): no
    # marker, and a 1 s reply window, so the time until the user is back (a `/login`) counts
    # nothing. A subagent's failure doesn't end the main turn.
    event, ext_id = seen.event, seen.ext_id
    failed = event == "StopFailure"
    if failed and seen.subagent:
        return []
    # The marker first: its `wait` is this stop's reply window. A marker that fails to parse
    # costs only itself; the stop is written either way, before any task segment, so a `done`
    # counts the turn it ends.
    marker = None
    try:
        if seen.message is not None:
            marker = parse_marker(seen.message, today=local_date(clock.now(), zone))
    except Exception as exc:
        place.failed(event, "marker", exc)
    window = marker.wait * 60 if marker is not None and marker.wait is not None else None
    if failed:
        window = FAILURE_WINDOW_S
    sessions.stop(ext_id, cwd=seen.cwd, transcript_src=seen.transcript_src, window_s=window)
    if sessions.get(ext_id).forgotten_at is not None:
        return []  # forgotten: no task, no mode, nothing stored
    tasks = Tasks(conn, clock, zone, home / "transcripts", ends=place.ends(ext_id))
    # The start line (cycle 18b) and the mid-turn task lines (plan 0012), before the reply's
    # last line, so `task+` there and `task done` at the end make one task, and a turn that
    # chains cycles makes one task each. It costs only itself.
    try:
        session = sessions.get(ext_id)
        transcript = place.transcript
        if place.device is None and seen.transcript_src:
            transcript = Upto(Path(seen.transcript_src))
        notes = apply_turn_lines(
            tasks,
            transcript.path if transcript is not None else None,
            end=transcript.end if transcript is not None else None,
            session_id=session.id,
            today=local_date(clock.now(), zone),
            last=seen.message,
            on_refused_end=lambda: place.notice(Notice.REFUSED_END, session.id),
        )
        place.marker_notes(notes)
    except Exception as exc:
        place.failed(event, "start-line", exc)  # one token: doctor (A6.R2)
    if marker is not None:
        try:
            session = sessions.get(ext_id)  # its own folder, not the event's
            _apply_marker(marker, session, tasks, conn, clock, zone, seen.user_home, place)
        except Exception as exc:
            place.failed(event, "marker", exc)
    try:  # a task ended during this turn (`fix t7 end`) gets the turn now (wave 2, A3.3)
        tasks.settle_turn(sessions.get(ext_id).id)
    except Exception as exc:
        place.failed(event, "settle", exc)
    # 10+ min of work and no task open (owner, 2026-11-17): told at the next prompt, so a
    # missed start line shows at once; after the task steps, so their tasks count.
    try:
        session_id = sessions.get(ext_id).id
        if tasks.untimed_turn(session_id):
            place.notice(Notice.UNTIMED, session_id)
            place.marker_notes([UNTIMED_NOTE])
    except Exception as exc:
        place.failed(event, "untimed", exc)
    # The daily check (slice 6b): last, so a failure costs only itself; copy if it queued.
    jobs: Jobs = []
    try:
        if sessions.checkpoint(
            ext_id,
            cwd=seen.cwd,
            transcript_src=seen.transcript_src,
            older_than=DAILY_CHECKPOINT,
        ):
            jobs.append(["_copy", ext_id])
    except Exception as exc:
        place.failed(event, "checkpoint", exc)
    try:
        jobs += place.daily_sweep(ext_id)
    except Exception as exc:
        place.failed(event, "sweep", exc)
    return jobs


def record_shown(shown: Shown, ext_id: str, conn: sqlite3.Connection, clock: Clock) -> None:
    """Log what was put into the session's context."""
    record_injection(
        conn,
        clock,
        session_id=Sessions(conn, clock, None).get(ext_id).id,
        source=shown.source,
        text=shown.text,
        tokens=shown.tokens,
        refs=list(shown.refs),
        truncated=shown.truncated,
    )


def _apply_marker(
    marker: Marker,
    session: Session,
    tasks: Tasks,
    conn: sqlite3.Connection,
    clock: FixedClock,
    zone: tzinfo | None,
    user_home: str | None,
    place: Place,
) -> None:
    """Apply the reply's marker (design chunk 8): the mode first, then the task segments, each
    on its own. What wasn't acted on goes to `logs/markers.log` as first words and lengths
    only: segments can hold task titles."""
    notes = []
    if marker.mode is not None:
        applied = apply_mode(
            conn,
            clock,
            zone,
            marker.mode,
            cwd=session.cwd,
            session_id=session.id,
            user_home=user_home,
        )
        if applied is None:
            notes.append(f"skipped: mode {marker.mode.mode}")
        elif isinstance(applied, ModeRefused):
            notes.append(f"refused: mode {applied.mode} (broad folder)")
            place.notice(Notice.REFUSED_MODE, session.id)
    if marker.tasks:
        notes += apply_marker_tasks(
            tasks,
            marker.tasks,
            session_id=session.id,
            on_refused_end=lambda: place.notice(Notice.REFUSED_END, session.id),
        )
    if marker.ignored:
        notes.append(
            "ignored: " + " ".join(f"{(s.split() or ['?'])[0]}:{len(s)}" for s in marker.ignored)
        )
    place.marker_notes(notes)
