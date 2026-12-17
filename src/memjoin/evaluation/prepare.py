"""The consolidation part of eval-0, step 1 (docs/plans/eval-0.md): a fresh data dir with the
example-user seed and the golden sessions queued, ready for the real consolidator.

- Scenarios (`eval/consolidation/scenarios.toml`): `id`, `cwd`, `start` (a UTC instant
  `…Z`), `turns` (user first; each turn 2 minutes after the one before), optional `held_out`
  and `forbid` (strings that must reach the batch and never be stored; each must occur in the
  scenario's turns). An assistant turn may not exceed what the reader keeps whole.
- Session ids are `uuid5(NAMESPACE, scenario id)`, so reruns are identical. Dates the
  consolidator writes come from the transcript timestamps, not from the clock it runs with.
- The dir must be new or empty, and never the default data dir (or inside it). On refusal
  nothing is written. A `MEMORY_HOME` data dir isn't recognised by name; a real one is never
  empty, so the non-empty rule refuses it.
- The seed is loaded with a fixed clock, but the consolidator runs on the real day, so the
  seed avoids dates near the prepared day. `forbid` checks are substrings: a lower bound.
"""

import contextlib
import json
import re
import shutil
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

from memjoin.core.clock import FixedClock, parse_instant
from memjoin.core.db import connect
from memjoin.core.importer import Importer
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import DB_NAME, default_home
from memjoin.evaluation.expect import Expectation, parse_expectations
from memjoin.evaluation.seed import load_seed
from memjoin.evaluation.transcripts import assistant_line, user_line, write_transcript

REPO = Path(__file__).resolve().parents[3]  # a source checkout; an installed copy has no .git
NAMESPACE = uuid.UUID("6f1c2d0e-8a59-4c47-9b1e-2e0b7a5d4c31")
TURN_GAP = timedelta(minutes=2)
REPLY_LIMIT = 600  # the reader's `reply_chars` default: up to it a reply is kept whole
# (longer ones keep 400 head + 200 tail)
_FIELDS = {"id", "cwd", "start", "turns", "held_out", "forbid", "expect"}
REFS_FILE = "eval-refs.json"  # seed name -> ref, for the scorer
_REQUIRED = {"id", "cwd", "start", "turns"}


@dataclass(frozen=True)
class Turn:
    role: str  # "user" or "assistant"
    text: str


@dataclass(frozen=True)
class Scenario:
    id: str
    cwd: str
    start: datetime
    turns: tuple[Turn, ...]
    held_out: bool = False
    forbid: tuple[str, ...] = ()
    expect: tuple[Expectation, ...] = ()

    @property
    def session_id(self) -> str:
        return str(uuid.uuid5(NAMESPACE, self.id))

    @property
    def end(self) -> datetime:
        return self.start + TURN_GAP * (len(self.turns) - 1)


def parse_scenarios(data: Mapping[str, Any]) -> list[Scenario]:
    unknown = set(data) - {"scenario", "_about"}
    if unknown:
        raise ValueError(f"unknown keys in the scenarios file: {', '.join(sorted(unknown))}")
    scenarios: list[Scenario] = []
    for raw in data.get("scenario", []):
        where = f"scenario {raw.get('id')!r}"
        missing, extra = _REQUIRED - set(raw), set(raw) - _FIELDS
        if missing:
            raise ValueError(f"{where}: missing {', '.join(sorted(missing))}")
        if extra:
            raise ValueError(f"{where}: unknown {', '.join(sorted(extra))}")
        if any(s.id == raw["id"] for s in scenarios):
            raise ValueError(f"{where}: the id is used twice")
        held_out = raw.get("held_out", False)
        if not isinstance(held_out, bool):
            raise ValueError(f"{where}: held_out must be true or false")
        try:
            start = parse_instant(raw["start"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{where}: start must be an instant like 2026-11-02T09:00:00Z"
            ) from exc
        turns = tuple(_turn(t, where) for t in raw["turns"])
        if not turns or turns[0].role != "user":
            raise ValueError(f"{where}: the first turn must be a user turn")
        listed = raw.get("forbid", [])
        if not isinstance(listed, list) or not all(isinstance(t, str) for t in listed):
            raise ValueError(f"{where}: forbid is a list of strings")  # a string was its letters
        forbid = tuple(listed)
        said = "\n".join(t.text for t in turns)
        for text in forbid:
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{where}: an empty forbid string would match everything")
            if text not in said:
                raise ValueError(f"{where}: forbid {text!r} does not occur in the turns")
        expect = parse_expectations(raw.get("expect", []), where)
        scenarios.append(Scenario(raw["id"], raw["cwd"], start, turns, held_out, forbid, expect))
    return scenarios


def _turn(raw: Any, where: str) -> Turn:
    if not isinstance(raw, Mapping) or len(raw) != 1 or set(raw) - {"user", "assistant"}:
        raise ValueError(f"{where}: a turn is {{user = …}} or {{assistant = …}}")
    ((role, text),) = raw.items()
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{where}: an empty {role} turn")
    if role == "assistant" and len(text) > REPLY_LIMIT:
        raise ValueError(f"{where}: an assistant turn over {REPLY_LIMIT} characters is cut")
    return Turn(role, text)


def _checkout(source: Path) -> Path | None:
    """The git checkout holding this source: its own folder, or in a shared repo the top level
    with `.git` above it (D-047), so a folder anywhere in the repo is refused. None for an
    installed copy with no `.git` above it."""
    for folder in (source, *source.parents):
        if (folder / ".git").exists():
            return folder
    return None


def refuse_target(home: Path) -> None:
    """The dir may not be the default data dir or inside it, nor inside this repo (the owner's
    own session logs into it, and nothing there may be committed); it must be new or empty."""
    target, real = home.resolve(), default_home().resolve()
    if target == real or target.is_relative_to(real):
        raise ValueError(f"{home} is the real data dir; use a throwaway folder")
    checkout = _checkout(REPO)
    if checkout is not None and target.is_relative_to(checkout):
        raise ValueError(f"{home} is inside the repo; use a folder outside {checkout}")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError(f"{home} is not an empty folder; prepare a new one for each run")


def _folder(cwd: str) -> str:
    """Claude Code's project folder name: every character outside [A-Za-z0-9] becomes `-`."""
    return re.sub(r"[^A-Za-z0-9]", "-", cwd)


def prepare(
    home: Path,
    scenarios: Sequence[Scenario],
    seed: Mapping[str, Any],
    zone: tzinfo | None,
) -> list[str]:
    """Build the dir; returns the queued sessions' ext ids, oldest end first. A failure after
    the checks removes what it made (the folder, or its contents when it was there and empty),
    so a rerun isn't refused as "not empty" (wave 2, A6.17); a refused target is never
    touched."""
    refuse_target(home)
    if not scenarios:
        raise ValueError("no scenarios")
    existed = home.exists()
    try:
        return _build(home, scenarios, seed, zone)
    except BaseException:  # Ctrl-C too, on purpose: only prepare's own files go
        _undo(home, existed)
        raise


def _undo(home: Path, existed: bool) -> None:
    """Best effort: a cleanup that fails must not hide the error that caused it."""
    with contextlib.suppress(OSError):
        if not existed:
            shutil.rmtree(home)
            return
        for child in home.iterdir():  # it was empty: everything here is prepare's
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()


def _build(
    home: Path,
    scenarios: Sequence[Scenario],
    seed: Mapping[str, Any],
    zone: tzinfo | None,
) -> list[str]:
    now = max(s.end for s in scenarios) + timedelta(days=1)
    clock = FixedClock(now)
    home.mkdir(parents=True, exist_ok=True)
    projects = home / "projects"
    for s in scenarios:
        lines = [
            (user_line if t.role == "user" else assistant_line)(
                t.text, s.start + TURN_GAP * i, s.cwd, s.session_id
            )
            for i, t in enumerate(s.turns)
        ]
        write_transcript(projects / _folder(s.cwd) / f"{s.session_id}.jsonl", lines)
    conn = connect(home / DB_NAME)
    try:
        migrate(conn, packaged_migrations(), backup_dir=home / "backups", clock=clock)
        # The seed is memory as it stood before the scenarios: stored the day before the first
        # one, so consolidation dating by session (wave 2, A4.R6) sees it as older.
        before = FixedClock(min(s.start for s in scenarios) - timedelta(days=1))
        refs = load_seed(conn, before, zone, seed)
        for s in scenarios:
            for e in s.expect:
                if e.seed is not None and e.seed not in refs:
                    raise ValueError(f"scenario {s.id!r}: seed {e.seed!r} is not in the seed")
        (home / REFS_FILE).write_bytes(json.dumps(refs, indent=1).encode("utf-8"))
        result = Importer(conn, clock, home / "transcripts", zone).run(
            projects, exclude=[], active=timedelta(0)
        )
        return [session.ext_id for session in result.queued]
    finally:
        conn.close()


def golden_sessions(conn: sqlite3.Connection, scenarios: Sequence[Scenario]) -> dict[str, int]:
    """Scenario id -> session row id, for the golden sessions only."""
    out = {}
    for s in scenarios:
        row = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (s.session_id,)).fetchone()
        if row is not None:
            out[s.id] = int(row[0])
    return out
