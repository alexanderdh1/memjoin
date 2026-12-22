"""A made-up day of hooks on one or two PCs, and what a database holds after it: shared by the
tests that send it to the server in different ways (plan 0015)."""

import json
import os
import random
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from memjoin.adapters.cli import hook
from memjoin.adapters.cli.recording import Seen, record, see
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.devices import Devices
from memjoin.core.migrate import migrate, packaged_migrations

NOW = datetime(2026, 12, 15, 12, tzinfo=UTC)
PUSH = '[memory]\ndelivery = "push"\n'  # so a test that expects no records can fail
LATER = FixedClock(NOW + timedelta(days=3))  # when the server gets it
CWD = "/home/example/code/plot-app"
USER = "/home/example"
PC, LAPTOP = "outbox-pc", "outbox-laptop"
OFFSET = 60
DAYS, TURNS = range(3), 35


def data_home(home: Path) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    home.chmod(0o700)  # as `memjoin init` makes it: doctor checks the mode
    (home / "transcripts").mkdir()
    with closing(connect(home / "memory.db")) as conn:
        migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
        devices = Devices(conn, FixedClock(NOW))
        devices.add(PC, "pc")
        devices.add(LAPTOP, "laptop")
    (home / "config.toml").write_text('[time]\nzone = "Etc/GMT-1"\n' + PUSH, encoding="utf-8")
    return home


def at(minute: float) -> datetime:
    return NOW + timedelta(minutes=minute)


def stamp(when: datetime) -> str:
    return when.isoformat().replace("+00:00", "Z")


def user(text: str, when: datetime) -> dict[str, Any]:
    return {"type": "user", "timestamp": stamp(when), "message": {"role": "user", "content": text}}


def reply(text: str, when: datetime, stop: str | None = None) -> dict[str, Any]:
    content = [{"type": "text", "text": text}]
    message = {"role": "assistant", "stop_reason": stop, "content": content}
    return {"type": "assistant", "timestamp": stamp(when), "message": message}


def question(number: int, asked: datetime, answered: datetime) -> list[dict[str, Any]]:
    """Claude waits for the user inside a turn: over 10 minutes, the rest is no work time."""
    use = {"type": "tool_use", "id": f"q{number}", "name": "AskUserQuestion", "input": {}}
    result = {"type": "tool_result", "tool_use_id": f"q{number}", "content": "yes"}
    return [
        {"type": "assistant", "timestamp": stamp(asked), "message": {"content": [use]}},
        {"type": "user", "timestamp": stamp(answered), "message": {"content": [result]}},
    ]


def lines(*entries: dict[str, Any]) -> list[str]:
    return [json.dumps(entry) + "\n" for entry in entries]


# --- one made-up day, stored both ways ---


@dataclass(frozen=True)
class Step:
    outbox: str
    when: datetime
    seen: Seen
    new: list[str]  # the transcript's lines since the session's step before


REPLIES = [
    "Done.",
    'memjoin: task+ "A {n}" feature 20m\nstarting',
    "x\nmemjoin: task done",
    'x\nmemjoin: task done · task+ "B {n}" bugfix 15m',
    'x\nmemjoin: task+ "C {n}" reading 30m by:user',
    "x\nmemjoin: wait 30m",
    "x\nmemjoin: task pause",
    "memjoin: task t1 continue\ny",
    "x\nmemjoin: mode build",
    "x\nmemjoin: mode learn until 2026-12-20",
    "x\nmemjoin: nonsense here",
]


NO_GAPS = (20, 300)
GAPS = (*NO_GAPS, 2400, 9000, 9000, 7 * 3600, 26 * 3600, 8 * 24 * 3600)  # past the sweep's limits


def a_day(
    tmp_path: Path,
    seed: int,
    turns: int = TURNS,
    ids: tuple[str, ...] = ("s1", "s1", "s2", "s3"),
    gaps: tuple[int, ...] = GAPS,
    laptop: str = "",
) -> list[Step]:
    """Three sessions, the one named `laptop` on another PC, mixed: turns with task lines
    first, in the middle and last, waits, messages typed while Claude works, an Esc now and
    then, ends and resumes, and sessions and tasks left alone for hours or days."""
    rnd = random.Random(seed)
    now, steps = NOW, []
    going: set[str] = set()

    def step(ext_id: str, event: str, new: list[str], **payload: object) -> None:
        body = {"session_id": ext_id, "cwd": CWD, **payload}
        body["transcript_path"] = str(tmp_path / f"{ext_id}.jsonl")
        steps.append(Step(LAPTOP if ext_id == laptop else PC, now, see(event, body, USER), new))

    for n in range(turns):
        ext_id = rnd.choice(ids)
        now += timedelta(seconds=rnd.choice(gaps))
        if ext_id not in going:
            step(ext_id, "SessionStart", [], source=rnd.choice(["startup", "resume"]), model="m")
            going.add(ext_id)
        now += timedelta(seconds=7)
        step(ext_id, "UserPromptSubmit", [], prompt="go")
        new = lines(user("go", now))
        first = rnd.choice(REPLIES).format(n=n)
        now += timedelta(seconds=rnd.choice([30, 700]))
        new += lines(reply(first, now))
        if rnd.random() < 0.4:
            asked = now + timedelta(seconds=10)
            now = asked + timedelta(seconds=rnd.choice([60, 900]))
            new += lines(*question(n, asked, now))
        if rnd.random() < 0.4:
            now += timedelta(seconds=200)
            new += lines(reply(f'memjoin: task done · task+ "M {n}" feature 25m', now))
        now += timedelta(seconds=rnd.choice([40, 900]))
        if rnd.random() < 0.4:  # typed while Claude works: the turn goes on
            text = rnd.choice(["and this", "<task-notification>\n<task-id>x</task-id>"])
            step(ext_id, "UserPromptSubmit", new, prompt=text)
            new = lines(user(text, now))
            now += timedelta(seconds=rnd.choice([40, 900]))
        if rnd.random() < 0.2:  # an Esc: no Stop comes
            new += lines(user("[Request interrupted by user]", now))
            now += timedelta(seconds=3)
            step(ext_id, "UserPromptSubmit", new, prompt="go on")
            new = lines(user("go on", now))
            now += timedelta(seconds=60)
        last = rnd.choice(REPLIES).format(n=n)
        new += lines(reply(last, now, "end_turn"))
        now += timedelta(seconds=1)
        failed = rnd.random() < 0.1
        step(ext_id, "StopFailure" if failed else "Stop", new, last_assistant_message=last)
        if rnd.random() < 0.1:
            step(ext_id, "PreCompact", [])
        if rnd.random() < 0.15:
            now += timedelta(seconds=30)
            step(ext_id, "SessionEnd", [], reason="exit")
            going.discard(ext_id)
    return steps


def on_one_machine(home: Path, steps: list[Step]) -> None:
    """A real PC writes a transcript at the time of its step: the orphan sweep reads that
    time, and the real one would land inside these made-up days (they include today)."""
    for step in steps:
        src = Path(step.seen.transcript_src or "")
        with src.open("a", encoding="utf-8", newline="") as file:
            file.writelines(step.new)
        os.utime(src, (step.when.timestamp(), step.when.timestamp()))
        with closing(connect(home / "memory.db")) as conn:
            zone = timezone(timedelta(minutes=OFFSET))
            clock = FixedClock(step.when)
            for job, *args in record(step.seen, conn, home, clock, zone):
                hook._job(job, args, conn, home, clock)


def mislead(steps: list[Step]) -> None:
    """The path a PC names exists here too and says something else: nobody may read it."""
    for src in {step.seen.transcript_src for step in steps}:
        lie = [
            entry
            for m in range(0, 20_000, 10)
            for entry in (
                reply(f'memjoin: task+ "Lie {m}" admin 5m', at(m)),
                user("[Request interrupted by user]", at(m + 1)),
                *question(90_000 + m, at(m + 2), at(m + 9)),
            )
        ]
        Path(src or "").write_text("".join(lines(*lie)), encoding="utf-8")


def rows(home: Path) -> dict[str, list[dict[str, Any]]]:
    """Every row but what only a server has, and the uuids made at write time."""
    skip = ("devices", "applied", "injection_log", "sqlite_sequence")
    found = {}
    with closing(connect(home / "memory.db")) as conn:
        for (table,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE '%fts%'"
        ).fetchall():
            if table not in skip:
                found[table] = [
                    {k: v for k, v in dict(row).items() if k not in ("uuid", "device_id")}
                    for row in conn.execute(f"SELECT * FROM {table}")
                ]
    return found


def query(home: Path, sql: str) -> list[tuple[Any, ...]]:
    with closing(connect(home / "memory.db")) as conn:
        return [tuple(row) for row in conn.execute(sql)]


def log(home: Path, name: str) -> str:
    path = home / "logs" / name
    return path.read_text(encoding="utf-8") if path.exists() else ""
