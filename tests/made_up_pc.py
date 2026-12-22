"""A made-up PC whose memory is on a server (`made_up_server`), and one machine to compare it
with: both run the real hook."""

import io
import json
from contextlib import closing
from pathlib import Path
from typing import Any

from made_up_days import CWD, NOW, PUSH, at, data_home
from made_up_days import lines as lines_of
from made_up_server import Server
from memjoin.adapters.cli import client, hook
from memjoin.adapters.cli.sending import send
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.outbox import open_outbox

FACTS = ["keeps a walrus diary", "prefers CSV export", "plays chess on mondays"]
SERVER = '[server]\nhost = "srv-memjoin"\n'


def remember(home: Path, *texts: str) -> None:
    with closing(connect(home / "memory.db")) as conn:
        memory = Memory(conn, FixedClock(NOW), None)
        for text in texts:
            stated = Provenance(Source.STATED)
            memory.add_fact(text, category=Category.OTHER, confidence=0.9, provenance=stated)


class PC:
    """The real hook; its sender runs at once, or not at all (`online`)."""

    def __init__(self, tmp_path: Path, server: Server) -> None:
        self.home, self.server, self.tmp_path = tmp_path / "pc", server, tmp_path
        self.home.mkdir(mode=0o700)  # as `memjoin init --server` makes it
        (self.home / "config.toml").write_text(SERVER + PUSH, encoding="utf-8")
        self.online, self.jobs = True, 0  # `jobs`: how often a sender was started

    def spawn(self, job: list[str]) -> None:
        assert job == ["_send", "-"]
        self.jobs += 1
        if self.online:
            self.deliver()

    def deliver(self, minute: float = 100) -> None:
        clock, repos = FixedClock(at(minute)), lambda: client.repos(self.home, None)
        send(self.home, clock, self.server.connect, lambda s: None, repos)

    def hook(self, event: str, minute: float, ext_id: str = "s1", **fields: Any) -> str:
        """What Claude gets."""
        body = {"session_id": ext_id, "cwd": CWD, **fields}
        body.setdefault("transcript_path", str(self.tmp_path / f"{ext_id}.jsonl"))
        out = io.StringIO()
        hook.main(
            [event],
            stdin=json.dumps(body).encode(),
            stdout=out,
            env={"MEMORY_HOME": str(self.home), "SYSBACKUP_HOME": str(self.tmp_path / "none")},
            now=at(minute),
            spawn=self.spawn,
        )
        if not out.getvalue():
            return ""
        return str(json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"])

    def says(self, ext_id: str, *entries: dict[str, Any]) -> None:
        with (self.tmp_path / f"{ext_id}.jsonl").open("a", encoding="utf-8", newline="") as file:
            file.writelines(lines_of(*entries))

    def errors(self) -> list[str]:
        log = self.home / "logs" / "hook-errors.log"
        return [x.split(" ", 1)[1] for x in log.read_text().splitlines()] if log.exists() else []

    def items(self, kind: str) -> list[tuple[Any, ...]]:
        with closing(open_outbox(self.home, FixedClock(NOW))) as conn:
            sql = "SELECT status, body FROM items WHERE kind = ?"
            return [(row[0], json.loads(row[1])) for row in conn.execute(sql, (kind,))]


class OneMachine(PC):
    """The same hooks on a machine that keeps its memory itself; a job runs at once."""

    def __init__(self, tmp_path: Path) -> None:
        self.home, self.tmp_path = data_home(tmp_path / "one"), tmp_path
        self._now = at(0)

    def spawn(self, job: list[str]) -> None:
        env = {"MEMORY_HOME": str(self.home), "SYSBACKUP_HOME": str(self.tmp_path / "none")}
        hook.main(job, stdin=b"", stdout=io.StringIO(), env=env, now=self._now, spawn=self.spawn)

    def hook(self, event: str, minute: float, ext_id: str = "s1", **fields: Any) -> str:
        self._now = at(minute)
        return super().hook(event, minute, ext_id, **fields)
