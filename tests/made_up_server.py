"""`memjoin serve` for tests that need a PC's other end: real, but in a thread."""

import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from made_up_days import LATER
from memjoin.adapters.cli.main import runner
from memjoin.adapters.cli.sending import Link, Unreachable
from memjoin.adapters.cli.serving import Runner, serve
from memjoin.adapters.cli.wire import read_message, to_line
from memjoin.core.auto import LLMProvider
from memjoin.core.clock import FixedClock

Jobs = list[list[str]]


class Server:
    """`memjoin serve` in a thread. `breaks`: for each message of all contacts together,
    whether the line breaks before it ("out"), or after the server's work ("back")."""

    def __init__(self, home: Path, name: str = "pc", clock: FixedClock = LATER) -> None:
        self.home, self.name, self.clock = home, name, clock
        self.breaks: dict[int, str] = {}
        self.said: list[dict[str, Any]] = []  # by the PC
        self.contacts = 0
        self.jobs: Jobs = []
        self.before: Callable[[dict[str, Any]], None] = lambda message: None
        self.llm: LLMProvider | None = None
        self.find_command: Callable[[str], str | None] = lambda name: f"/bin/{name}"
        self.knows_commands = True

    def run(self) -> Runner | None:
        """The user's commands, as `memjoin serve` does them."""
        if not self.knows_commands:
            return None
        none = {"MEMORY_HOME": str(self.home), "SYSBACKUP_HOME": str(self.home / "none")}
        return runner(
            env=none,
            cwd=str(self.home),
            git=None,
            clock=self.clock,
            find_command=self.find_command,
            llm=self.llm,
        )

    def connect(self) -> Link:
        self.contacts += 1
        return _Talk(self)


class _Talk:
    def __init__(self, server: Server) -> None:
        self._server = server
        read, write = os.pipe()
        there_in, self._out = os.fdopen(read, "rb"), os.fdopen(write, "wb")
        read, write = os.pipe()
        self._reader, there_out = os.fdopen(read, "rb"), os.fdopen(write, "w", newline="")

        def run() -> None:
            with there_in, there_out as out:
                jobs, commands = server.jobs.append, server.run()
                serve(there_in, out, server.home, server.name, server.clock, jobs, run=commands)

        self._thread = threading.Thread(target=run)
        self._thread.start()

    def ask(self, message: dict[str, Any]) -> dict[str, Any]:
        server = self._server
        server.before(message)
        server.said.append(message)
        how = server.breaks.get(len(server.said))
        if how == "out":
            raise Unreachable("broken")
        self._out.write(to_line(message).encode())
        self._out.flush()
        answer = read_message(self._reader)
        if answer is None or how == "back":
            raise Unreachable("broken")
        return answer

    def close(self) -> None:
        self._out.close()
        self._thread.join()
        self._reader.close()
