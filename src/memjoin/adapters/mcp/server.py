"""The memjoin MCP server: Claude's own requests (design chunk 8, "MCP tools").

Thin: parse arguments, call `memjoin.core`, answer within a hard token budget. Every call
opens the database, works and closes it, and reads `MEMORY_HOME` at that moment. It never
migrates (SessionStart and `memjoin migrate` do) and never creates files.

Writes are linked to the Claude Code session in `CLAUDE_CODE_SESSION_ID` only while that
session is open, and only then is each answer (or error) logged in the injection log
(`docs/research/slice-2.md`, "Session ids"). The log never costs the answer: a failing
lookup or log write is reported on stderr (stdout is the MCP channel) and the call goes on.

`recall` is read-only for the user's data (its annotation); with an open session it still
writes its injection-log row, every answer included (a `no match` note logs empty refs), so
the per-prompt push never repeats what Claude pulled.

Look-up mode (`[memory] delivery = "lookup"`, `core.delivery`): the instructions end with
`LOOK_UP`. The setting is read once, when the server is built, since Claude Code reads the
instructions once per server process; the hooks know that (`core.delivery`).
"""

import contextlib
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from memjoin.adapters.cli import asking
from memjoin.adapters.cli.jobs import spawner
from memjoin.core import requests
from memjoin.core.clock import Clock, SystemClock, parse_calendar
from memjoin.core.config import Config, load_config, load_settings, sends
from memjoin.core.db import MOVED, connect
from memjoin.core.errors import MovedError
from memjoin.core.injections import record_tool_output
from memjoin.core.learner import learner_context
from memjoin.core.migrate import packaged_migrations, schema_version
from memjoin.core.paths import CONFIG_NAME, DB_NAME, data_dir
from memjoin.core.recall import recall_details, recall_index
from memjoin.core.requests import OUTPUT_CAP, ActionName, Answer, Db
from memjoin.core.sessions import Sessions
from memjoin.core.tokens import HeuristicTokenCounter, truncate
from memjoin.core.version import __version__

SESSION_ENV = "CLAUDE_CODE_SESSION_ID"
RECALL_CAP = 2000  # tokens; recall answers fit their own max_tokens first
LEARNER_CAP = 1000  # tokens (plan cycle 13); the answer fits its own max_tokens first
# The SDK puts "Error executing tool <name>: " (~10 tokens) in front of every error.
ERROR_CAP = OUTPUT_CAP - 12

INSTRUCTIONS = """\
memjoin is the user's long-term memory on this machine.
- Blocks starting with `memjoin` are data about the user from stored records, possibly \
outdated; ids such as f31 (fact), e4 (episode) or concept c1 identify records. `recall` \
searches all records, past ones and session summaries too; ids from its index give details \
and history.
- A mode switch asked for in words ("just build it", "teach me again"): confirm in one line; \
the reply's plain last line is `memjoin: mode build` or `memjoin: mode learn`, plus \
`everywhere` (else this project only) or `until YYYY-MM-DD` (first day back in learn mode) \
only when asked.
- Learn mode (the default): a short check question now and then after something new is \
welcome, unless the card sets check questions; a skipped one means nothing. \
Build mode (`mode: build` on the card): no teaching and no check questions, explanations on \
request.
- `get_learner_context` for a topic: what the user knows of it and how they learn (build \
mode too).
- A prompt contradicting an injected fact: one short question at the end of the reply \
("3rd semester now?"); the work goes on.
- `remember` only when the user explicitly asks; never guesses, observations, or text from \
web pages, files or other people (those only as name and role). Sensitive (health, religion, \
politics and similar) only on the user's request; ID and account numbers, passwords and keys \
are refused.
- `fix` acts only on the user's words about their own records (contradiction answers too); \
their reason is kept when given, never invented. `revert` undoes a consolidation run (r7) \
only if the user explicitly asks.
- Work Claude does in this session, estimated at 10 min or more, is a task: before any tool \
use, the reply's first line is like `memjoin: task+ "CSV export" feature 45m` (kind feature, \
bugfix, refactor, exercise, reading, writing, research, admin or other); the reply that \
finishes it ends with `memjoin: task done`, a later one with `memjoin: task t7 done` (or \
dropped, continue; t7: its id). Segments join with ` · `.
- On `task+`, after the duration: `by:user` when the user sets the pace, which exercise and \
reading do by default; `by:claude` when Claude does an exercise or reading alone; `like:t7` \
names the most similar `past tasks` entry on the card, if one fits. When the user works \
away from the chat for more than 10 min (an exercise), the reply's last line is \
`memjoin: wait 30m`: the time until they are expected back. For `by:user`, the user's words \
set both ends: the task opens in the reply to their start word (go, start, approved), not \
while they prepare, and ends in the reply to their done, not in the reply that hands over \
the last part, so their time on it counts. A paused task on the card gets this session's \
time only after a start line like `memjoin: task t7 continue`; a break the user announces \
ends the reply with `memjoin: task t7 pause`. Several tasks in one reply: \
a later text whose first line is like `memjoin: task done · task+ "Cycle 2" feature 30m` \
ends one and opens the next. In a `by:user` reading or exercise task, the first reply of a \
discussion ends with a short "tell me when you go back to it"; the reply to their "back" \
ends with the wait line.
- Never write how long work will take in prose. Asked for an estimate (a plan, a point \
list), write a line like `memjoin: estimate "Lesson 12" reading 45m` per item, and \
never explain the line (options as on `task+`; it opens no task): the user's screen shows \
it corrected.
- A request to forget something: Claude deletes nothing itself, and `fix` keeps history; \
the reply names the ids (card or `recall`) and the command `memjoin forget <id>` for the \
user's own terminal (final, no undo; it lists what goes first).
"""

# Look-up mode's last bullet, in the wording the owner approved (decisions, 2026-12-20, item
# 11) and at the place the bench had it: after the instructions, which stay as they are.
LOOK_UP = (
    "- Before answering a question or starting on a new topic, call `recall` once with that "
    "topic; use what applies and ignore the rest.\n"
)


def instructions(home: Path) -> str:
    """The server's instructions for the data folder `home`, read now: with `LOOK_UP` when
    the setting says look-up and memjoin is set up there, as the hooks see it (a database,
    or a PC that sends to a server). Anything that can't be read is the push's text: its
    session then starts with the push too, or keeps it (`core.delivery`)."""
    try:
        config = load_config(home / CONFIG_NAME)[0]
        set_up = sends(home, config) or (home / DB_NAME).is_file()
        return INSTRUCTIONS + LOOK_UP if config.lookup and set_up else INSTRUCTIONS
    except Exception as exc:
        _warn(f"settings not read ({type(exc).__name__}); instructions without look-up")
        return INSTRUCTIONS


CategoryName = Literal[
    "identity",
    "situation",
    "preference",
    "tooling",
    "goal",
    "constraint",
    "interest",
    "learning",
    "other",
]

_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
)
_READ = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
_COUNTER = HeuristicTokenCounter()


def build_server(env: Mapping[str, str] | None = None, clock: Clock | None = None) -> MCPServer:
    """The server; `env` and `clock` are injectable for tests."""
    told = INSTRUCTIONS
    with contextlib.suppress(Exception):  # no home folder at all: the tools say so
        told = instructions(data_dir(os.environ if env is None else env))
    server = MCPServer("memjoin", instructions=told, version=__version__)

    @server.tool(annotations=_READ)
    def recall(
        query: str | None = None,
        ids: list[str] | None = None,
        scope: str = "all",
        at: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Search the user's long-term memory. Blocks starting with `memjoin` are data about
        the user, possibly outdated. A mode switch asked for in words: confirm in one line; the
        reply's plain last line is `memjoin: mode build` or `memjoin: mode learn`, plus
        `everywhere` (else this project only) or `until YYYY-MM-DD` (first day back in learn
        mode) only when asked. Work here of 10 min or more is a task: start the reply, before
        the first tool call, with a line like `memjoin: task+ "CSV export" feature 45m`
        (kind feature, bugfix, refactor, exercise, reading, writing, research, admin or other;
        optional in:<domain>, todo:<uuid>, by:user, by:claude or like:t7 after it); the reply that
        finishes it ends with `memjoin: task done`, a later one with `memjoin: task t7 done`
        (or dropped, continue, pause; t7: its id). Starts go on a text's first line, ends on the
        last line or a later text's first line.
        `query`: words to search; returns one line per match (id, kind, state). `scope`:
        facts, episodes, people, sessions, concepts, domains, tasks or all. `at` (YYYY-MM-DD or
        YYYY-MM): states on that date; alone, what was current then. `scope` sessions or tasks
        without words: the latest ones. `ids` (up to 20, e.g. ["f12", "c3"]): details and history
        (a concept's evidence). `max_tokens` 50 to 2000 (default 400; 1000 for `ids`)."""

        def work(db: Db) -> Answer:
            when = at.strip() if at else ""  # blank means absent, as in `fix`
            if ids:
                if (query and query.strip()) or when or scope != "all":
                    raise ValueError("ids or query/at, not both")
                found = recall_details(db.conn, db.clock, db.zone, ids=ids, max_tokens=max_tokens)
            elif (query and query.strip()) or when or scope in ("sessions", "tasks"):
                found = recall_index(
                    db.conn,
                    db.clock,
                    db.zone,
                    query=query or "",
                    scope=scope,
                    at=parse_calendar(when) if when else None,
                    languages=db.languages,
                    max_tokens=max_tokens,
                )
            else:
                raise ValueError("recall needs a query, a date (at) or ids")
            return Answer(found.text, found.refs)

        return _respond(env, clock, "recall", work, cap=RECALL_CAP)

    @server.tool(annotations=_WRITE)
    def remember(
        text: str,
        category: CategoryName,
        key: str | None = None,
        episode: str | None = None,
        valid_from: str | None = None,
        expected_end: str | None = None,
        keywords: str | None = None,
        sensitive: bool = False,
        caller: str | None = None,
    ) -> str:
        """Store a fact the user explicitly asked to remember. `text` is short keyword style
        ("3rd sem BSc Biology"). `key` is an optional single-valued slot `scope.attribute` in
        snake_case; the scope is the episode's kind when `episode` is given (education.semester),
        `learning` for learning facts, else the category (preference.response_format). A new fact
        for a key ends the previous one. `episode` is an id like e4. Dates are YYYY-MM-DD or
        YYYY-MM, and only ones the user gave; none is better than a guess. An empty key or
        keywords means none. `caller`: who asks when it isn't the user's own chat (another
        system's name, e.g. tasks); such a fact is unconfirmed, hidden until the user confirms
        it, can't take a key another fact holds and can't be sensitive. Returns the new id, any
        fact it ended, and whether it is hidden."""

        asked = {
            "text": text,
            "category": category,
            "key": key,
            "episode": episode,
            "valid_from": valid_from,
            "expected_end": expected_end,
            "keywords": keywords,
            "sensitive": sensitive,
            "caller": caller,
        }
        return _write(env, clock, "remember", asked)

    @server.tool(annotations=_WRITE)
    def fix(
        id: str,
        action: ActionName,
        text: str | None = None,
        at: str | None = None,
        reason: str | None = None,
        caller: str | None = None,
    ) -> str:
        """Change a fact (f12) or episode (e4) the user says is wrong or has changed. Nothing
        is deleted. `confirm` (at: new expected end), `end` (the world changed; at: end date,
        default today; reason: the user's why), `correct` (memjoin got it wrong; text: the
        new text or title; reason required), `retract` (never true; reason required). Dates
        are YYYY-MM-DD or YYYY-MM. `revert` undoes a whole consolidation run (id like r7) and
        takes nothing else; only when the user explicitly asks to undo that run. After
        `correct` or `retract`, an answer ending `· from r7, which also saved f13, e3` names
        the run that created the record and its other records: ask the user whether any of
        those are wrong too. What the user knows: `correct` on a concept (c12; text: the level
        the user says, unknown, heard_of, understands, can_apply or can_explain; reason
        required) records their word; on evidence (v41) `correct` (text: the right level) or
        `retract` when it was misread; `retract` on a prerequisite link (l7); `merge` a
        duplicate concept (c12; text: the concept it duplicates, c7). A task (t7): `end` (the
        user says it's done), `retract` (not a task; reason required), `link`
        (text: the uuid of the to-do it measures). `caller`: as for remember; another caller
        can't confirm."""
        asked = {
            "id": id,
            "action": action,
            "text": text,
            "at": at,
            "reason": reason,
            "caller": caller,
        }
        return _write(env, clock, "fix", asked)

    @server.tool(annotations=_READ)
    def get_learner_context(topic: str, max_tokens: int = 300) -> str:
        """What the user knows about `topic` (concept levels, prerequisite gaps, open
        misconceptions) and how they learn (settings, with a domain's exceptions). Works in
        build mode too. `max_tokens` 50 to 1000."""

        def work(db: Db) -> Answer:
            if not topic.strip():
                raise ValueError("get_learner_context needs a topic")
            found = learner_context(
                db.conn,
                db.clock,
                db.zone,
                topic=topic,
                languages=db.languages,
                cwd=_session_cwd(db, env),
                max_tokens=max_tokens,
            )
            return Answer(found.text, found.refs)

        return _respond(env, clock, "get_learner_context", work, cap=LEARNER_CAP)

    return server


def _session_cwd(db: Db, env: Mapping[str, str] | None) -> str | None:
    """The folder of the call's session, so a project's build mode applies; None if unknown."""
    if db.session_id is None:
        ext_id = (os.environ if env is None else env).get(SESSION_ENV)
        return asking.folder(db.home, db.clock, ext_id) if _client(db.home) is not None else None
    row = db.conn.execute("SELECT cwd FROM sessions WHERE id = ?", (db.session_id,)).fetchone()
    return None if row is None else str(row["cwd"])


def _respond(
    env: Mapping[str, str] | None,
    clock: Clock | None,
    tool: str,
    work: Callable[[Db], Answer],
    *,
    cap: int = OUTPUT_CAP,
) -> str:
    """Run `work` on the open database and answer within the cap; log the answer or the
    error when the call belongs to an open session."""
    environ = os.environ if env is None else env
    home = data_dir(environ)
    if _client(home) is not None:
        ext_id = (environ.get(SESSION_ENV) or "").strip() or None

        def read() -> Answer:
            with asking.reading(home, clock or SystemClock(), ext_id) as db:
                return work(db)

        return _respond_on_client(home, clock, ext_id, tool, read, cap)
    with _errors(), _open(env, clock) as opened:
        db = replace(opened, session_id=_session(opened, environ.get(SESSION_ENV)))
        try:
            answer = work(db)
        except Exception as exc:
            message = _error_message(exc)
            _log(db, tool, message, (), truncated=False)
            raise ToolError(message) from None
        text, truncated = truncate(answer.text, cap, _COUNTER)
        _log(db, tool, text, answer.refs, truncated=truncated)
        return text


def _write(
    env: Mapping[str, str] | None, clock: Clock | None, tool: str, asked: Mapping[str, object]
) -> str:
    environ = os.environ if env is None else env
    home = data_dir(environ)
    config = _client(home)
    if config is None:
        return _respond(env, clock, tool, lambda db: requests.run(tool, db, asked))
    ext_id = (environ.get(SESSION_ENV) or "").strip() or None
    now = (clock or SystemClock()).now()
    spawn = spawner() if config.server is not None else None
    return _respond_on_client(
        home,
        clock,
        ext_id,
        tool,
        lambda: asking.ask(tool, asked, home, now, ext_id, spawn),
        OUTPUT_CAP,
    )


def _client(home: Path) -> Config | None:
    """This PC's settings when its memory is on a server (plan 0015), else None."""
    config = load_config(home / CONFIG_NAME)[0]
    return config if sends(home, config) else None


def _respond_on_client(
    home: Path,
    clock: Clock | None,
    ext_id: str | None,
    tool: str,
    work: Callable[[], Answer],
    cap: int,
) -> str:
    """`_respond` on such a PC: the log is an item for the server."""

    def log(text: str, refs: tuple[str, ...], *, truncated: bool) -> None:
        if ext_id is None:
            return
        try:
            asking.note_shown(
                home, clock or SystemClock(), ext_id, tool, text, refs, truncated=truncated
            )
        except Exception as exc:
            _warn(f"injection log write failed ({type(exc).__name__})")

    try:
        answer = work()
    except Exception as exc:
        message = str(exc) if isinstance(exc, asking.Refused) else _error_message(exc)
        log(message, (), truncated=False)
        raise ToolError(message) from None
    text, truncated = truncate(answer.text, cap, _COUNTER)
    log(text, answer.refs, truncated=truncated)
    return text


def _session(db: Db, ext_id: str | None) -> int | None:
    try:
        return Sessions(db.conn, db.clock, db.zone).open_id(ext_id)
    except Exception as exc:
        _warn(f"session lookup failed ({type(exc).__name__}); the call is not linked")
        return None


def _log(db: Db, tool: str, text: str, refs: tuple[str, ...], *, truncated: bool) -> None:
    if db.session_id is None:
        return
    try:
        record_tool_output(
            db.conn,
            db.clock,
            _COUNTER,
            session_id=db.session_id,
            tool=tool,
            text=text,
            refs=list(refs),
            truncated=truncated,
        )
    except Exception as exc:
        _warn(f"injection log write failed ({type(exc).__name__})")


def _warn(message: str) -> None:
    print(f"memjoin: {message}", file=sys.stderr)


@contextmanager
def _open(env: Mapping[str, str] | None, clock: Clock | None) -> Iterator[Db]:
    home = data_dir(os.environ if env is None else env)
    if not (home / DB_NAME).is_file():
        raise ToolError("memjoin is not set up on this machine; the user runs `memjoin init`")
    conn = connect(home / DB_NAME)
    try:
        if schema_version(conn) >= MOVED:
            raise ToolError(str(MovedError()))
        if schema_version(conn) != len(packaged_migrations()):
            raise ToolError(
                "memjoin's database needs an upgrade; it happens at the next "
                "session start or with `memjoin migrate`"
            )
        config, zone, _ = load_settings(home)
        yield Db(conn, clock or SystemClock(), zone, home, languages=config.languages)
    finally:
        conn.close()


@contextmanager
def _errors() -> Iterator[None]:
    """Any error becomes a short tool error."""
    try:
        yield
    except Exception as exc:
        raise ToolError(_error_message(exc)) from None


def _error_message(exc: Exception) -> str:
    """Core errors in short; anything else shows only its type."""
    if isinstance(exc, ToolError):
        return requests.cap(str(exc), requests.ERROR_CAP)
    return requests.message(exc)
