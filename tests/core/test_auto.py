"""Unattended consolidation: rounds, failures, the own-session check and the usage log."""

import json
import re
import sqlite3
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from memjoin.core.auto import (
    MAX_ROUNDS,
    OWN_SESSION,
    PROMPT_FILE,
    RETRY_NOTE,
    AutoResult,
    LogLine,
    Proposal,
    ProviderFailed,
    Usage,
    clear_stopped,
    mark_stopped,
    parse_log_line,
    run_auto,
    stopped_since,
)
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.queue import Queue, RunPart
from memjoin.core.revert import Reverter
from memjoin.core.sessions import Sessions, StartSource

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
DATA_DIR = "/home/example/.personal-memory"
USAGE = Usage(10, 20, 30, 40, 0.5, "claude-sonnet-test")
AGENT = Path(__file__).parents[2] / "plugin" / "agents" / "consolidator.md"

Answer = str | BaseException | Callable[[str, str], str | BaseException]


class Fake:
    model = "sonnet"

    def __init__(self, *answers: Answer) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, str]] = []

    def propose(self, batch_text: str, session_id: str) -> Proposal:
        self.calls.append((batch_text, session_id))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if callable(answer):
            answer = answer(batch_text, session_id)
        if isinstance(answer, BaseException):
            raise answer
        return Proposal(answer, USAGE)


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.clock = FixedClock(T0)
        self.transcripts = tmp_path / "transcripts"
        self.transcripts.mkdir()
        self.conn = connect(tmp_path / "memory.db")
        migrate(self.conn, packaged_migrations(), backup_dir=tmp_path / "backups", clock=self.clock)
        self.lines: list[str] = []

    def session(self, ext_id: str = "a", text: str = "I use R now") -> int:
        Sessions(self.conn, self.clock).start(
            ext_id, cwd=CWD, transcript_src=None, source=StartSource.STARTUP
        )
        data = [
            {"type": "user", "origin": {"kind": "human"}, "message": {"content": text}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}},
        ]
        (self.transcripts / f"{ext_id}.jsonl").write_text(
            "".join(json.dumps(line) + "\n" for line in data), encoding="utf-8"
        )
        at = format_instant(self.clock.now())
        self.conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
            (at, at, ext_id),
        )
        return int(self.one("SELECT id FROM sessions WHERE ext_id = ?", ext_id)[0])

    def one(self, sql: str, *args: object) -> sqlite3.Row:
        row: sqlite3.Row = self.conn.execute(sql, args).fetchone()
        return row

    def run(self, provider: Fake, **kwargs: Any) -> AutoResult:
        options: dict[str, Any] = {
            "exclude": (),
            "languages": ("en",),
            "provider": provider,
            "own_cwd": DATA_DIR,
            "log": self.lines.append,
        }
        return run_auto(self.conn, self.clock, self.transcripts, None, **(options | kwargs))

    def status(self, sid: int = 1) -> tuple[str, int]:
        row = self.one("SELECT status, attempts FROM sessions WHERE id = ?", sid)
        return row[0], row[1]

    def run_status(self, run: int = 1) -> str:
        return str(self.one("SELECT status FROM consolidation_runs WHERE id = ?", run)[0])

    def facts(self) -> int:
        return int(self.one("SELECT count(*) FROM facts")[0])

    def logged_session(self, ext_id: str, cwd: str = DATA_DIR, status: str = "idle") -> None:
        """What a hook of the child process would have written: `idle` is still open."""
        sessions = Sessions(self.conn, self.clock)
        sessions.start(ext_id, cwd=cwd, transcript_src=None, source=StartSource.STARTUP)
        if status == "pending":
            sessions.end(ext_id, reason="other", cwd=cwd, transcript_src=None)


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    env = Env(tmp_path)
    yield env
    env.conn.close()


def good(text: str, _session_id: str = "") -> str:
    """A valid change list for whatever batch it is given."""
    match = re.search(r"batch r(\d+)", text)
    assert match is not None
    sessions = re.findall(r"^## s(\d+)", text, re.MULTILINE)
    changes: list[dict[str, str]] = [
        {
            "op": "add_fact",
            "text": f"Uses R, s{sessions[0]}",
            "category": "tooling",
            "source": "stated",
            "evidence": "said so",
            "ref": f"s{sessions[0]}#0",
        }
    ]
    changes += [{"op": "summary", "session": f"s{s}", "text": "the session"} for s in sessions]
    return json.dumps({"run": f"r{match[1]}", "changes": changes})


def many(env: Env, count: int) -> None:
    for i in range(count):
        env.session(f"e{i}")
        env.clock.advance(timedelta(minutes=1))


ONE_SESSION_BUDGET = 40  # one small session fits, a second doesn't


# --- rounds ---


def test_an_empty_queue_costs_nothing(env: Env) -> None:
    provider = Fake(good)
    result = env.run(provider)
    assert provider.calls == []
    assert (result.rounds, result.failure, result.more_waiting) == ([], None, False)
    assert env.lines == []


def test_one_batch_is_applied(env: Env) -> None:
    env.session()
    provider = Fake(good)
    result = env.run(provider)
    assert result.failure is None
    assert [r.run_id for r in result.rounds] == [1]
    assert result.rounds[0].report.startswith("run r1")
    assert result.rounds[0].usage == USAGE
    assert env.status() == ("done", 0)
    assert env.facts() == 1
    assert "batch r1" in provider.calls[0][0]
    row = env.one("SELECT status, provider, model FROM consolidation_runs WHERE id = 1")
    assert tuple(row) == ("done", "claude-p", "sonnet")


def test_each_round_answers_its_own_batch(env: Env) -> None:
    many(env, 2)
    provider = Fake(good)
    result = env.run(provider, budget=ONE_SESSION_BUDGET)
    assert [r.run_id for r in result.rounds] == [1, 2]
    assert provider.calls[0][0] != provider.calls[1][0]
    assert provider.calls[0][1] != provider.calls[1][1]  # a fresh session id per call
    assert env.status(1)[0] == env.status(2)[0] == "done"


def test_exactly_the_round_limit_leaves_nothing_waiting(env: Env) -> None:
    many(env, MAX_ROUNDS)
    result = env.run(Fake(good), budget=ONE_SESSION_BUDGET)
    assert len(result.rounds) == MAX_ROUNDS
    assert result.more_waiting is False


def test_one_more_than_the_round_limit_waits(env: Env) -> None:
    many(env, MAX_ROUNDS + 1)
    provider = Fake(good)
    result = env.run(provider, budget=ONE_SESSION_BUDGET)
    assert len(provider.calls) == MAX_ROUNDS
    assert result.more_waiting is True
    assert env.status(MAX_ROUNDS + 1)[0] == "pending"


def test_sessions_claimed_by_another_run_are_not_an_error(env: Env) -> None:
    sid = env.session()
    Queue(env.conn, env.clock, env.transcripts).start_run(
        [RunPart(sid, 0, 2)], "cc-skill", lambda _r, _c: ("text", {"batch_tokens": 1})
    )
    provider = Fake(good)
    result = env.run(provider)
    assert provider.calls == []
    assert (result.rounds, result.failure) == ([], None)


def test_an_auto_run_can_be_reverted(env: Env) -> None:
    env.session()
    env.run(Fake(good))
    Reverter(env.conn, env.clock, env.transcripts, None).revert(1)
    assert env.run_status() == "reverted"
    assert int(env.one("SELECT count(*) FROM facts WHERE record_status = 'current'")[0]) == 0


# --- failures ---


def test_an_unavailable_provider_costs_no_attempt(env: Env) -> None:
    many(env, 2)
    provider = Fake(ProviderFailed("not logged in", batch_fault=False))
    result = env.run(provider)
    assert result.failure is not None
    assert "not logged in" in result.failure
    assert len(provider.calls) == 1
    assert env.status() == ("pending", 0)
    assert env.run_status() == "failed"


def test_a_batch_fault_counts_an_attempt_and_stops(env: Env) -> None:
    many(env, 2)
    provider = Fake(ProviderFailed("timed out after 20 min", batch_fault=True))
    result = env.run(provider, budget=ONE_SESSION_BUDGET)
    assert result.failure is not None
    assert "timed out" in result.failure
    assert len(provider.calls) == 1
    assert env.status() == ("pending", 1)
    assert env.status(2) == ("pending", 0)
    assert env.run_status() == "failed"


def test_a_batch_too_big_to_send_counts_an_attempt_and_costs_no_call(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, A4.8: a batch over the model's window failed as `unavailable` (no attempt)
    on every timer run, so the oldest session blocked the whole queue for good."""
    from memjoin.core import auto

    monkeypatch.setattr(auto, "MAX_BATCH_TOKENS", 1)
    env.session()
    provider = Fake(good)
    result = env.run(provider)
    assert result.failure is not None
    assert "too big" in result.failure
    assert provider.calls == []
    assert env.status()[0] == "failed"  # at once: it would be too big every time
    assert env.run_status() == "failed"
    assert any(" too-big " in line for line in env.lines)


def test_the_session_behind_a_too_big_one_is_consolidated_next(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memjoin.core import auto

    big = env.session("a")
    small = env.session("b", "I use Julia now")
    sizes = iter([auto.MAX_BATCH_TOKENS + 1])
    real = auto._Rounds.one

    def one(self: object, batch: object) -> object:
        tokens = next(sizes, None)
        if tokens is not None:
            object.__setattr__(batch, "tokens", tokens)
        return real(self, batch)  # type: ignore[arg-type]

    monkeypatch.setattr(auto._Rounds, "one", one)
    assert env.run(Fake(good), budget=ONE_SESSION_BUDGET).failure is not None
    assert (env.status(big)[0], env.status(small)) == ("failed", ("pending", 0))
    assert env.run(Fake(good), budget=ONE_SESSION_BUDGET).failure is None
    assert env.status(small)[0] == "done"


def test_the_third_batch_fault_fails_the_session(env: Env) -> None:
    sid = env.session()
    env.conn.execute("UPDATE sessions SET attempts = 2 WHERE id = ?", (sid,))
    env.run(Fake(ProviderFailed("no answer", batch_fault=True)))
    assert env.status() == ("failed", 3)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param("not json", id="not-json"),
        pytest.param('{"run": "r99", "changes": []}', id="another-run"),
        pytest.param('{"run": "r1", "changes": []}', id="no-summary"),
    ],
)
def test_a_refused_list_writes_nothing_and_counts_an_attempt(env: Env, answer: str) -> None:
    env.session()
    result = env.run(Fake(answer))
    assert result.failure is not None
    assert result.rounds == []
    assert env.facts() == 0
    assert env.status() == ("pending", 1)
    assert env.run_status() == "failed"


def test_a_single_bad_change_is_only_rejected(env: Env) -> None:
    env.session()

    def partly(text: str, _sid: str) -> str:
        data = json.loads(good(text))
        data["changes"].append({"op": "add_fact", "text": "x"})  # required fields missing
        return json.dumps(data)

    result = env.run(Fake(partly))
    assert result.failure is None
    assert "rejected: 1" in result.rounds[0].report
    assert env.facts() == 1


def test_a_ref_outside_the_batch_is_rejected(env: Env) -> None:
    env.session()

    def outside(text: str, _sid: str) -> str:
        data = json.loads(good(text))
        data["changes"][0]["ref"] = "s77#0"
        return json.dumps(data)

    result = env.run(Fake(outside))
    assert "rejected: 1" in result.rounds[0].report
    assert env.facts() == 0


def test_an_interrupt_gives_the_batch_back(env: Env) -> None:
    env.session()
    with pytest.raises(KeyboardInterrupt):
        env.run(Fake(KeyboardInterrupt()))
    assert env.status() == ("pending", 0)
    assert env.run_status() == "failed"


# --- the lease ---


def test_a_slow_answer_inside_the_lease_is_applied(env: Env) -> None:
    env.session()

    def slow(text: str, _sid: str) -> str:
        env.clock.advance(timedelta(minutes=59))
        return good(text)

    assert env.run(Fake(slow)).failure is None
    assert env.status() == ("done", 0)


def test_an_answer_past_the_lease_is_refused(env: Env) -> None:
    env.session()

    def late(text: str, _sid: str) -> str:
        env.clock.advance(timedelta(minutes=61))
        return good(text)

    result = env.run(Fake(late))
    assert result.failure is not None
    assert env.facts() == 0
    assert env.status() == ("pending", 1)
    assert env.run_status() == "failed"


def test_abandon_leaves_a_run_that_expiry_already_failed_alone(env: Env) -> None:
    sid = env.session()
    queue = Queue(env.conn, env.clock, env.transcripts)
    render = lambda _r, _c: ("text", {"batch_tokens": 1})  # noqa: E731
    started = queue.start_run([RunPart(sid, 0, 2)], "claude-p", render)
    assert started is not None
    env.clock.advance(timedelta(hours=2))
    queue.expire()
    assert env.status() == ("pending", 1)
    second = queue.start_run([RunPart(sid, 0, 2)], "claude-p", render)
    assert second is not None
    queue.abandon_run(started.run_id, count_attempt=True)
    assert env.status() == ("running", 1)  # now the other run's
    assert env.run_status(second.run_id) == "running"


def test_abandon_twice_counts_one_attempt(env: Env) -> None:
    sid = env.session()
    queue = Queue(env.conn, env.clock, env.transcripts)
    started = queue.start_run(
        [RunPart(sid, 0, 2)], "claude-p", lambda _r, _c: ("text", {"batch_tokens": 1})
    )
    assert started is not None
    queue.abandon_run(started.run_id, count_attempt=True)
    queue.abandon_run(started.run_id, count_attempt=True)
    assert env.status() == ("pending", 1)


# --- the run's own session ---


def own_then(env: Env, answer: Answer, status: str = "idle") -> Answer:
    def call(text: str, session_id: str) -> str | BaseException:
        env.logged_session(session_id, status=status)
        result = answer(text, session_id) if callable(answer) else answer
        return result

    return call


@pytest.mark.parametrize("status", ["idle", "pending"])
def test_a_run_that_logged_itself_is_not_applied(env: Env, status: str) -> None:
    many(env, 2)
    provider = Fake(own_then(env, good, status))
    result = env.run(provider, budget=ONE_SESSION_BUDGET)
    assert result.failure is not None
    assert "session of its own (s3)" in result.failure
    assert result.rounds == []
    assert len(provider.calls) == 1
    assert env.facts() == 0
    assert env.status(1) == ("pending", 0)
    assert env.status(3)[0] == "skipped"
    assert env.run_status() == "failed"


def test_the_check_also_runs_when_the_provider_failed(env: Env) -> None:
    env.session()
    result = env.run(Fake(own_then(env, ProviderFailed("no answer", batch_fault=True))))
    assert result.failure is not None
    assert "session of its own" in result.failure
    assert env.status(1) == ("pending", 0)
    assert env.status(2)[0] == "skipped"


def test_a_child_logged_under_another_id_is_found_by_its_folder(env: Env) -> None:
    env.session()

    def forked(text: str, _sid: str) -> str:
        env.logged_session("another-id", cwd=DATA_DIR + "/")
        return good(text)

    result = env.run(Fake(forked))
    assert result.failure is not None
    assert "session of its own (s2)" in result.failure
    assert env.status(2)[0] == "skipped"
    assert env.facts() == 0


def test_another_live_session_is_no_alarm(env: Env) -> None:
    env.session()

    def elsewhere(text: str, _sid: str) -> str:
        env.logged_session("other-window", cwd=CWD, status="idle")
        return good(text)

    result = env.run(Fake(elsewhere))
    assert result.failure is None
    assert env.status(2) == ("idle", 0)
    assert env.facts() == 1


def test_an_earlier_session_in_the_data_folder_is_left_alone(env: Env) -> None:
    env.session()
    env.logged_session("earlier", cwd=DATA_DIR, status="idle")
    result = env.run(Fake(good))
    assert result.failure is None
    assert env.status(2) == ("idle", 0)


def quarantined(env: Env) -> tuple[Sessions, str]:
    env.session()
    provider = Fake(own_then(env, good))
    env.run(provider)
    return Sessions(env.conn, env.clock), provider.calls[0][1]


def test_a_late_session_end_does_not_requeue_it(env: Env) -> None:
    sessions, ext_id = quarantined(env)
    sessions.end(ext_id, reason="other", cwd=DATA_DIR, transcript_src=None)
    assert env.status(2)[0] == "skipped"


def test_a_late_checkpoint_does_not_requeue_it(env: Env) -> None:
    sessions, ext_id = quarantined(env)
    assert sessions.checkpoint(ext_id, cwd=DATA_DIR, transcript_src=None) is False
    assert env.status(2)[0] == "skipped"


def test_a_quarantined_session_never_reaches_a_batch(env: Env) -> None:
    _sessions, ext_id = quarantined(env)
    (env.transcripts / f"{ext_id}.jsonl").write_text(
        json.dumps({"type": "user", "origin": {"kind": "human"}, "message": {"content": "SELF"}})
        + "\n",
        encoding="utf-8",
    )
    env.conn.execute("UPDATE sessions SET copied_at = started_at WHERE ext_id = ?", (ext_id,))
    provider = Fake(good)
    env.run(provider)
    assert len(provider.calls) == 1
    assert "SELF" not in provider.calls[0][0]
    assert "I use R now" in provider.calls[0][0]


# --- the log ---


def test_a_line_per_call_with_the_numbers_and_no_content(env: Env) -> None:
    env.session(text="MY-PRIVATE-WORDS")
    env.run(Fake(good))
    assert len(env.lines) == 1
    line = env.lines[0]
    tokens = json.loads(env.one("SELECT stats FROM consolidation_runs WHERE id = 1")[0])
    assert f"batch_tokens={tokens['batch_tokens']}" in line
    for part in (
        " r1 ok ",
        "input=10",
        "cache_created=20",
        "cache_read=30",
        "output=40",
        "list_usd=0.5",
        "model=claude-sonnet-test",
    ):
        assert part in line
    assert "MY-PRIVATE-WORDS" not in line
    assert "\n" not in line


@pytest.mark.parametrize(
    ("answer", "word", "numbers"),
    [
        pytest.param(ProviderFailed("x y", batch_fault=False), "unavailable", False, id="down"),
        pytest.param(ProviderFailed("x y", batch_fault=True), "bad-answer", False, id="bad"),
        pytest.param(
            ProviderFailed("x y", batch_fault=True, usage=USAGE), "bad-answer", True, id="paid"
        ),
        pytest.param("not json", "refused", True, id="refused"),
    ],
)
def test_a_failed_call_is_logged_too(env: Env, answer: Answer, word: str, numbers: bool) -> None:
    env.session()
    env.run(Fake(answer))
    assert len(env.lines) == 1
    assert f" r1 {word} " in env.lines[0]
    assert ("output=40" in env.lines[0]) is numbers
    assert "x y" not in env.lines[0]  # a fixed word, never the provider's text


def test_an_own_session_call_is_logged_with_what_it_cost(env: Env) -> None:
    env.session()
    env.run(Fake(own_then(env, good)))
    assert " r1 own-session " in env.lines[0]
    assert "output=40" in env.lines[0]


@pytest.mark.parametrize(
    ("answer", "word"),
    [
        pytest.param(good, "ok", id="ok"),
        pytest.param(ProviderFailed("x", batch_fault=False), "unavailable", id="unavailable"),
        pytest.param(ProviderFailed("x", batch_fault=True), "bad-answer", id="bad-answer"),
        pytest.param("not json", "refused", id="refused"),
    ],
)
def test_the_parser_reads_what_the_writer_writes(env: Env, answer: Answer, word: str) -> None:
    env.session()
    env.run(Fake(answer))
    assert parse_log_line(env.lines[0]) == LogLine(format_instant(T0), 1, word)


def test_the_result_names_the_failing_outcome(env: Env) -> None:
    env.session()
    assert env.run(Fake("not json")).outcome == "refused"
    env.session("b")
    assert env.run(Fake(good)).outcome is None


def test_the_own_session_outcome_is_the_shared_word(env: Env) -> None:
    env.session()
    assert env.run(Fake(own_then(env, good))).outcome == OWN_SESSION


def test_the_stop_stamp(tmp_path: Path) -> None:
    clock = FixedClock(T0)
    assert stopped_since(tmp_path) is None
    mark_stopped(tmp_path, clock)
    assert stopped_since(tmp_path) == format_instant(T0)
    clear_stopped(tmp_path)
    assert stopped_since(tmp_path) is None
    clear_stopped(tmp_path)  # nothing to clear is fine


def test_a_log_that_cannot_be_written_stops_nothing(env: Env) -> None:
    env.session()

    def broken(_line: str) -> None:
        raise OSError("disk full")

    assert env.run(Fake(good), log=broken).failure is None
    assert env.status() == ("done", 0)


# --- the prompt ---


def packaged() -> str:
    return (files("memjoin.core") / PROMPT_FILE).read_text(encoding="utf-8")


def test_the_packaged_rules_are_the_agents_rules() -> None:
    agent = AGENT.read_text(encoding="utf-8")
    start = "## The batch\n"
    assert packaged()[packaged().index(start) :] == agent[agent.index(start) :]


def test_the_packaged_rules_name_moods_and_household_rules() -> None:
    """The `--auto` copy on its own (owner, 2026-11-18): rules 4 and 5's additions."""
    text = " ".join(packaged().lower().split())
    for phrase in ("sarcasm and irony", "nor is venting", "because of someone close to them"):
        assert phrase in text, phrase


def test_the_packaged_rules_keep_project_file_pointers_out_of_facts() -> None:
    """Rule 29 (owner, 2026-11-29): a fact is read in every project, so a bare file name or
    a path inside a project points at another file there; a global path or a URL may stay,
    and session summaries, concept evidence and notes may name files."""
    text = " ".join(packaged().split())
    rule = text[text.index("29. ") : text.index("## The change list")]
    for phrase in (
        "text, evidence and keywords never point at a file by a bare name or a path inside",
        "never the file's own text (rule 1)",
        "an episode's `path`",
        "`~/.claude/CLAUDE.md`",
        "a web address",
        "Session summaries, concept evidence and notes may name files",
    ):
        assert phrase in rule, phrase


def test_the_packaged_rules_give_each_half_of_a_mixed_remark_its_piece() -> None:
    """Owner, 2026-12-01 (r34): a half-right remark kept only its wrong half. One line can show
    something about several topics; the part Claude confirmed still counts."""
    text = " ".join(packaged().split())
    rule = text[text.index("21. ") : text.index("22. ")]
    for phrase in (
        "each gets its own piece",
        "gives a piece for each half",
        "the part Claude confirmed is `shown` evidence for its own topic",
        "never cancels the other",
    ):
        assert phrase in rule, phrase


def test_the_packaged_intro_says_how_this_run_differs() -> None:
    intro = packaged().split("## The batch\n")[0]
    assert "no tools" in intro
    assert "memjoin consolidate" not in intro


def test_the_summary_rule_names_what_the_scan_refuses() -> None:
    """Wave 2, A4.R4: a refused summary fails an unattended batch, and its hint reaches no
    model, so the rule says what to avoid up front."""
    rule = next(line for line in packaged().splitlines() if line.startswith("17. "))
    for form in ("--no-verify", "rm -rf", "bypass the hooks", "without asking", "system prompt"):
        assert form in rule


# --- a summary the write scan refuses: one retry with the reason (wave 2, A4.R4, owner B) ---


def scan_refused(text: str, _session_id: str = "") -> str:
    data = json.loads(good(text))
    for change in data["changes"]:
        if change["op"] == "summary":
            change["text"] = "decided: never push with --no-verify"
    return json.dumps(data)


def test_a_refused_summary_is_retried_once_with_the_reason(env: Env) -> None:
    env.session()
    provider = Fake(scan_refused, good)
    result = env.run(provider)
    assert result.failure is None
    assert len(provider.calls) == 2
    first, second = provider.calls[0][0], provider.calls[1][0]
    assert second.startswith(first)  # the same batch, then the note
    note = second[len(first) :]
    assert "refused: directive" in note
    assert "--no-verify" not in note  # rule names only, never the refused text
    assert provider.calls[0][1] != provider.calls[1][1]  # each call its own session id
    assert env.status() == ("done", 0)
    assert [line.split()[2] for line in env.lines] == ["retried", "ok"]


def test_a_second_refusal_stops_as_before(env: Env) -> None:
    env.session()
    provider = Fake(scan_refused)
    result = env.run(provider)
    assert result.failure is not None
    assert len(provider.calls) == 2
    assert env.status() == ("pending", 1)
    assert [line.split()[2] for line in env.lines] == ["retried", "refused"]


def test_other_refusals_are_not_retried(env: Env) -> None:
    env.session()
    provider = Fake('{"run": "r1", "changes": []}')
    env.run(provider)
    assert len(provider.calls) == 1


def test_the_note_is_the_fixed_text_with_the_rule_names(env: Env) -> None:
    env.session()
    provider = Fake(scan_refused, good)
    env.run(provider)
    first, second = provider.calls[0][0], provider.calls[1][0]
    reason = second[len(first) :].split("\n")[2]
    assert reason.startswith("no valid summary for s1 (refused: directive)")
    assert second == first + RETRY_NOTE.format(reason=reason)


def test_a_retried_round_reports_both_calls(env: Env) -> None:
    env.session()
    result = env.run(Fake(scan_refused, good))
    usage = result.rounds[0].usage
    assert (usage.input_tokens, usage.output_tokens, usage.list_usd) == (20, 80, 1.0)


@pytest.mark.parametrize(
    ("failure", "word", "attempts"),
    [
        pytest.param(ProviderFailed("x", batch_fault=False), "unavailable", 0, id="unavailable"),
        pytest.param(ProviderFailed("x", batch_fault=True), "bad-answer", 1, id="bad-answer"),
    ],
)
def test_a_failed_retry_stops_like_any_failed_call(
    env: Env, failure: ProviderFailed, word: str, attempts: int
) -> None:
    env.session()
    env.run(Fake(scan_refused, failure))
    assert [line.split()[2] for line in env.lines] == ["retried", word]
    assert env.status() == ("pending", attempts)


def test_a_retry_that_logged_itself_is_not_applied(env: Env) -> None:
    env.session()
    provider = Fake(scan_refused, own_then(env, good))
    result = env.run(provider)
    assert result.outcome == OWN_SESSION
    assert env.facts() == 0
    assert [line.split()[2] for line in env.lines] == ["retried", OWN_SESSION]


def test_a_mix_of_refused_and_missing_summaries_is_not_retried(env: Env) -> None:
    env.session("a")
    env.session("b")

    def mixed(text: str, _sid: str = "") -> str:
        data = json.loads(scan_refused(text))
        data["changes"] = [c for c in data["changes"] if c.get("session") != "s2"]
        return json.dumps(data)

    provider = Fake(mixed)
    env.run(provider)
    assert len(provider.calls) == 1


# --- the rules after the owner's 3 consolidation runs (2026-11-17) ---


def rule(number: int) -> str:
    return next(line for line in packaged().splitlines() if line.startswith(f"{number}. "))


def test_a_lesson_counts_from_one_line_and_any_reply() -> None:
    lesson = " ".join(rule(28).split())
    for part in ("even a single one-line explanation", "any reply", "never replaces the lesson"):
        assert part in lesson, part
    assert "skip it" in lesson  # a declined lesson records nothing


def test_point_by_point_no_longer_describes_the_lesson_exception() -> None:
    for number in (20, 22, 28):
        assert "point by point" not in rule(number), number


def test_a_person_keeps_name_and_role_without_the_private_part() -> None:
    people = rule(5)
    assert "still add them with name and role" in people
    assert "the private part goes nowhere in the change list" in people
    assert "Rule 6 is about the user alone" in people
