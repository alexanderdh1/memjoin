"""`memjoin consolidate --auto`, with a fake provider."""

import io
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.adapters.cli.common import error_count
from memjoin.adapters.cli.main import main
from memjoin.core.auto import Proposal, ProviderFailed, Usage
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.doctor import _ERROR_LINE
from memjoin.core.paths import AUTO_LOG, AUTO_STOPPED, ERROR_LOG
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
USAGE = Usage(10, 20_000, 30, 4_000, 0.25, "claude-sonnet-test")


def good(text: str) -> Proposal:
    match = re.search(r"batch r(\d+)", text)
    assert match is not None
    summaries = [
        {"op": "summary", "session": f"s{s}", "text": "the session"}
        for s in re.findall(r"^## s(\d+)", text, re.MULTILINE)
    ]
    return Proposal(json.dumps({"run": f"r{match[1]}", "changes": summaries}), USAGE)


class Fake:
    model = "sonnet"

    def __init__(self, *steps: Callable[[str], Proposal]) -> None:
        self.steps = list(steps)

    def propose(self, batch_text: str, session_id: str) -> Proposal:
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        return step(batch_text)


def cli(
    home: Path, *argv: str, llm: Fake | None = None, clock: FixedClock | None = None
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=None,
        llm=llm,
        live_clock=clock,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "memory"
    assert cli(home, "init")[0] == 0
    return home


def pending(home: Path, *ext_ids: str) -> None:
    """Pending sessions with big enough transcripts that each fills a whole batch."""
    conn = connect(home / "memory.db")
    clock = FixedClock(NOW - timedelta(hours=2))
    (home / "transcripts").mkdir(exist_ok=True)
    for ext_id in ext_ids:
        Sessions(conn, clock).start(
            ext_id, cwd="/home/example/app", transcript_src=None, source=StartSource.STARTUP
        )
        line = {
            "type": "user",
            "origin": {"kind": "human"},
            "message": {"content": "word " * 40_000},
        }
        (home / "transcripts" / f"{ext_id}.jsonl").write_text(
            json.dumps(line) + "\n", encoding="utf-8"
        )
        at = format_instant(clock.now())
        conn.execute(
            "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
            (at, at, ext_id),
        )
    conn.close()


def fails(_text: str) -> Proposal:
    raise ProviderFailed("not logged in", batch_fault=False)


def test_one_round_is_reported_and_logged(home: Path) -> None:
    pending(home, "a")
    code, out, err = cli(home, "consolidate", "--auto", llm=Fake(good))
    assert (code, err) == (0, "")
    assert out.startswith("round 1\nrun r1")
    assert "undo: memjoin revert r1" in out
    assert re.search(
        r"usage r1: batch [\d,]+ tokens · sent 20,040 · reply 4,000 · list price \$0\.25\n$", out
    )
    assert (home / "export").is_dir()
    log = (home / AUTO_LOG).read_text(encoding="utf-8")
    assert len(log.splitlines()) == 1
    assert " r1 ok batch_tokens=" in log


def test_an_unreadable_config_refuses_before_calling_claude(home: Path) -> None:
    """Wave 2, A6.2: refused first, with no claude call, no run, no log line and no stop."""
    pending(home, "a")
    (home / "config.toml").write_text("not = [valid", encoding="utf-8")

    def never(text: str) -> Proposal:
        raise AssertionError("claude was called")

    code, out, err = cli(home, "consolidate", "--auto", llm=Fake(never))
    assert (code, out) == (1, "")
    assert "consolidation waits until config.toml is fixed" in err
    assert not (home / AUTO_LOG).exists()
    assert not (home / AUTO_STOPPED).exists()
    runs = connect(home / "memory.db").execute("SELECT count(*) FROM consolidation_runs")
    assert runs.fetchone()[0] == 0
    (home / "config.toml").write_text("[consolidate]\nexclude = []\n", encoding="utf-8")
    assert cli(home, "consolidate", "--auto", llm=Fake(good))[0] == 0  # fixed: runs again


def test_an_empty_queue(home: Path) -> None:
    assert cli(home, "consolidate", "--auto", llm=Fake(good)) == (
        0,
        "nothing to consolidate\n",
        "",
    )


def test_a_failure_after_a_good_round_keeps_the_good_one(home: Path) -> None:
    pending(home, "a", "b")
    code, out, err = cli(home, "consolidate", "--auto", llm=Fake(good, fails))
    assert code == 1
    assert "round 1\nrun r1" in out
    assert "round 2" not in out
    assert err.strip().count("\n") == 0
    assert "not logged in" in err
    assert (home / "export").is_dir()


def test_a_first_round_failure_prints_only_the_reason(home: Path) -> None:
    pending(home, "a")
    code, out, err = cli(home, "consolidate", "--auto", llm=Fake(fails))
    assert (code, out) == (1, "")
    assert "not logged in" in err


def test_more_waiting_is_said(home: Path) -> None:
    pending(home, *"abcdef")
    code, out, _ = cli(home, "consolidate", "--auto", llm=Fake(good))
    assert code == 0
    assert "round 5" in out
    assert out.endswith("more sessions are waiting; run memjoin consolidate --auto again\n")


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["consolidate"], id="neither"),
        pytest.param(["consolidate", "--auto", "next"], id="both"),
    ],
)
def test_one_or_the_other(home: Path, argv: list[str]) -> None:
    assert cli(home, *argv, llm=Fake(good))[0] == 2


def test_the_rounds_use_the_real_time(home: Path) -> None:
    pending(home, "a", "b")
    clock = FixedClock(NOW)

    def slow(text: str) -> Proposal:
        clock.advance(timedelta(minutes=30))
        return good(text)

    assert cli(home, "consolidate", "--auto", llm=Fake(slow), clock=clock)[0] == 0
    conn = connect(home / "memory.db")
    started = [r[0] for r in conn.execute("SELECT started_at FROM consolidation_runs ORDER BY id")]
    conn.close()
    assert started == [format_instant(NOW), format_instant(NOW + timedelta(minutes=30))]


# --- stopping and reporting ---


class Selfish(Fake):
    """A provider whose process gets logged as a session, as if the flags stopped working."""

    def __init__(self, home: Path) -> None:
        super().__init__(good)
        self.home = home
        self.calls = 0

    def propose(self, batch_text: str, session_id: str) -> Proposal:
        self.calls += 1
        conn = connect(self.home / "memory.db")
        Sessions(conn, FixedClock(NOW)).start(
            session_id, cwd=str(self.home), transcript_src=None, source=StartSource.STARTUP
        )
        conn.close()
        return good(batch_text)


class Counting(Fake):
    def __init__(self, *steps: Callable[[str], Proposal]) -> None:
        super().__init__(*steps)
        self.calls = 0

    def propose(self, batch_text: str, session_id: str) -> Proposal:
        self.calls += 1
        return super().propose(batch_text, session_id)


def stamp(home: Path, text: str = "2026-11-01T11:00:00Z") -> None:
    (home / AUTO_STOPPED).parent.mkdir(exist_ok=True)
    (home / AUTO_STOPPED).write_text(text, encoding="utf-8")


def errors(home: Path) -> list[str]:
    path = home / ERROR_LOG
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def row(home: Path, sql: str) -> tuple[object, ...]:
    conn = connect(home / "memory.db")
    found = tuple(conn.execute(sql).fetchone())
    conn.close()
    return found


def test_an_own_session_stops_later_runs(home: Path) -> None:
    pending(home, "a")
    code, _, _ = cli(home, "consolidate", "--auto", llm=Selfish(home))
    assert code == 1
    assert (home / AUTO_STOPPED).read_text(encoding="utf-8") == format_instant(NOW)
    assert errors(home) == [f"{format_instant(NOW)} auto own-session failed"]


def test_nothing_runs_while_stopped(home: Path) -> None:
    pending(home, "a")
    stamp(home)
    llm = Counting(good)
    code, out, err = cli(home, "consolidate", "--auto", llm=llm)
    assert (code, out, llm.calls) == (1, "", 0)
    assert "--resume" in err
    assert row(home, "SELECT status, attempts FROM sessions WHERE id = 1") == ("pending", 0)
    assert row(home, "SELECT count(*) FROM consolidation_runs") == (0,)
    assert not (home / AUTO_LOG).exists()


def test_a_usage_error_comes_before_the_stop(home: Path) -> None:
    stamp(home)
    assert cli(home, "consolidate", "--auto", "next", llm=Fake(good))[0] == 2


@pytest.mark.parametrize("content", ["2026-11-01T11:00:00Z", "", "garbage"])
def test_resume_clears_the_stop_and_runs(home: Path, content: str) -> None:
    pending(home, "a")
    stamp(home, content)
    code, out, _ = cli(home, "consolidate", "--auto", "--resume", llm=Fake(good))
    assert code == 0
    assert "round 1" in out
    assert not (home / AUTO_STOPPED).exists()
    assert row(home, "SELECT status FROM sessions WHERE id = 1") == ("done",)


def test_resume_on_an_empty_queue_clears_the_stop(home: Path) -> None:
    stamp(home)
    assert cli(home, "consolidate", "--auto", "--resume", llm=Fake(good)) == (
        0,
        "nothing to consolidate\n",
        "",
    )
    assert not (home / AUTO_STOPPED).exists()


def test_resume_that_is_still_broken_stops_again(home: Path) -> None:
    pending(home, "a")
    stamp(home, "old")
    assert cli(home, "consolidate", "--auto", "--resume", llm=Selfish(home))[0] == 1
    assert (home / AUTO_STOPPED).read_text(encoding="utf-8") == format_instant(NOW)


def test_an_interrupted_resume_keeps_the_stop(home: Path) -> None:
    pending(home, "a")
    stamp(home)

    def interrupted(_text: str) -> Proposal:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cli(home, "consolidate", "--auto", "--resume", llm=Fake(interrupted))
    assert (home / AUTO_STOPPED).exists()
    assert row(home, "SELECT status, attempts FROM sessions WHERE id = 1") == ("pending", 0)


def unavailable(_text: str) -> Proposal:
    raise ProviderFailed("no claude here", batch_fault=False)


@pytest.mark.parametrize(
    "answer", [unavailable, "bad", "refused"], ids=["unavailable", "bad-answer", "refused"]
)
def test_a_resume_whose_round_failed_keeps_the_stop(home: Path, answer: object) -> None:
    """Wave 2, A4.15: any outcome but own-session cleared the stop, even when no call was
    made (`claude` missing), so the check the stop waits for never ran."""
    pending(home, "a")
    stamp(home)
    chosen = {"bad": bad_answer, "refused": refused}.get(answer, answer)  # type: ignore[call-overload]
    assert cli(home, "consolidate", "--auto", "--resume", llm=Fake(chosen))[0] == 1
    assert (home / AUTO_STOPPED).exists()


def test_without_resume_a_failure_leaves_no_stop(home: Path) -> None:
    pending(home, "a")
    assert cli(home, "consolidate", "--auto", llm=Fake(unavailable))[0] == 1
    assert not (home / AUTO_STOPPED).exists()


def test_a_crash_while_applying_is_a_logged_failure(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, A4.10: any other exception left no log line and no card error, and the
    next timer run paid for the same batch again."""

    def crash(*args: object, **kw: object) -> object:
        raise TypeError("secret-crash-text")

    monkeypatch.setattr("memjoin.core.auto.Applier.apply", crash)
    pending(home, "a")
    code, _, err = cli(home, "consolidate", "--auto", llm=Fake(good))
    assert code == 1
    assert err.count("\n") == 1
    assert "crashed (TypeError)" in err
    log = (home / "logs" / "auto-runs.log").read_text(encoding="utf-8")
    assert " crashed " in log
    assert "secret-crash-text" not in log + err
    assert row(home, "SELECT status, attempts FROM sessions WHERE id = 1") == ("pending", 1)
    errors = (home / "logs" / "hook-errors.log").read_text(encoding="utf-8")
    assert "auto crashed failed" in errors


def test_a_session_that_keeps_crashing_fails_and_the_queue_goes_on(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args: object, **kw: object) -> object:
        raise TypeError("x")

    monkeypatch.setattr("memjoin.core.auto.Applier.apply", crash)
    pending(home, "a")
    for _ in range(3):
        cli(home, "consolidate", "--auto", llm=Fake(good))
    assert row(home, "SELECT status, attempts FROM sessions WHERE id = 1") == ("failed", 3)


def test_resume_without_a_stop_is_a_normal_run(home: Path) -> None:
    pending(home, "a")
    assert cli(home, "consolidate", "--auto", "--resume", llm=Fake(good))[0] == 0


def bad_answer(_text: str) -> Proposal:
    raise ProviderFailed("SECRET-PROVIDER-TEXT", batch_fault=True)


def refused(_text: str) -> Proposal:
    return Proposal("not json", USAGE)


@pytest.mark.parametrize(
    ("step", "word"),
    [
        pytest.param(fails, "unavailable", id="unavailable"),
        pytest.param(bad_answer, "bad-answer", id="bad-answer"),
        pytest.param(refused, "refused", id="refused"),
    ],
)
def test_other_failures_are_reported_and_do_not_stop(
    home: Path, step: Callable[[str], Proposal], word: str
) -> None:
    pending(home, "a")
    assert cli(home, "consolidate", "--auto", llm=Fake(step))[0] == 1
    assert not (home / AUTO_STOPPED).exists()
    assert errors(home) == [f"{format_instant(NOW)} auto {word} failed"]
    assert cli(home, "consolidate", "--auto", llm=Fake(good))[0] == 0


def test_a_failure_shows_on_the_card_with_no_provider_text(home: Path) -> None:
    pending(home, "a")
    cli(home, "consolidate", "--auto", llm=Fake(bad_answer))
    assert error_count(home) == 1
    assert _ERROR_LINE.fullmatch(errors(home)[0])
    assert "SECRET" not in errors(home)[0]


def test_a_good_run_leaves_no_error_line(home: Path) -> None:
    pending(home, "a")
    cli(home, "consolidate", "--auto", llm=Fake(good))
    assert errors(home) == []


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["consolidate", "--resume"], id="alone"),
        pytest.param(["consolidate", "next", "--resume"], id="with-a-step"),
        pytest.param(["consolidate", "--auto", "--resume", "next"], id="auto-and-a-step"),
    ],
)
def test_resume_needs_auto(home: Path, argv: list[str]) -> None:
    assert cli(home, *argv, llm=Fake(good))[0] == 2


def test_an_unreadable_stop_still_stops(home: Path) -> None:
    pending(home, "a")
    (home / AUTO_STOPPED).mkdir(parents=True)
    llm = Counting(good)
    code, _, err = cli(home, "consolidate", "--auto", llm=llm)
    assert (code, llm.calls) == (1, 0)
    assert "--resume" in err


def test_a_stop_that_cannot_be_cleared_warns(home: Path) -> None:
    pending(home, "a")
    (home / AUTO_STOPPED).mkdir(parents=True)
    code, _, err = cli(home, "consolidate", "--auto", "--resume", llm=Fake(good))
    assert code == 0
    assert "could not be cleared" in err


def test_a_stop_that_cannot_be_recorded_warns(home: Path) -> None:
    pending(home, "a")
    (home / "logs").write_text("not a folder", encoding="utf-8")
    code, _, err = cli(home, "consolidate", "--auto", llm=Selfish(home))
    assert code == 1
    assert "could not be recorded" in err
    assert "Traceback" not in err
    assert row(home, "SELECT status, attempts FROM sessions WHERE id = 1") == ("pending", 0)
    assert row(home, "SELECT status FROM consolidation_runs WHERE id = 1") == ("failed",)


def test_a_log_folder_is_made_if_missing(home: Path) -> None:
    pending(home, "a")
    assert not (home / "logs").exists()
    assert cli(home, "consolidate", "--auto", llm=Fake(good))[0] == 0
    assert (home / AUTO_LOG).is_file()
