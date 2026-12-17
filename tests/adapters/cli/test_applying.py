"""Another PC's hook applied here (plan 0015, slice 2b): the same rows as if it had happened on
this machine, whatever arrives late, twice or early."""

import errno
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from made_up_days import (
    CWD,
    DAYS,
    LAPTOP,
    LATER,
    NO_GAPS,
    NOW,
    OFFSET,
    PC,
    USER,
    Step,
    a_day,
    at,
    data_home,
    lines,
    log,
    mislead,
    on_one_machine,
    query,
    question,
    reply,
    rows,
    user,
)
from memjoin.adapters.cli import hook, recording
from memjoin.adapters.cli.applying import (
    HookItem,
    Lines,
    add_lines,
    apply_hook,
    known_lines,
)
from memjoin.adapters.cli.recording import Seen, record
from memjoin.core.backups import backup_lock
from memjoin.core.blanking import BLANK
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.devices import Answer, Devices
from memjoin.core.errors import NotYet
from memjoin.core.queue import Queue
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tasks import Tasks
from memjoin.core.transcript_end import TranscriptBehind, end_after
from memjoin.core.transcript_lines import Known
from memjoin.core.transcripts import TRANSCRIPT_LOCK
from memjoin.core.turn_waits import hand_back_times, transcript_waits


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return data_home(tmp_path / "server")


def through_the_server(
    home: Path, steps: list[Step], *, ahead: bool = False, times: int = 1
) -> list[Answer]:
    """`ahead`: every transcript is there whole from the start. `times`: each item is sent
    that often."""
    files = home / "transcripts"
    if ahead:
        for step in steps:
            with (files / f"{step.seen.ext_id}.jsonl").open("a", encoding="utf-8") as file:
                file.writelines(step.new)
    had: dict[str, int] = {}
    sent = {PC: 0, LAPTOP: 0}
    answers = []
    for step in steps:
        ext_id = step.seen.ext_id
        new = Lines(had.get(ext_id, 0), tuple(line.removesuffix("\n") for line in step.new))
        had[ext_id] = had.get(ext_id, 0) + len(step.new)
        sent[step.outbox] += 1
        seq = sent[step.outbox]
        item = HookItem(step.when, step.seen, OFFSET, had[ext_id], None if ahead else new)
        answers += [send(home, seq, item, outbox=step.outbox) for _ in range(times)]
    return answers


def send(
    home: Path,
    seq: int,
    item: HookItem,
    *,
    outbox: str = PC,
    zone: timezone | None = None,
    received: FixedClock | None = None,
) -> Answer:
    received = received or FixedClock(max(LATER.now(), item.at))
    with closing(connect(home / "memory.db")) as conn:
        return apply_hook(
            conn, home, outbox, seq, seq - 1, item, received=received, zone=zone, wait_s=0.1
        )


@pytest.mark.parametrize("pcs", ["one PC", "two PCs"])
@pytest.mark.parametrize("seed", DAYS)
def test_a_day_through_the_server_stores_what_one_machine_stores(
    tmp_path: Path, seed: int, pcs: str
) -> None:
    """One PC also leaves sessions and tasks alone for hours and days. With two, what one of
    them left open is not for the other to close, so there nothing is."""
    if pcs == "one PC":
        steps = a_day(tmp_path, seed)
    else:
        steps = a_day(tmp_path, seed, turns=20, gaps=NO_GAPS, laptop="s2")
    one = data_home(tmp_path / "one")
    on_one_machine(one, steps)
    mislead(steps)
    expected = rows(one)
    for name, times in {"in time": 1, "every item sent twice": 2}.items():
        home = data_home(tmp_path / name)
        answers = through_the_server(home, steps, times=times)
        assert {a.status for a in answers} == {"applied"}, name
        assert all("errors" not in a.result for a in answers), name
        assert rows(home) == expected, name
        assert log(home, "markers.log") == log(one, "markers.log"), name
        assert not list((home / "logs").glob("*-[0-9]*")), name  # no notice files
        assert not (home / "logs" / "last-sweep").exists(), name
        for path in (one / "transcripts").glob("*.jsonl"):  # cleaned again, the same text
            assert (home / "transcripts" / path.name).read_bytes().startswith(path.read_bytes())


def test_lines_from_after_an_item_change_nothing(tmp_path: Path) -> None:
    steps = a_day(tmp_path, 1, ids=("s1",), gaps=NO_GAPS)
    one, home = data_home(tmp_path / "one"), data_home(tmp_path / "ahead")
    on_one_machine(one, steps)
    mislead(steps)
    through_the_server(home, steps, ahead=True)
    assert rows(home) == rows(one)


def test_the_made_up_days_hold_what_they_are_here_to_test(tmp_path: Path) -> None:
    """Else the comparison above could pass on empty days."""
    home = data_home(tmp_path / "one")
    waits = hand_backs = 0
    for seed in DAYS:
        folder = tmp_path / str(seed)
        folder.mkdir()
        steps = a_day(folder, seed)
        on_one_machine(home, steps)
        said = [json.loads(line) for step in steps for line in step.new]
        waits += len(transcript_waits(said))
        hand_backs += len(hand_back_times(said))
    assert waits > 3
    assert hand_backs > 3
    titles = [t for (t,) in query(home, "SELECT title FROM tasks")]
    assert {title[0] for title in titles} >= {"A", "B", "C", "M"}
    assert query(home, "SELECT count(*) FROM tasks WHERE status = 'done' AND active_s > 0")[0][0]
    assert query(home, "SELECT count(*) FROM task_sizes")[0][0]
    assert query(home, "SELECT count(*) FROM tasks WHERE status = 'dropped'")[0][0] > 1
    assert query(home, "SELECT count(*) FROM time_events WHERE kind = 'end'")[0][0] > 9
    assert query(home, "SELECT count(*) FROM time_events WHERE window_s = 1800")[0][0]
    assert query(home, "SELECT count(*) FROM facts WHERE key = 'learning.mode'")[0][0]
    assert "caught up" in log(home, "markers.log")


def test_a_session_is_read_as_far_as_its_pc_had_it(home: Path) -> None:
    """Questions answered later, and another session's, are read in full or not at all."""
    for seq, ext_id in enumerate(("s1", "s2"), 1):
        send(home, seq, item("SessionStart", 0, ext_id=ext_id))
        put(home, *question(1, at(1), at(30)), *question(2, at(40), at(70)), ext_id=ext_id)
    files = home / "transcripts"
    with closing(connect(home / "memory.db")) as conn:

        def waits(end: int | None, *, bounded: bool = True) -> list[int]:
            ends = {"s1": end} if bounded else {}
            tasks = Tasks(conn, LATER, None, files, ends=ends)
            return [len(tasks._pauses(session_id)) for session_id in (1, 2)]

        assert waits(end_after(files / "s1.jsonl", 2)) == [1, 2]
        assert waits(end_after(files / "s1.jsonl", 4)) == [2, 2]
        assert waits(0) == [0, 2]
        assert waits(None, bounded=False) == [2, 2]
        known = Tasks(conn, LATER, None, files, ends={"s1": None})
        assert known._freshest_lines(known._session(1)) is None  # unknown, not "no waits"


# --- one item ---


def put(home: Path, *entries: dict[str, Any], ext_id: str = "s1") -> None:
    with (home / "transcripts" / f"{ext_id}.jsonl").open("a", encoding="utf-8") as file:
        file.writelines(lines(*entries))


def item(event: str, minute: float, to: int | None = 0, **fields: Any) -> HookItem:
    seen = Seen(event, fields.pop("ext_id", "s1"), CWD, "/pc/s1.jsonl", USER, **fields)
    return HookItem(at(minute), seen, OFFSET, to)


def disk_full(*args: object, **kwargs: object) -> None:
    raise OSError(errno.ENOSPC, "full")


def open_turn(home: Path) -> None:
    """Items 1 and 2: a start and a prompt. The turn's first lines are in the file."""
    send(home, 1, item("SessionStart", 0))
    send(home, 2, item("UserPromptSubmit", 1))
    put(home, user("go", at(1)), reply('memjoin: task+ "Plot" feature 20m', at(2)))


def test_an_item_waits_for_its_lines(home: Path) -> None:
    open_turn(home)
    stop = item("Stop", 9, to=3, message="Done.")
    before = rows(home)
    with pytest.raises(TranscriptBehind) as caught:
        send(home, 3, stop)
    assert (caught.value.have, caught.value.want) == (2, 3)
    assert rows(home) == before
    put(home, reply("Done.", at(8), "end_turn"))
    assert send(home, 3, stop).status == "applied"
    assert query(home, "SELECT title FROM tasks") == [("Plot",)]


def test_lines_come_with_their_item_and_stay_once(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The item is undone by a full disk, its lines are not: sent again, they are skipped."""
    open_turn(home)
    new = Lines(2, tuple(line[:-1] for line in lines(reply("Done.", at(8), "end_turn"))))
    stop = replace(item("Stop", 9, to=3, message="Done."), lines=new)
    with monkeypatch.context() as patch:
        patch.setattr(Sessions, "checkpoint", disk_full)
        with pytest.raises(OSError, match="full"):
            send(home, 3, stop)
    assert send(home, 3, stop).status == "applied"
    assert query(home, "SELECT title FROM tasks") == [("Plot",)]
    assert (home / "transcripts" / "s1.jsonl").read_bytes().count(b"\n") == 3


def test_lines_that_never_come_stop_nothing(home: Path) -> None:
    """Claude Code deleted the file, or wrote another one: what is here is all there is."""
    open_turn(home)
    with (home / "transcripts" / "s1.jsonl").open("ab") as file:
        file.write(lines(reply('memjoin: task+ "Half" feature 20m', at(3)))[0].encode()[:-1])
    stop = replace(item("Stop", 9, to=None, message="Done."), short="rewritten")
    assert send(home, 3, stop) == Answer(3, "applied", {"transcript": "rewritten"})
    assert query(home, "SELECT title FROM tasks") == [("Plot",)]
    alone = replace(item("SessionEnd", 10, to=None, ext_id="s9"), short="missing")
    assert send(home, 4, alone) == Answer(4, "applied", {"transcript": "missing"})
    assert query(home, "SELECT copied_at FROM sessions WHERE ext_id = 's9'") == [(None,)]
    with closing(connect(home / "memory.db")) as conn:  # nothing to wait for
        skipped = Queue(conn, FixedClock(at(11)), home / "transcripts").prefilter([])
    assert [s.ext_id for s in skipped] == ["s9"]


def denied_for(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
    def opened(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == name:
            raise PermissionError(errno.EACCES, "denied")
        return real(self, *args, **kwargs)

    return opened


@pytest.mark.parametrize("method", ["open", "stat"])
def test_a_transcript_that_cant_be_read_now_costs_no_task(
    home: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """On one PC it costs the task line; an applied item never comes again."""
    open_turn(home)
    put(home, *question(1, at(3), at(5)))
    stop = item("Stop", 9, to=4, message="x\nmemjoin: task done")
    before = rows(home)
    with monkeypatch.context() as patch:
        patch.setattr(Path, method, denied_for("s1.jsonl", getattr(Path, method)))
        with pytest.raises(PermissionError):
            send(home, 3, stop)
    assert rows(home) == before
    assert log(home, "hook-errors.log") == log(home, "markers.log") == ""
    assert send(home, 3, stop).status == "applied"
    assert query(home, "SELECT title, status FROM tasks") == [("Plot", "done")]


def test_a_step_that_fails_for_good_is_named_and_the_others_are_kept(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise ValueError("private words")

    open_turn(home)
    monkeypatch.setattr(recording, "apply_turn_lines", broken)
    answer = send(home, 3, item("Stop", 9, to=2, message="x\nmemjoin: mode build"))
    assert answer == Answer(3, "applied", {"errors": [["start-line", "ValueError"]]})
    assert query(home, "SELECT text FROM facts WHERE key = 'learning.mode'") == [("build",)]
    assert log(home, "hook-errors.log").split()[1:] == ["Stop", "start-line", "ValueError"]


def test_a_broken_item_is_failed_and_the_next_one_applies(home: Path) -> None:
    assert send(home, 1, item("Odd", 0)) == Answer(1, "failed", {"error": "ValueError"})
    assert send(home, 2, replace(item("SessionStart", 0), offset_min=9999)).status == "failed"
    assert rows(home)["sessions"] == []
    assert send(home, 3, item("SessionStart", 0)).status == "applied"


def test_notices_go_back_in_the_answer(home: Path) -> None:
    open_turn(home)
    answer = send(home, 3, item("Stop", 14, to=0, message="x\nmemjoin: task done"))
    assert answer.result == {"notices": ["refused-end", "untimed"]}
    send(home, 4, item("UserPromptSubmit", 15))
    broad = item("Stop", 16, message="x\nmemjoin: mode build", ext_id="s2")
    broad = replace(broad, seen=replace(broad.seen, cwd=USER))
    assert send(home, 5, broad).result == {"notices": ["refused-mode"]}
    assert {p.name for p in (home / "logs").iterdir()} == {"markers.log"}


def test_an_item_that_is_undone_writes_no_log(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    open_turn(home)
    stop = item("Stop", 9, to=0, message="x\nmemjoin: task done")  # refused: a marker note
    with monkeypatch.context() as patch:
        patch.setattr(Sessions, "checkpoint", disk_full)  # a later step
        with pytest.raises(OSError, match="full"):
            send(home, 3, stop)
    assert not (home / "logs").exists()
    send(home, 3, stop)
    send(home, 3, stop)
    assert log(home, "markers.log").count("\n") == 1


@pytest.mark.parametrize(
    ("configured", "offset", "applied"),
    [(None, 60, True), (None, 0, False), (timezone(timedelta(hours=1)), 0, True)],
)
def test_the_pcs_date_decides_unless_a_zone_is_configured(
    home: Path, configured: timezone | None, offset: int, applied: bool
) -> None:
    """23:30 UTC is the next day at +01:00, where `until` that day is already over."""
    when = datetime(2026, 12, 15, 23, 30, tzinfo=UTC)
    seen = Seen("Stop", "s1", CWD, None, USER, message="x\nmemjoin: mode build until 2026-12-16")
    send(home, 1, HookItem(when, seen, offset, None), zone=configured)
    over = query(home, "SELECT count(*) FROM facts WHERE key = 'learning.mode'") == [(0,)]
    assert over is applied


def test_no_file_yet_reads_as_a_missing_one(home: Path, tmp_path: Path) -> None:
    """Then only a prompt Claude Code wrote itself is known to be inside the turn."""
    one = data_home(tmp_path / "one")
    put(home, user("[Request interrupted by user]", at(5)))  # came later
    steps = [
        item("UserPromptSubmit", 1, None),
        item("UserPromptSubmit", 3, None),
        item("UserPromptSubmit", 4, None, hand_back=True),
        item("Stop", 9, None, message='memjoin: task+ "A" feature 20m'),
    ]
    for seq, step in enumerate(steps, 1):
        send(home, seq, step)
        with closing(connect(one / "memory.db")) as conn:
            zone = timezone(timedelta(minutes=OFFSET))
            record(step.seen, conn, one, FixedClock(step.at), zone)
    assert rows(home) == rows(one)
    assert len(rows(home)["time_events"]) == 3


def test_a_forgotten_session_stays_forgotten_and_blocks_nothing(home: Path) -> None:
    open_turn(home)
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("UPDATE sessions SET forgotten_at = '2026-12-15T12:05:00Z'")
    (home / "transcripts" / "s1.jsonl").unlink()
    before = rows(home)
    stop = item("Stop", 9, to=40, message='x\nmemjoin: task+ "Plot" feature 20m')
    assert send(home, 3, stop) == Answer(3, "applied", {})
    assert rows(home) == before


# --- whose session it is ---


@pytest.mark.parametrize(
    "event", ["SessionStart", "UserPromptSubmit", "Stop", "StopFailure", "PreCompact", "SessionEnd"]
)
def test_a_session_belongs_to_the_pc_that_sent_its_first_event(home: Path, event: str) -> None:
    send(home, 1, item(event, 0), outbox=LAPTOP)
    owner = "SELECT d.name FROM sessions s JOIN devices d ON d.id = s.device_id"
    assert query(home, owner) == [("laptop",)]


def test_a_session_from_before_the_move_becomes_the_pcs(home: Path) -> None:
    """Set before anything is read: its old path may exist here."""
    with closing(connect(home / "memory.db")) as conn:
        Sessions(conn, FixedClock(NOW)).start(
            "s1", cwd=CWD, transcript_src="/old.jsonl", source=StartSource.STARTUP
        )
    send(home, 1, item("UserPromptSubmit", 1))
    assert query(home, "SELECT device_id FROM sessions") == [(1,)]


def test_another_pcs_session_is_left_alone(home: Path) -> None:
    open_turn(home)
    before = rows(home)
    for seq in range(1, 6):  # never `failed`: that would stop the laptop's queue
        answer = send(home, seq, item("Stop", 9, to=2, message="x"), outbox=LAPTOP)
        assert answer == Answer(seq, "applied", {"errors": [["session", "OtherDevice"]]})
    assert rows(home) == before


def test_a_new_outbox_goes_on_with_the_pcs_sessions(home: Path) -> None:
    open_turn(home)
    with closing(connect(home / "memory.db")) as conn:
        new = Devices(conn, LATER).add("outbox-pc-2", "pc")
    answer = send(home, 1, item("Stop", 9, to=2, message="Done."), outbox="outbox-pc-2")
    assert answer == Answer(1, "applied", {})
    assert query(home, "SELECT device_id FROM sessions") == [(new.id,)]
    assert query(home, "SELECT title FROM tasks") == [("Plot",)]


# --- what follows ---


def in_lines(*entries: dict[str, Any], first: int = 0) -> Lines:
    return Lines(first, tuple(line[:-1] for line in lines(*entries)))


def start(minute: float, ext_id: str, **fields: Any) -> HookItem:
    return item("SessionStart", minute, None, ext_id=ext_id, **fields)


def ends(home: Path) -> dict[str, tuple[str | None, str | None]]:
    found = query(home, "SELECT ext_id, end_reason, ended_at FROM sessions")
    return {ext_id: (reason, when) for ext_id, reason, when in found}


def test_a_session_end_closes_its_times_and_hands_it_to_the_consolidation(home: Path) -> None:
    """The wait at the end of its transcript counts as on one machine: SessionEnd reads it."""
    open_turn(home)
    waited = in_lines(*question(1, at(5), at(45)), first=2)
    send(home, 3, replace(item("Stop", 50, to=4, message="Done."), lines=waited))
    assert send(home, 4, item("SessionEnd", 60, to=4)) == Answer(4, "applied", {})
    assert query(home, "SELECT count(*) FROM task_spans WHERE ended_at IS NULL") == [(0,)]
    (active,) = query(home, "SELECT active_s FROM tasks")[0]
    assert active < 25 * 60  # 49 minutes, 40 of them waiting for the user
    assert query(home, "SELECT status, copied_at FROM sessions") == [
        ("pending", "2026-12-15T13:00:00Z")
    ]
    with closing(connect(home / "memory.db")) as conn:
        assert len(Queue(conn, LATER, home / "transcripts").candidates()) == 1


def test_a_closing_step_that_fails_costs_only_itself(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise ValueError("private words")

    open_turn(home)
    before = rows(home)
    with monkeypatch.context() as patch:
        patch.setattr(Tasks, "close_spans", disk_full)
        with pytest.raises(OSError, match="full"):
            send(home, 3, item("SessionEnd", 4, to=2))
    assert rows(home) == before
    monkeypatch.setattr(Tasks, "close_spans", broken)
    answer = send(home, 3, item("SessionEnd", 4, to=2))
    assert answer.result == {"errors": [["tasks", "ValueError"]]}
    assert query(home, "SELECT copied_at FROM sessions") == [("2026-12-15T12:04:00Z",)]


def test_a_start_ends_what_the_pc_left_open_and_nobody_elses(home: Path) -> None:
    send(home, 1, start(0, "edge"))
    send(home, 2, start(-1, "left"))
    send(home, 3, start(-60, "written"))
    put(home, user("late", at(1)), {"type": "summary"}, ext_id="written")
    send(home, 1, start(-500, "laptops"), outbox=LAPTOP)
    with closing(connect(home / "memory.db")) as conn:
        own = Sessions(conn, FixedClock(at(-500)))
        own.start("servers", cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    answer = send(home, 4, start(360, "new"))
    assert answer.result == {"swept": ["left"]}
    still = (None, None)
    assert ends(home) == {
        "edge": still,  # 6 hours, not more
        "left": ("lost", "2026-12-15T11:59:00Z"),
        "written": still,  # its last line is from later than its last hook
        "laptops": still,
        "servers": still,
        "new": still,
    }
    with closing(connect(home / "memory.db")) as conn:
        hook._job("_sweep", ["-"], conn, home, FixedClock(at(400)))  # the server's own
    assert {name for name, (reason, _) in ends(home).items() if reason} == {"left", "servers"}


def test_a_new_outbox_ends_what_the_lost_one_left_open(home: Path) -> None:
    send(home, 1, start(0, "left"))
    with closing(connect(home / "memory.db")) as conn:
        Devices(conn, LATER).add("outbox-pc-2", "pc")
    assert send(home, 1, start(400, "new"), outbox="outbox-pc-2").result == {"swept": ["left"]}


@pytest.mark.parametrize("stamp", ["soon", "", None])
def test_a_line_without_a_usable_time_ends_no_sweep(home: Path, stamp: str | None) -> None:
    send(home, 1, start(0, "left"))
    put(home, {"type": "user", "timestamp": stamp}, ext_id="left")
    assert send(home, 2, start(400, "new")).result == {"swept": ["left"]}


def test_a_session_ended_too_soon_goes_on_as_if_it_never_was(home: Path, tmp_path: Path) -> None:
    """A turn of over 6 hours sends nothing meanwhile; on one machine its file shows it."""
    results = []
    for name in ("not swept", "swept"):
        home = data_home(tmp_path / name)
        open_turn(home)
        send(home, 3, item("Stop", 3, to=2, message="Done."))
        send(home, 4, item("UserPromptSubmit", 4, to=2))
        other = send(home, 5, start(400 if name == "swept" else 5, "other"))
        assert other.result == ({"swept": ["s1"]} if name == "swept" else {})
        done = item("Stop", 410, to=2, message="x\nmemjoin: task done")
        assert send(home, 6, done).status == "applied"
        results.append(query(home, "SELECT title, status, active_s FROM tasks"))
        assert ends(home)["s1"] == (None, None)
    assert results[0] == results[1]


def test_a_stop_a_day_after_the_last_sweep_sweeps_once(home: Path) -> None:
    send(home, 1, start(0, "left"))
    send(home, 2, start(1, "going"))
    day = 24 * 60
    stop = [item("Stop", m, None, ext_id="going", message="x") for m in (1 + day, 2 + day, 3 + day)]
    assert send(home, 3, stop[0]).result == {}  # a day, not more
    assert send(home, 4, stop[1]).result == {"swept": ["left"]}
    send(home, 5, start(3 + day - 1000, "older"))  # ended by nothing: the sweep just ran
    assert send(home, 6, stop[2]).result == {}


def test_a_clock_far_ahead_sweeps_once_a_day_too(home: Path) -> None:
    send(home, 1, start(0, "s1"), received=FixedClock(at(0)))
    ahead = item("Stop", 60 * 24 * 30, None, message="x")
    assert send(home, 2, ahead, received=FixedClock(at(60))).result == {}
    assert query(home, "SELECT swept_at FROM devices WHERE name = 'pc'") == [
        ("2026-12-15T12:00:00Z",)
    ]


def days(number: float) -> float:
    return number * 24 * 60


def task_status(home: Path) -> str:
    return str(query(home, "SELECT status FROM tasks")[0][0])


def test_a_silent_laptops_task_waits_for_it(home: Path) -> None:
    """It may hold more work on that task; a laptop that is gone for good holds none."""
    start_task = item("Stop", 1, None, message='x\nmemjoin: task+ "Plot" feature 20m')
    send(home, 1, start_task, outbox=LAPTOP)
    send(home, 1, start(days(8), "a"))
    assert task_status(home) == "active"
    (home.parent / "copy").mkdir()
    with closing(connect(home / "memory.db")) as conn, conn:
        conn.execute("VACUUM INTO ?", (str(home.parent / "copy" / "memory.db"),))
    send(home, 2, start(days(8) + 1, "b"), outbox=LAPTOP)  # heard from: nothing more came
    assert task_status(home) == "dropped"
    with closing(connect(home.parent / "copy" / "memory.db")) as conn:
        conn.execute("UPDATE devices SET retired_at = '2026-12-16T00:00:00Z' WHERE name = 'laptop'")
    send(home.parent / "copy", 2, start(days(8) + 2, "c"))
    assert task_status(home.parent / "copy") == "dropped"


def test_a_pcs_clock_far_ahead_drops_nobody_elses_task(home: Path) -> None:
    with closing(connect(home / "memory.db")) as conn:
        record(
            item("Stop", 1, message='x\nmemjoin: task+ "Plot" feature 20m').seen,
            conn,
            home,
            FixedClock(at(1)),
            None,
        )
    send(home, 1, start(days(400), "a"), received=FixedClock(at(60)))
    assert task_status(home) == "active"
    assert query(home, "SELECT last_at, swept_at FROM devices WHERE name = 'pc'") == [
        ("2026-12-15T13:00:00Z", "2026-12-15T13:00:00Z")
    ]


def test_an_end_reads_its_session_no_further(home: Path, tmp_path: Path) -> None:
    """A question answered after the end was no waiting yet."""
    found = []
    for name in ("in time", "late"):
        home = data_home(tmp_path / name)
        open_turn(home)
        asked, answered = question(1, at(5), at(45))
        put(home, asked)
        if name == "late":
            put(home, answered)
        send(home, 3, item("Stop", 50, to=3, message="Done."))
        send(home, 4, item("SessionEnd", 60, to=3))
        found.append(query(home, "SELECT active_s FROM tasks"))
    assert found[0] == found[1]


def test_a_forgotten_session_still_ends_like_one_here(home: Path) -> None:
    """Its start looks for sessions left open, and its end closes its times."""
    open_turn(home)
    send(home, 3, item("Stop", 3, to=2, message="Done."))
    send(home, 4, start(4, "left"))
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("UPDATE sessions SET forgotten_at = '2026-12-15T12:05:00Z' WHERE id = 1")
        conn.execute("UPDATE sessions SET ended_at = '2026-12-15T12:05:00Z' WHERE id = 1")
    assert send(home, 5, start(400, "s1")).result == {"swept": ["left"]}
    send(home, 6, item("SessionEnd", 401))
    assert query(home, "SELECT count(*) FROM task_spans WHERE ended_at IS NULL") == [(0,)]


def test_a_forgotten_sessions_end_notes_no_copy(home: Path) -> None:
    open_turn(home)
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("UPDATE sessions SET forgotten_at = '2026-12-15T12:05:00Z'")
    (home / "transcripts" / "s1.jsonl").unlink()
    more = replace(item("SessionEnd", 9, to=3), lines=in_lines(user("more", at(8)), first=2))
    assert send(home, 3, more) == Answer(3, "applied", {})
    assert query(home, "SELECT copied_at FROM sessions") == [(None,)]
    assert not (home / "transcripts" / "s1.jsonl").exists()


# --- lines ahead of their item ---


def known_by(home: Path, outbox: str, ext_id: str) -> Known | None:
    with closing(connect(home / "memory.db")) as conn:
        return known_lines(conn, home, outbox, ext_id)


def test_who_may_send_lines_of_a_session(home: Path) -> None:
    open_turn(home)
    assert known_by(home, PC, "s1") == Known(2)
    assert known_by(home, PC, "not here yet") is None  # no file name
    assert known_by(home, PC, "new") == Known(0)
    assert known_by(home, LAPTOP, "s1") is None
    with closing(connect(home / "memory.db")) as conn:
        for ext_id in ("new", "s1"):
            add_lines(conn, home, LAPTOP, ext_id, Lines(0, ("a", "b", "c")))
        Devices(conn, LATER).add("outbox-pc-2", "pc")
        assert known_lines(conn, home, "outbox-pc-2", "s1") == Known(2)
        conn.execute("UPDATE sessions SET forgotten_at = '2026-12-15T12:05:00Z'")
        assert known_lines(conn, home, "outbox-pc-2", "s1") is None
    assert known_by(home, PC, "new") == Known(3)


def test_a_line_forgotten_before_it_came_arrives_blank(home: Path) -> None:
    open_turn(home)
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("INSERT INTO forgotten_lines (session_id, line) VALUES (1, 3)")
        conn.execute("INSERT INTO forgotten_entries (entry_uuid) VALUES ('u-5')")
        add_lines(conn, home, PC, "s1", Lines(2, ("two", "three", "four", '{"uuid": "u-5"}')))
    kept = (home / "transcripts" / "s1.jsonl").read_text(encoding="utf-8").splitlines()[2:]
    assert kept == ["two", BLANK, "four", BLANK]


def test_a_busy_transcripts_lock_means_later(home: Path) -> None:
    with backup_lock(home / TRANSCRIPT_LOCK), pytest.raises(NotYet, match="in use"):
        send(home, 1, item("SessionStart", 0))
    assert send(home, 1, item("SessionStart", 0)).status == "applied"


def test_nothing_here_copies_another_pcs_file(home: Path, tmp_path: Path) -> None:
    src = tmp_path / "s1.jsonl"
    src.write_text("".join(lines(user("a lie", at(0)))), encoding="utf-8")
    put(home, user("go", at(1)))
    kept = (home / "transcripts" / "s1.jsonl").read_bytes()
    end = item("SessionEnd", 2)
    send(home, 1, replace(end, seen=replace(end.seen, transcript_src=str(src))))
    with closing(connect(home / "memory.db")) as conn:
        assert Sessions(conn, LATER).uncopied(limit=9) == []
        env = {"MEMORY_HOME": str(home)}
        hook.main(["_copy", "s1"], stdin=b"", stdout=None, env=env, now=at(3), spawn=print)  # type: ignore[arg-type]
        assert (home / "transcripts" / "s1.jsonl").read_bytes() == kept


def test_a_lost_answer_after_the_commit_is_told_again(home: Path) -> None:
    open_turn(home)
    stop = item("Stop", 14, to=0, message="x\nmemjoin: task done")
    first = send(home, 3, stop)
    put(home, user("more", at(20)))
    assert send(home, 3, stop) == first


def test_a_full_database_undoes_the_item(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*args: object, **kwargs: object) -> None:
        exc = sqlite3.OperationalError("full")
        exc.sqlite_errorcode = sqlite3.SQLITE_FULL
        raise exc

    open_turn(home)
    before = rows(home)
    with monkeypatch.context() as patch:
        patch.setattr("memjoin.core.tasks.predict_start", full)  # swallowed deep in core
        with pytest.raises(sqlite3.OperationalError):
            send(home, 3, item("Stop", 9, to=2, message="Done."))
    assert rows(home) == before
