"""What a PC still has to tell the server (plan 0015, question 1)."""

import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import SchemaTooNewError
from memjoin.core.outbox import Contact, Outbox, open_outbox

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(NOW)


@pytest.fixture
def conn(tmp_path: Path, clock: FixedClock) -> Iterator[sqlite3.Connection]:
    conn = open_outbox(tmp_path, clock)
    yield conn
    conn.close()


@pytest.fixture
def outbox(conn: sqlite3.Connection, clock: FixedClock) -> Outbox:
    return Outbox(conn, clock)


def add(outbox: Outbox, count: int) -> None:
    for n in range(count):
        outbox.add(NOW, "hook", f"s{n}", {"n": n})


def seqs(outbox: Outbox, last_seq: int | None = None) -> list[tuple[int, int]]:
    return [(item.seq, item.prev) for item in outbox.waiting(last_seq)]


def test_an_item_comes_back_as_it_was_put_in(outbox: Outbox) -> None:
    assert outbox.add(NOW, "hook", "s1", {"text": "æ \u2028", "none": None}) == 1
    (item,) = outbox.waiting()
    assert (item.seq, item.prev, item.at, item.kind) == (1, 0, NOW, "hook")
    assert (item.session, item.skip) == ("s1", False)
    assert item.body == {"text": "æ \u2028", "none": None}


def test_what_waits_is_what_has_no_answer_or_the_server_lost(outbox: Outbox) -> None:
    add(outbox, 5)
    for seq in (1, 2, 4):
        outbox.answered(seq, "applied", {})
    assert seqs(outbox) == [(3, 2), (5, 4)]
    assert seqs(outbox, 5) == [(3, 2), (5, 4)]
    assert seqs(outbox, 1) == [(2, 1), (3, 2), (4, 3), (5, 4)]  # restored from a backup
    assert outbox.held() == 2


def test_answered_items_stay_a_week_and_numbers_are_never_used_again(
    outbox: Outbox, clock: FixedClock
) -> None:
    add(outbox, 3)
    outbox.answered(1, "applied", {"a": 1})
    outbox.answered(3, "failed", {})
    clock.advance(timedelta(days=7))
    outbox.prune()
    assert seqs(outbox, 0) == [(1, 0), (2, 1), (3, 2)]
    clock.advance(timedelta(seconds=1))
    outbox.prune()
    assert seqs(outbox, 0) == [(2, 0)]  # it has no answer: never deleted
    add(outbox, 1)
    assert seqs(outbox) == [(2, 0), (4, 2)]


def test_another_hook_leaves_an_answer_that_claude_waits_for(
    outbox: Outbox, conn: sqlite3.Connection
) -> None:
    seq = outbox.add(NOW, "remember", "s1", {})
    outbox.answered(seq, "applied", {"refs": ["f4"], "say": "saved f4"})
    for seconds, kept in ((30, True), (90, False)):
        Outbox(conn, FixedClock(NOW + timedelta(seconds=seconds))).add(NOW, "hook", "s1", {})
        found = outbox.answer(seq)
        assert found is not None
        assert ("say" in found[1]) is kept


def test_only_an_item_that_waits_can_be_given_up(outbox: Outbox) -> None:
    add(outbox, 2)
    outbox.answered(1, "applied", {})
    assert [outbox.skip(seq) for seq in (1, 2, 3)] == [False, True, False]
    assert [item.skip for item in outbox.waiting()] == [True]


def test_the_last_contact(outbox: Outbox, clock: FixedClock) -> None:
    assert outbox.contact() == Contact(None, None, None)
    outbox.stopped({"why": "unreachable"})
    assert outbox.contact() == Contact(None, None, {"why": "unreachable"}, None, 1)
    outbox.heard(-3)
    clock.advance(timedelta(hours=1))
    add(outbox, 2)
    outbox.stopped({"why": "stuck", "seq": 1})
    assert outbox.contact() == Contact(NOW, -3, {"why": "stuck", "seq": 1}, None, 3)


def test_every_outbox_has_an_id_of_its_own(tmp_path: Path, clock: FixedClock) -> None:
    found = set()
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        for _ in range(2):  # opened again: the same
            conn = open_outbox(tmp_path / name, clock)
            found.add((name, Outbox(conn, clock).uuid))
            conn.close()
    assert len(found) == 2 == len({uuid for _, uuid in found})


def test_hooks_that_start_at_once_make_one_outbox(tmp_path: Path, clock: FixedClock) -> None:
    ready, errors = threading.Barrier(8), list[BaseException]()

    def hook() -> None:
        ready.wait()
        try:
            conn = open_outbox(tmp_path, clock)
            Outbox(conn, clock).add(NOW, "hook", "s", {})
            conn.close()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=hook) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    conn = open_outbox(tmp_path, clock)
    assert conn.execute("SELECT count(*) FROM outbox").fetchone()[0] == 1
    assert seqs(Outbox(conn, clock)) == [(n, n - 1) for n in range(1, 9)]
    conn.close()


def test_a_newer_outbox_is_left_alone(tmp_path: Path, conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA user_version = 9")
    with pytest.raises(SchemaTooNewError):
        open_outbox(tmp_path, FixedClock(NOW))


def test_forgetting_takes_the_texts_out(
    outbox: Outbox, conn: sqlite3.Connection, clock: FixedClock
) -> None:
    body = {"seen": {"message": "a text", "event": "Stop"}, "transcript": "/t/a.jsonl"}
    for session in ("gone", "stays", "stays"):
        outbox.add(NOW, "hook", session, body)
    waits = outbox.add(NOW, "hook", "gone", body)  # the server says what becomes of it
    outbox.add(NOW, "remember", "stays", {"asked": {"text": "a text"}})
    for seq in (1, 2, 5):
        outbox.answered(seq, "applied", {"say": "a text"} if seq == 5 else {})
    assert outbox.transcripts().keys() == {"gone", "stays"}
    assert not outbox.forget(["gone"])  # 3 and 4 wait for the server, 5 for Claude
    left = {row["seq"]: row["body"] for row in conn.execute("SELECT seq, body FROM items")}
    assert left.keys() == {2, 3, waits, 5}
    assert "a text" not in left[2]
    assert '"event":"Stop"' in left[2].replace(" ", "")
    assert "a text" in left[3]
    outbox.heard_words(5)
    assert not outbox.forget([])
    for seq in (3, waits):
        outbox.answered(seq, "applied", {})
    assert outbox.forget([])
    assert "a text" not in "".join(row["body"] for row in conn.execute("SELECT body FROM items"))
    assert [seq for seq, _ in seqs(outbox, 0)] == [2, 3, waits]


@pytest.mark.parametrize(("seconds", "gone"), [(60, False), (61, True)])
def test_an_answer_nobody_waits_for_is_forgotten(
    conn: sqlite3.Connection, outbox: Outbox, seconds: int, gone: bool
) -> None:
    outbox.add(NOW, "fix", "s", {"asked": {}})
    outbox.answered(1, "applied", {"refused": "x"})
    later = Outbox(conn, FixedClock(NOW + timedelta(seconds=seconds)))
    assert later.forget([]) == gone
    assert (later.answer(1) is None) == gone


def test_what_this_pc_has_cleaned_up_to(tmp_path: Path, clock: FixedClock) -> None:
    for expected in (None, "x"):
        conn = open_outbox(tmp_path, clock)
        outbox = Outbox(conn, clock)
        assert outbox.forgot() == expected
        outbox.has_forgotten("x")
        conn.close()
