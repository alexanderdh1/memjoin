"""`forget`'s transcript scan (slice 6 cycle 11a): every copy loses the whole lines that hold a
forgotten text, recorded first so every later copy blanks them again."""

import json
import os
import sqlite3
import unicodedata
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memjoin.core import forget_files
from memjoin.core.blanking import BLANK
from memjoin.core.clock import FixedClock
from memjoin.core.errors import StorageError
from memjoin.core.forget import RemovalSet
from memjoin.core.forget_files import LockLostError, TranscriptScrub, blank_transcripts
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.transcripts import copy_transcript

NOW = datetime(2026, 11, 6, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
ANCHOR = "uses uv daily for builds"


class Lock:
    def __init__(self, lose_after: int | None = None) -> None:
        self.checks = 0
        self.refreshes = 0
        self.lose_after = lose_after

    def held(self) -> bool:
        self.checks += 1
        return self.lose_after is None or self.checks <= self.lose_after

    def refresh(self) -> None:
        self.refreshes += 1


@pytest.fixture
def tdir(tmp_path: Path) -> Path:
    d = tmp_path / "transcripts"
    d.mkdir()
    return d


def session(conn: sqlite3.Connection, ext: str, src: Path | None = None) -> int:
    started = Sessions(conn, CLOCK).start(
        ext, cwd="/w", transcript_src=str(src) if src else None, source=StartSource.STARTUP
    )
    return started.id


def user(text: str, uuid: str) -> str:
    return json.dumps({"type": "user", "uuid": uuid, "message": {"role": "user", "content": text}})


def assistant(text: str, uuid: str) -> str:
    content = [{"type": "text", "text": text}]
    return json.dumps(
        {"type": "assistant", "uuid": uuid, "message": {"role": "assistant", "content": content}}
    )


def tool_result(text: str, uuid: str) -> str:
    content = [{"type": "tool_result", "tool_use_id": "t1", "content": text}]
    return json.dumps({"type": "user", "uuid": uuid, "message": {"content": content}})


def write(tdir: Path, ext: str, lines: list[str], end: str = "\n") -> Path:
    path = tdir / f"{ext}.jsonl"
    path.write_bytes("".join(line + end for line in lines).encode())
    return path


def lines_of(path: Path) -> list[bytes]:
    return path.read_bytes().split(b"\n")[:-1]


def rs(**kw: Any) -> RemovalSet:
    return replace(RemovalSet(texts=(ANCHOR,)), **kw)


def rows(conn: sqlite3.Connection, table: str) -> list[tuple[Any, ...]]:
    return sorted(tuple(r) for r in conn.execute(f"SELECT * FROM {table}"))


def run(
    conn: sqlite3.Connection, tdir: Path, removal: RemovalSet, lock: Lock | None = None
) -> TranscriptScrub:
    return blank_transcripts(conn, removal, transcripts=tdir, lock=lock or Lock())


def filler(n: int) -> list[str]:
    return [user(f"unrelated line {i}", f"f-{i}") for i in range(n)]


# --- what matches ---


def test_the_line_holding_the_text_goes_and_nothing_else(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    s = session(conn, "aaa")
    lines = [*filler(3), user(f"I {ANCHOR} now", "u-hit"), *filler(2)]
    path = write(tdir, "aaa", lines)
    before = lines_of(path)
    result = run(conn, tdir, rs())
    after = lines_of(path)
    assert after[3] == BLANK.encode()
    assert [a for i, a in enumerate(after) if i != 3] == [b for i, b in enumerate(before) if i != 3]
    assert rows(conn, "forgotten_lines") == [(s, 3)]
    assert rows(conn, "forgotten_entries") == [("u-hit",)]
    assert result == TranscriptScrub(files=("aaa.jsonl",), lines=1, entries=1)


@pytest.mark.parametrize(
    ("anchor", "text"),
    [
        (ANCHOR, "Uses   UV\ndaily For\tbuilds"),  # case and spacing
        ("final draft of the essay", "the ﬁnal draft of the essay"),  # NFKC: fi ligature
    ],
)
def test_case_spacing_and_unicode_forms_match(
    conn: sqlite3.Connection, tdir: Path, anchor: str, text: str
) -> None:
    session(conn, "aaa")
    write(tdir, "aaa", [user(text, "u1")])
    assert run(conn, tdir, rs(texts=(anchor,))).lines == 1


def test_escapes_and_decomposed_letters_match(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    anchor = 'says "hej" to Søren daily'  # quotes and æøå in the anchor (NFC)
    text = unicodedata.normalize("NFD", anchor)
    line = json.dumps({"type": "user", "uuid": "u1", "message": {"content": text}})
    assert "\\u" in line  # stored escaped, as JSON writers may
    assert '\\"' in line
    write(tdir, "aaa", [line])
    assert run(conn, tdir, rs(texts=(anchor,))).lines == 1


def test_nested_text_and_tool_output_match(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    path = write(
        tdir,
        "aaa",
        [
            assistant(f"so you {ANCHOR}", "a1"),
            tool_result(f"notes: {ANCHOR}", "r1"),
            user("ok", "u2"),
        ],
    )
    assert run(conn, tdir, rs()).lines == 2
    assert lines_of(path)[2] != BLANK.encode()


def test_no_match_across_two_fields(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    line = json.dumps({"type": "user", "uuid": "u1", "a": "it uses uv daily", "b": "for builds"})
    write(tdir, "aaa", [line])
    assert run(conn, tdir, rs()).lines == 0


def test_key_names_never_match(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    line = json.dumps({"type": "user", "uuid": "u1", "toolUseResult_original": 1})
    write(tdir, "aaa", [line])
    assert run(conn, tdir, rs(texts=("toolUseResult_original",))).lines == 0


def test_an_unparseable_line_matches_on_its_literal_text(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    session(conn, "aaa")
    tail = '{"type":"user","message":{"content":"USES  uv daily for BUILDS'
    escaped = '{"type":"user","message":{"content":"S\\u00f8ren says hej every day'
    path = write(tdir, "aaa", [tail, escaped])
    assert run(conn, tdir, rs(texts=(ANCHOR, "Søren says hej every day"))).lines == 1
    assert lines_of(path)[1] == escaped.encode()  # literal only: escapes aren't decoded


def test_a_short_text_is_never_scanned(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    write(tdir, "aaa", [user("uses uv all the time", "u1")])
    assert run(conn, tdir, rs(texts=("uses uv  ",))).lines == 0  # 7 characters normalised


def test_one_text_on_several_lines_blanks_them_all(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, "aaa")
    path = write(tdir, "aaa", [user(ANCHOR, "u1"), user("x", "u2"), assistant(ANCHOR, "a3")])
    assert run(conn, tdir, rs()).lines == 2
    assert [line == BLANK.encode() for line in lines_of(path)] == [True, False, True]
    assert rows(conn, "forgotten_lines") == [(s, 0), (s, 2)]


def test_a_blank_line_is_skipped(conn: sqlite3.Connection, tdir: Path) -> None:
    # A forgotten session's uuid-less lines are matched byte for byte elsewhere; its blank
    # lines must not count as such a line.
    gone = session(conn, "ccc")
    session(conn, "aaa")
    write(tdir, "ccc", [BLANK, user("private", "c-1")])
    write(tdir, "aaa", [BLANK, user("x", "u1")])
    assert run(conn, tdir, rs(texts=(), session=gone)).files == ()


# --- by entry uuid, and a forgotten session ---


def test_an_entry_uuid_matches_in_any_copy(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, "bbb")
    path = write(tdir, "bbb", [user("resumed text", "e-1"), user("new", "e-9")])
    result = run(conn, tdir, rs(texts=(), entry_uuids=frozenset({"e-1", "e-2"})))
    assert [line == BLANK.encode() for line in lines_of(path)] == [True, False]
    assert rows(conn, "forgotten_entries") == [("e-1",), ("e-2",)]
    assert rows(conn, "forgotten_lines") == [(s, 0)]
    assert result.entries == 2


def test_a_forgotten_sessions_copy_is_removed(conn: sqlite3.Connection, tdir: Path) -> None:
    gone = session(conn, "ccc")
    own = write(tdir, "ccc", [user("private", "c-1"), user("late entry", "c-2")])
    removal = rs(texts=(), session=gone, entry_uuids=frozenset({"c-1"}))  # c-2 came later
    result = run(conn, tdir, removal)
    assert not own.exists()
    assert result.removed_copy is True
    assert rows(conn, "forgotten_entries") == [("c-1",), ("c-2",)]  # read again before removal
    assert rows(conn, "forgotten_lines") == []


def test_no_copy_to_remove_is_fine(conn: sqlite3.Connection, tdir: Path) -> None:
    gone = session(conn, "ccc")
    assert run(conn, tdir, rs(texts=(), session=gone)).removed_copy is False


def test_a_resumed_copy_loses_the_forgotten_sessions_lines_without_uuids(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    gone = session(conn, "ccc")
    session(conn, "ddd")
    summary = json.dumps({"type": "summary", "summary": "talked about the move", "leafUuid": "c-1"})
    write(tdir, "ccc", [summary, user("private", "c-1")])
    resumed = write(tdir, "ddd", [summary, user("private", "c-1"), user("new work", "d-1")])
    run(conn, tdir, rs(texts=(), session=gone, entry_uuids=frozenset({"c-1"})))
    assert [line == BLANK.encode() for line in lines_of(resumed)] == [True, True, False]


def test_a_line_without_a_uuid(conn: sqlite3.Connection, tdir: Path) -> None:
    s = session(conn, "aaa")
    line = json.dumps({"type": "summary", "summary": f"the user {ANCHOR}"})
    write(tdir, "aaa", [line])
    assert run(conn, tdir, rs()).lines == 1
    assert rows(conn, "forgotten_lines") == [(s, 0)]
    assert rows(conn, "forgotten_entries") == []


def test_an_orphan_copy_is_blanked_by_uuid_only(conn: sqlite3.Connection, tdir: Path) -> None:
    summary = json.dumps({"type": "summary", "summary": f"the user {ANCHOR}"})
    path = write(tdir, "zzz", [user(ANCHOR, "o-1"), summary])
    result = run(conn, tdir, rs())
    assert [line == BLANK.encode() for line in lines_of(path)] == [True, True]
    assert result.orphans == 1
    assert rows(conn, "forgotten_lines") == []
    assert rows(conn, "forgotten_entries") == [("o-1",)]
    # Known limit: a later session row for this id (an import) re-copies from Claude Code's
    # file with the entry uuids only, so the uuid-less line comes back.
    src = write(tdir.parent, "src", [user(ANCHOR, "o-1"), summary])
    copy_transcript(src, tdir, "zzz", blank_uuids={"o-1"})
    assert [line == BLANK.encode() for line in lines_of(path)] == [True, False]


# --- files ---


def test_other_files_are_untouched(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    session(conn, "bbb")
    write(tdir, "aaa", [user(ANCHOR, "u1")])
    other = write(tdir, "bbb", [user("nothing here", "u2")])
    os.utime(other, (1_000_000, 1_000_000))
    data = other.read_bytes()
    assert run(conn, tdir, rs()).files == ("aaa.jsonl",)
    assert other.read_bytes() == data
    assert other.stat().st_mtime == 1_000_000


def test_crlf_and_bad_bytes_elsewhere_stay(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    path = tdir / "aaa.jsonl"
    bad = b'{"type":"user","message":{"content":"caf\xe9"}}'
    good = user("fine", "u2").encode()
    path.write_bytes(user(ANCHOR, "u1").encode() + b"\r\n" + bad + b"\r\n" + good + b"\n")
    run(conn, tdir, rs())
    # The blank keeps the matched line's `\r`, like every other line's ending.
    assert path.read_bytes() == BLANK.encode() + b"\r\n" + bad + b"\r\n" + good + b"\n"


def test_a_second_run_changes_nothing(conn: sqlite3.Connection, tdir: Path) -> None:
    session(conn, "aaa")
    path = write(tdir, "aaa", [user(ANCHOR, "u1"), user("x", "u2")])
    removal = rs(entry_uuids=frozenset({"e-7"}))
    run(conn, tdir, removal)
    data, lines, entries = (
        path.read_bytes(),
        rows(conn, "forgotten_lines"),
        rows(conn, "forgotten_entries"),
    )
    assert run(conn, tdir, removal) == TranscriptScrub()
    assert (path.read_bytes(), rows(conn, "forgotten_lines"), rows(conn, "forgotten_entries")) == (
        data,
        lines,
        entries,
    )


def test_nothing_to_look_for_reads_nothing(
    conn: sqlite3.Connection, tdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tdir, "aaa", [user(ANCHOR, "u1")])
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("read"))
    assert run(conn, tdir, RemovalSet()) == TranscriptScrub()


def test_no_transcripts_folder(conn: sqlite3.Connection, tmp_path: Path) -> None:
    result = run(conn, tmp_path / "none", rs(entry_uuids=frozenset({"e-1"})))
    assert result == TranscriptScrub(entries=1)  # still recorded for later copies
    assert rows(conn, "forgotten_entries") == [("e-1",)]


def test_folders_and_other_names_are_ignored(conn: sqlite3.Connection, tdir: Path) -> None:
    (tdir / "sub.jsonl").mkdir()
    (tdir / "notes.txt").write_text(ANCHOR)
    assert run(conn, tdir, rs()) == TranscriptScrub()
    assert (tdir / "notes.txt").read_text() == ANCHOR


def test_temp_leftovers_go(conn: sqlite3.Connection, tdir: Path, tmp_path: Path) -> None:
    leftover = tdir / ".aaa.k3j2.tmp"
    leftover.write_text(ANCHOR)
    outside = tmp_path / ".aaa.k3j2.tmp"
    outside.write_text(ANCHOR)
    run(conn, tdir, rs())  # no copy matches
    assert not leftover.exists()
    assert outside.exists()


# --- the lock and the order of the steps ---


def test_a_lost_lock_during_the_scan_stops_before_recording(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    for ext in ("aaa", "bbb"):
        session(conn, ext)
        write(tdir, ext, [user(ANCHOR, f"{ext}-1")])
    first = tdir / "aaa.jsonl"
    data = first.read_bytes()
    with pytest.raises(LockLostError, match="lock"):
        run(conn, tdir, rs(), Lock(lose_after=1))
    assert first.read_bytes() == data
    assert rows(conn, "forgotten_lines") == []


def test_a_lost_lock_after_recording_stops_the_blanking(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    for ext in ("aaa", "bbb"):
        session(conn, ext)
        write(tdir, ext, [user(ANCHOR, f"{ext}-1")])
    data = {p.name: p.read_bytes() for p in tdir.iterdir()}
    with pytest.raises(LockLostError):
        run(conn, tdir, rs(), Lock(lose_after=3))  # 2 scans + the record check
    assert len(rows(conn, "forgotten_lines")) == 2
    assert {p.name: p.read_bytes() for p in tdir.iterdir()} == data


def test_the_lock_is_refreshed_per_file(conn: sqlite3.Connection, tdir: Path) -> None:
    for ext in ("aaa", "bbb", "ccc"):
        session(conn, ext)
        write(tdir, ext, [user(ANCHOR, f"{ext}-1")])
    lock = Lock()
    run(conn, tdir, rs(), lock)
    assert lock.refreshes >= 6  # scan and blank


def test_rows_are_recorded_before_the_files_change(
    conn: sqlite3.Connection, tdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = session(conn, "aaa")
    path = write(tdir, "aaa", [user(ANCHOR, "u1")])

    def crash(*_: object, **__: object) -> tuple[int, ...]:
        raise OSError("disk")

    monkeypatch.setattr(forget_files, "blank_lines", crash)
    with pytest.raises(OSError, match="disk"):
        run(conn, tdir, rs())
    assert rows(conn, "forgotten_lines") == [(s, 0)]
    monkeypatch.undo()
    assert run(conn, tdir, rs()).lines == 1  # a rerun finishes the blanking
    assert lines_of(path) == [BLANK.encode()]


def test_a_line_left_after_blanking_is_an_error(
    conn: sqlite3.Connection, tdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session(conn, "aaa")
    write(tdir, "aaa", [user(ANCHOR, "u1")])
    monkeypatch.setattr(forget_files, "blank_lines", lambda *a, **k: (0,))
    with pytest.raises(StorageError, match=r"aaa\.jsonl") as err:
        run(conn, tdir, rs())
    assert ANCHOR not in str(err.value)


def test_a_later_copy_blanks_the_same_lines(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    s = session(conn, "aaa")
    summary = json.dumps({"type": "summary", "summary": f"the user {ANCHOR}"})
    src = write(tmp_path, "source", [user("x", "u0"), summary, user(ANCHOR, "u2")])
    copy_transcript(src, tdir, "aaa")
    run(conn, tdir, rs())
    sessions = Sessions(conn, CLOCK)
    copy_transcript(
        src,
        tdir,
        "aaa",
        blank=sessions.forgotten_lines(s),
        blank_uuids=sessions.forgotten_entries(),
    )
    assert [line == BLANK.encode() for line in lines_of(tdir / "aaa.jsonl")] == [False, True, True]


# --- live transcripts not yet copied (wave 2, A1.1) ---


def live(tmp_path: Path, name: str, lines: list[str]) -> Path:
    folder = tmp_path / "claude-projects"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.jsonl"
    path.write_bytes("".join(line + "\n" for line in lines).encode())
    return path


def test_text_only_in_a_live_transcript_is_recorded_and_stays_out_of_the_next_copy(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    """A going session has no copy yet (or a stale one): its Claude Code file holds the text,
    and the copy made at its end brought it back."""
    src = live(tmp_path, "bbb", [*filler(1), user(f"I {ANCHOR} now", "u-live"), *filler(1)])
    s = session(conn, "bbb", src)
    before = src.read_bytes()
    result = run(conn, tdir, rs())
    assert src.read_bytes() == before  # Claude Code's own file is never written
    assert rows(conn, "forgotten_lines") == []  # by uuid: a line number could shift
    assert rows(conn, "forgotten_entries") == [("u-live",)]
    assert (result.entries, result.live) == (1, 1)
    sessions = Sessions(conn, CLOCK)
    copy_transcript(
        src,
        tdir,
        "bbb",
        blank=sessions.forgotten_lines(s),
        blank_uuids=sessions.forgotten_entries(),
    )
    assert ANCHOR.encode() not in (tdir / "bbb.jsonl").read_bytes()


def test_a_stale_copys_live_file_is_scanned_for_the_lines_after_it(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    lines = [*filler(2), user(f"I {ANCHOR} now", "u-late")]
    src = live(tmp_path, "ccc", lines)
    s = session(conn, "ccc", src)
    write(tdir, "ccc", lines[:2])  # copied at a checkpoint, before the line was written
    conn.execute("UPDATE sessions SET copied_at = ? WHERE id = ?", ("2026-11-06T11:00:00Z", s))
    run(conn, tdir, rs())
    assert rows(conn, "forgotten_entries") == [("u-late",)]


def test_a_live_line_without_a_uuid_is_recorded_by_number(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    src = live(tmp_path, "fff", [*filler(1), json.dumps({"type": "summary", "summary": ANCHOR})])
    s = session(conn, "fff", src)
    run(conn, tdir, rs())
    assert rows(conn, "forgotten_lines") == [(s, 1)]


def test_a_live_file_not_written_since_its_copy_is_skipped(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    src = live(tmp_path, "ggg", [user(f"I {ANCHOR} now", "u-copied")])
    s = session(conn, "ggg", src)
    conn.execute("UPDATE sessions SET copied_at = ? WHERE id = ?", ("2999-01-01T00:00:00Z", s))
    assert run(conn, tdir, rs()).live == 0


def test_an_ended_session_copied_after_its_end_is_not_rescanned(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    lines = [user(f"I {ANCHOR} now", "u-old")]
    src = live(tmp_path, "ddd", lines)
    s = session(conn, "ddd", src)
    conn.execute(
        "UPDATE sessions SET ended_at = ?, copied_at = ?, status = 'pending' WHERE id = ?",
        ("2026-11-06T12:10:00Z", "2026-11-06T12:11:00Z", s),
    )
    write(tdir, "ddd", [*filler(1)])  # the copy (here without the line) is the record
    run(conn, tdir, rs())
    assert rows(conn, "forgotten_lines") == []


def test_a_missing_live_file_is_no_error(
    conn: sqlite3.Connection, tdir: Path, tmp_path: Path
) -> None:
    session(conn, "eee", tmp_path / "gone.jsonl")
    assert run(conn, tdir, rs()) == TranscriptScrub()


# --- API payload lines (owner, 2026-11-13, A2.R3: option A) ---


def blob(text: str) -> str:
    return json.dumps({"type": "api-request-blob", "hash": "h1", "message": text})


def test_forgetting_a_parent_clears_its_text_from_a_forks_payload_lines(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    """A fork's payload lines repeat the parent's words with no uuid and the fork's own
    session id, so neither the uuid nor the byte match reached them."""
    parent = session(conn, "par")
    session(conn, "kid")
    write(tdir, "par", [user("parent words", "p-1"), blob(f"parent words {ANCHOR}")])
    fork = write(tdir, "kid", [user("own words", "k-1"), blob(f"parent words {ANCHOR}")])
    run(conn, tdir, rs(texts=(), session=parent, entry_uuids=frozenset({"p-1"})))
    assert ANCHOR.encode() not in fork.read_bytes()
    assert lines_of(fork)[1] == b'{"type": "api-request-blob"}'  # the line count stays
    assert rows(conn, "forgotten_lines") == []  # a payload line is no forgotten line


# --- a fork's forget keeps its parent's lines in the files too (second re-hunt, A.R2.1) ---


def test_forgetting_a_fork_leaves_its_parents_lines_in_every_file(
    conn: sqlite3.Connection, tdir: Path
) -> None:
    """A1.R5 took the parent's uuids out of the removal set, but the file step read the
    fork's copy again and put them back: the parent's copy was blanked after all."""
    parent = session(conn, "par")
    kid = session(conn, "kid")
    conn.execute("UPDATE sessions SET started_at = '2026-11-01T08:00:00Z' WHERE id = ?", (parent,))
    par = write(tdir, "par", [user("shared one", "u1"), user("shared two", "u2")])
    write(tdir, "kid", [user("shared one", "u1"), user("shared two", "u2"), user("own", "k1")])
    result = run(conn, tdir, rs(texts=(), session=kid, entry_uuids=frozenset({"k1"})))
    assert BLANK.encode() not in par.read_bytes()
    assert rows(conn, "forgotten_entries") == [("k1",)]
    assert result.files == ()


def test_a_payload_placeholder_is_no_forgotten_line(conn: sqlite3.Connection, tdir: Path) -> None:
    """After A2.R3 every copy holds the same `{"type": "api-request-blob"}` line, which
    matched byte for byte in every copy when any session was forgotten (A.R2.2)."""
    placeholder = json.dumps({"type": "api-request-blob"})
    gone = session(conn, "gone")
    session(conn, "other")
    write(tdir, "gone", [user("private", "g1"), placeholder])
    other = write(tdir, "other", [user("unrelated", "o1"), placeholder])
    result = run(conn, tdir, rs(texts=(), session=gone, entry_uuids=frozenset({"g1"})))
    assert lines_of(other)[1] == placeholder.encode()
    assert rows(conn, "forgotten_lines") == []
    assert result.files == ()
