"""A session's way of getting records is fixed when it starts (decisions, 2026-12-20, item 10).

The unsafe state these cases guard: the hook drops its records in a session whose MCP server
started without the look-up sentence. Whatever is unknown is therefore the push."""

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.core.delivery import HANDOVER_S, end, forget, looks_up, start
from memjoin.core.sessions import StartSource

T0 = datetime(2026, 12, 20, 9, tzinfo=UTC)
CWD = "/home/example/plot-app"
STARTUP, RESUME, CLEAR = StartSource.STARTUP, StartSource.RESUME, StartSource.CLEAR
COMPACT, FORK = StartSource.COMPACT, StartSource.FORK


def begin(
    home: Path,
    ext_id: str = "a",
    source: StartSource = STARTUP,
    *,
    lookup: bool = True,
    cwd: str = CWD,
    after: float = 0,
) -> bool:
    now = T0 + timedelta(seconds=after)
    return start(home, ext_id, source=source, cwd=cwd, lookup=lookup, now=now)


def finish(
    home: Path, ext_id: str = "a", reason: str = "clear", *, cwd: str = CWD, after: float = 0
) -> None:
    end(home, ext_id, reason=reason, cwd=cwd, now=T0 + timedelta(seconds=after))


def files(home: Path) -> list[str]:
    return sorted(p.relative_to(home).as_posix() for p in home.rglob("*") if p.is_file())


def test_a_session_started_in_lookup_mode_looks_up(tmp_path: Path) -> None:
    assert begin(tmp_path)
    assert looks_up(tmp_path, "a", lookup=True)


def test_a_session_started_with_the_push_keeps_it_after_the_switch(tmp_path: Path) -> None:
    assert not begin(tmp_path, lookup=False)
    assert not looks_up(tmp_path, "a", lookup=True)
    assert files(tmp_path) == []


def test_a_session_nobody_started_gets_the_push(tmp_path: Path) -> None:
    assert not looks_up(tmp_path, "a", lookup=True)


def test_the_setting_switched_back_restores_the_push_at_once(tmp_path: Path) -> None:
    begin(tmp_path)
    assert not looks_up(tmp_path, "a", lookup=False)
    assert looks_up(tmp_path, "a", lookup=True)  # and on again: the server still has the sentence


def test_each_session_has_its_own_answer(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    begin(tmp_path, "b", lookup=False)
    assert (looks_up(tmp_path, "a", lookup=True), looks_up(tmp_path, "b", lookup=True)) == (
        True,
        False,
    )


@pytest.mark.parametrize("first", [True, False])
def test_a_compaction_changes_nothing(tmp_path: Path, first: bool) -> None:
    begin(tmp_path, lookup=first)
    assert begin(tmp_path, source=COMPACT, lookup=not first, after=600) is first
    assert looks_up(tmp_path, "a", lookup=True) is first


def test_a_compaction_takes_no_hand_over(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    begin(tmp_path, "c", lookup=False)
    finish(tmp_path, "a", "clear")
    assert not begin(tmp_path, "c", COMPACT, after=1)
    assert begin(tmp_path, "b", CLEAR, after=2)  # still there for the session that follows


@pytest.mark.parametrize("source", [CLEAR, FORK, RESUME])
@pytest.mark.parametrize("reason", ["clear", "resume"])
def test_the_next_session_inherits_lookup(tmp_path: Path, source: StartSource, reason: str) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", reason, after=60)
    assert begin(tmp_path, "b", source, after=61)
    assert looks_up(tmp_path, "b", lookup=True)
    assert not looks_up(tmp_path, "a", lookup=True)  # the ended one's marker is gone
    assert len(files(tmp_path)) == 1  # and the hand-over is used up


@pytest.mark.parametrize("source", [CLEAR, FORK, RESUME])
@pytest.mark.parametrize("reason", ["clear", "resume"])
def test_the_next_session_inherits_the_push(
    tmp_path: Path, source: StartSource, reason: str
) -> None:
    """The old window's server has no sentence, whatever the setting says now."""
    begin(tmp_path, "a", lookup=False)
    finish(tmp_path, "a", reason, after=60)
    assert not begin(tmp_path, "b", source, lookup=True, after=61)
    assert not looks_up(tmp_path, "b", lookup=True)
    assert files(tmp_path) == []


@pytest.mark.parametrize("source", [CLEAR, FORK])
def test_a_new_session_in_a_running_window_without_a_hand_over_gets_the_push(
    tmp_path: Path, source: StartSource
) -> None:
    assert not begin(tmp_path, "b", source)
    assert files(tmp_path) == []


def test_a_resume_without_a_hand_over_is_a_new_window(tmp_path: Path) -> None:
    """Also what a `/resume` inside an old window gets when its SessionEnd hook didn't run:
    accepted (the module's text)."""
    begin(tmp_path, "a", lookup=False)
    finish(tmp_path, "a", "prompt_input_exit", after=5)
    assert begin(tmp_path, "a", RESUME, lookup=True, after=6)


def test_a_resume_with_the_push_removes_an_old_marker(tmp_path: Path) -> None:
    begin(tmp_path, "a")  # its window was closed without an end
    assert not begin(tmp_path, "a", RESUME, lookup=False, after=3600)
    assert not looks_up(tmp_path, "a", lookup=True)
    assert files(tmp_path) == []


def test_a_startup_with_the_push_removes_an_old_marker(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    assert not begin(tmp_path, "a", STARTUP, lookup=False, after=3600)
    assert files(tmp_path) == []


@pytest.mark.parametrize("source", [RESUME, CLEAR, FORK])
def test_an_inherited_push_removes_an_old_marker(tmp_path: Path, source: StartSource) -> None:
    begin(tmp_path, "b")  # an earlier window of the session being resumed
    begin(tmp_path, "a", lookup=False)
    finish(tmp_path, "a", "resume", after=60)
    assert not begin(tmp_path, "b", source, lookup=True, after=61)
    assert not looks_up(tmp_path, "b", lookup=True)


def test_the_setting_decides_over_an_inherited_lookup(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear", after=60)
    assert not begin(tmp_path, "b", CLEAR, lookup=False, after=61)
    assert files(tmp_path) == []  # the hand-over is used up all the same


@pytest.mark.parametrize(
    ("age", "inherits"),
    [
        (0, True),
        (HANDOVER_S, True),
        (HANDOVER_S + 0.001, False),
        (HANDOVER_S + 1, False),
        (-0.001, False),
        (86400, False),
    ],
)
def test_a_hand_over_counts_for_half_a_minute(tmp_path: Path, age: float, inherits: bool) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear", after=100)
    assert begin(tmp_path, "b", CLEAR, after=100 + age) is inherits
    if not inherits:
        assert files(tmp_path) == []  # an old or odd one is removed, not kept for later


def test_a_stale_hand_over_does_not_make_a_resume_inherit(tmp_path: Path) -> None:
    begin(tmp_path, "a", lookup=False)
    finish(tmp_path, "a", "clear", after=0)
    assert begin(tmp_path, "b", RESUME, lookup=True, after=HANDOVER_S + 1)  # a new window


def test_a_hand_over_may_end_in_a_line_break(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear")
    (hand_over,) = [p for p in (tmp_path / "logs").iterdir() if p.is_file()]
    hand_over.write_bytes(hand_over.read_bytes() + b"\r\n")
    assert begin(tmp_path, "b", CLEAR, after=1)


def test_a_new_window_leaves_another_windows_hand_over(tmp_path: Path) -> None:
    """`/clear` may start the new session before the old one's end is stored: that start gets
    the push, and the late hand-over is for no startup to take."""
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear")
    assert begin(tmp_path, "new", STARTUP, after=1)
    assert not begin(tmp_path, "other", STARTUP, lookup=False, after=2)
    assert begin(tmp_path, "b", CLEAR, after=3)


def test_a_hand_over_belongs_to_its_folder(tmp_path: Path) -> None:
    begin(tmp_path, "a", cwd="/x")
    finish(tmp_path, "a", "clear", cwd="/x")
    assert not begin(tmp_path, "b", CLEAR, cwd="/y", after=1)
    assert begin(tmp_path, "c", CLEAR, cwd="/x", after=2)


def test_a_hand_over_is_taken_once(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear")
    assert begin(tmp_path, "b", CLEAR, after=1)
    assert not begin(tmp_path, "c", CLEAR, after=2)


def test_the_newest_end_in_a_folder_is_the_one_handed_over(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    begin(tmp_path, "b", lookup=False)
    finish(tmp_path, "a", "clear", after=1)
    finish(tmp_path, "b", "clear", after=2)
    assert not begin(tmp_path, "c", CLEAR, after=3)


@pytest.mark.parametrize("reason", ["prompt_input_exit", "logout", "other", "", "Clear"])
def test_any_other_end_hands_nothing_over(tmp_path: Path, reason: str) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", reason)
    assert files(tmp_path) == []
    assert not begin(tmp_path, "b", CLEAR, after=1)


def test_an_end_of_a_session_nobody_started_hands_the_push_over(tmp_path: Path) -> None:
    finish(tmp_path, "a", "clear")
    assert not begin(tmp_path, "b", CLEAR, after=1)


def test_a_swept_session_loses_its_marker(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    begin(tmp_path, "b")
    forget(tmp_path, "a")
    forget(tmp_path, "a")  # twice, and one never started: no error
    forget(tmp_path, "never")
    assert (looks_up(tmp_path, "a", lookup=True), looks_up(tmp_path, "b", lookup=True)) == (
        False,
        True,
    )


@pytest.mark.parametrize(
    "text",
    [
        b"",
        b"garbage",
        b"2026-12-20T09:00:00+00:00 maybe",
        b"2026-12-20T09:00:00+00:00 lookup push",
        b"2026-12-20T09:00:00 lookup",  # a time without a zone
        b"yesterday lookup",
        b"lookup",
        b"\xff\xfe",
        b"x " * 5000,
    ],
)
def test_a_damaged_hand_over_is_the_push(tmp_path: Path, text: bytes) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear")
    (hand_over,) = [p for p in (tmp_path / "logs").iterdir() if p.is_file()]
    hand_over.write_bytes(text)
    assert not begin(tmp_path, "b", CLEAR, after=1)
    assert files(tmp_path) == []


@pytest.mark.parametrize(
    "odd",
    ["../../x", "..", "a/b", "a\\b", "C:\\x", "nul", "x\x00y", "é" * 50, "x" * 10_000, "\ud800"],
)
def test_no_text_of_a_payload_reaches_a_file_name(tmp_path: Path, odd: str) -> None:
    home = tmp_path / "home"
    home.mkdir()
    assert begin(home, odd, cwd=odd)
    assert looks_up(home, odd, lookup=True)
    finish(home, odd, "clear", cwd=odd)
    for name in files(home):
        assert re.fullmatch(r"logs/lookup-(next-)?[0-9a-f]{32}", name), name
    assert [p.name for p in tmp_path.iterdir()] == ["home"]
    assert begin(home, "b", CLEAR, cwd=odd, after=1)


@pytest.mark.parametrize("blank", ["", " ", "\t\n"])
def test_a_session_without_an_id_never_looks_up(tmp_path: Path, blank: str) -> None:
    """One file would speak for every such session."""
    assert not begin(tmp_path, blank)
    assert not looks_up(tmp_path, blank, lookup=True)
    finish(tmp_path, blank, "clear")
    forget(tmp_path, blank)
    assert files(tmp_path) == []


@pytest.mark.parametrize("blank", ["", " "])
def test_a_session_without_a_folder_hands_nothing_over(tmp_path: Path, blank: str) -> None:
    assert begin(tmp_path, "a", cwd=blank)  # a new window needs no folder
    finish(tmp_path, "a", "clear", cwd=blank)
    assert files(tmp_path) == []
    assert not begin(tmp_path, "b", CLEAR, cwd=blank, after=1)
    assert begin(tmp_path, "c", RESUME, cwd=blank, after=2)  # as a new window


def test_ids_and_folders_that_differ_get_different_files(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    begin(tmp_path, "A")
    begin(tmp_path, "a ")
    assert len(files(tmp_path)) == 3
    finish(tmp_path, "a", "clear", cwd="/x")
    finish(tmp_path, "A", "clear", cwd="/x/")
    assert len(files(tmp_path)) == 3  # two markers gone, two hand-overs


def test_an_id_and_a_folder_of_the_same_text_do_not_meet(tmp_path: Path) -> None:
    finish(tmp_path, "a", "clear", cwd="same")  # a hand-over that says push
    assert begin(tmp_path, "same", lookup=True)
    assert looks_up(tmp_path, "same", lookup=True)
    assert not begin(tmp_path, "b", CLEAR, cwd="same", after=1)


def test_the_logs_folder_is_made(tmp_path: Path) -> None:
    home = tmp_path / "fresh"
    home.mkdir()
    assert begin(home)
    assert (home / "logs").is_dir()


def test_a_marker_that_cannot_be_written_raises(tmp_path: Path) -> None:
    (tmp_path / "logs").write_text("a file where the folder should be", encoding="utf-8")
    with pytest.raises(FileExistsError):
        begin(tmp_path)
    assert not looks_up(tmp_path, "a", lookup=True)


def hand_over_path(home: Path, cwd: str = CWD) -> Path:
    """Where the folder's hand-over goes, found by letting one be written."""
    finish(home, "probe", "clear", cwd=cwd)
    (path,) = [p for p in (home / "logs").iterdir() if "next" in p.name]
    path.unlink()
    return path


@pytest.mark.parametrize("source", [CLEAR, FORK, RESUME])
def test_a_hand_over_that_cannot_be_read_leaves_no_old_marker(
    tmp_path: Path, source: StartSource
) -> None:
    """Undecided is the push: the marker of an earlier window must not stand."""
    begin(tmp_path, "a")  # an earlier window of this session
    hand_over_path(tmp_path).mkdir()
    with pytest.raises(OSError, match=r"."):
        begin(tmp_path, "a", source, after=60)
    assert not looks_up(tmp_path, "a", lookup=True)


def test_an_end_that_cannot_hand_over_still_removes_the_marker(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    hand_over_path(tmp_path).mkdir()
    with pytest.raises(OSError, match=r"."):
        finish(tmp_path, "a", "clear")
    assert not looks_up(tmp_path, "a", lookup=True)


def test_a_marker_that_cannot_be_removed_at_the_end_is_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing reads it until the session starts again, and that start decides anew."""
    begin(tmp_path, "a")
    begin(tmp_path, "b")

    def locked(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("in use")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        finish(tmp_path, "a", "logout")
        forget(tmp_path, "b")
    assert not begin(tmp_path, "a", RESUME, lookup=False, after=60)
    assert not looks_up(tmp_path, "a", lookup=True)


def test_a_stale_marker_that_cannot_be_removed_at_a_start_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There it matters: the hook would go on dropping the records."""
    begin(tmp_path, "a")

    def locked(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(PermissionError):
        begin(tmp_path, "a", STARTUP, lookup=False, after=60)


def test_a_hand_over_is_whole_or_not_there(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear")
    assert len(files(tmp_path)) == 1  # nothing left of the writing


def test_a_time_without_a_zone_is_the_push(tmp_path: Path) -> None:
    begin(tmp_path, "a")
    finish(tmp_path, "a", "clear")
    naive = (T0 + timedelta(seconds=1)).replace(tzinfo=None)
    assert not start(tmp_path, "b", source=CLEAR, cwd=CWD, lookup=True, now=naive)
    assert files(tmp_path) == []
