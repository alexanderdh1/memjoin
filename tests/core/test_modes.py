"""Applying a `mode` marker (slice 4 cycle 16a; design chunk 4 "Modes"): a `learning.mode`
fact per project (found by the session's folder, created if missing) or everywhere."""

import sqlite3
from datetime import UTC, date, datetime, timedelta

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind
from memjoin.core.learning import learning_settings
from memjoin.core.marker import ModeSwitch
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, RecordStatus, Source
from memjoin.core.modes import ModeApplied, ModeRefused, apply_mode, broad_folder
from memjoin.core.records import State
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 11, 4, 12, tzinfo=UTC)
ZONE = local_zone("Europe/Berlin")
STATED = Provenance(Source.STATED)
HERE = "/home/example/plot-app"
BUILD = ModeSwitch("build", everywhere=False, until=None)
LEARN = ModeSwitch("learn", everywhere=False, until=None)


@pytest.fixture
def session(conn: sqlite3.Connection) -> int:
    return (
        Sessions(conn, FixedClock(NOW))
        .start("a", cwd=HERE, transcript_src=None, source=StartSource.STARTUP)
        .id
    )


def memory(conn: sqlite3.Connection, now: datetime = NOW) -> Memory:
    return Memory(conn, FixedClock(now), ZONE)


def apply(
    conn: sqlite3.Connection, switch: ModeSwitch, cwd: str = HERE, session: int | None = None
) -> ModeApplied | None:
    result = apply_mode(conn, FixedClock(NOW), ZONE, switch, cwd=cwd, session_id=session)
    assert not isinstance(result, ModeRefused)
    return result


def project(
    conn: sqlite3.Connection,
    path: str = HERE,
    *,
    sensitive: bool = False,
    parent_id: int | None = None,
) -> int:
    added = memory(conn).add_episode(
        EpisodeKind.PROJECT,
        "plot-app",
        provenance=STATED,
        path=path,
        sensitive=sensitive,
        parent_id=parent_id,
    )
    return added.id


def mode_on(conn: sqlite3.Connection, project_id: int | None, on: date | None = None) -> str:
    return learning_settings(memory(conn), project_id=project_id, on=on).mode.mode


def mode_facts(conn: sqlite3.Connection) -> list[tuple[str, int | None, str | None]]:
    rows = conn.execute(
        "SELECT text, episode_id, valid_to FROM facts WHERE key = 'learning.mode' "
        "AND record_status = 'current' AND valid_to IS NULL ORDER BY id"
    )
    return [(r[0], r[1], r[2]) for r in rows]


def live_modes(conn: sqlite3.Connection) -> list[str]:
    return [
        f.text
        for f, _ in memory(conn).facts(states=frozenset({State.CURRENT}))
        if f.key == "learning.mode"
    ]


def test_build_in_an_existing_project(conn: sqlite3.Connection, session: int) -> None:
    p = project(conn)
    applied = apply(conn, BUILD, session=session)
    assert applied is not None
    fact = memory(conn).fact(applied.fact_id)
    assert applied == ModeApplied(
        fact_id=fact.id, episode_id=p, created_episode=False, changed=True
    )
    assert (fact.text, fact.category, fact.key, fact.episode_id) == (
        "build",
        Category.LEARNING,
        "learning.mode",
        p,
    )
    assert fact.confidence == 0.9
    event = conn.execute(
        "SELECT source, session_id, excerpt FROM record_events WHERE fact_id = ?", (fact.id,)
    ).fetchone()
    assert tuple(event) == ("stated", session, "mode build")
    assert mode_on(conn, p) == "build"


def test_a_nested_folder_uses_its_project(conn: sqlite3.Connection) -> None:
    p = project(conn)
    applied = apply(conn, BUILD, cwd=HERE + "/src/deep")
    assert applied is not None
    assert applied.episode_id == p


def test_a_folder_without_a_project_gets_one(conn: sqlite3.Connection, session: int) -> None:
    applied = apply(conn, BUILD, cwd=HERE + "/", session=session)
    assert applied is not None
    assert applied.created_episode
    episode = memory(conn).episode(applied.episode_id or 0)
    assert (episode.kind, episode.title, episode.path) == (
        EpisodeKind.PROJECT,
        "plot-app",
        HERE + "/",
    )
    created = conn.execute(
        "SELECT source, session_id FROM record_events WHERE episode_id = ?", (episode.id,)
    ).fetchone()
    assert tuple(created) == ("stated", session)
    again = apply(conn, LEARN)
    assert again is not None
    assert (again.episode_id, again.created_episode) == (episode.id, False)
    other = apply(conn, BUILD, cwd="/home/example/thesis")
    assert other is not None
    assert other.episode_id != episode.id


@pytest.mark.parametrize("cwd", ["C:/", "/"])
def test_a_root_folder_is_never_made_a_project(conn: sqlite3.Connection, cwd: str) -> None:
    """It once became a project titled by its path; wave 2, A5.13 refuses it (owner)."""
    assert apply_at(conn, cwd) == ModeRefused("build")


@pytest.mark.parametrize("cwd", ["C:/", "/"])
def test_an_existing_project_at_a_root_still_takes_the_mode(
    conn: sqlite3.Connection, cwd: str
) -> None:
    e = project(conn, cwd)
    applied = apply_at(conn, cwd)
    assert isinstance(applied, ModeApplied)
    assert applied.episode_id == e


def test_no_folder_writes_nothing(conn: sqlite3.Connection) -> None:
    before = conn.total_changes
    assert apply(conn, BUILD, cwd="") is None
    assert conn.total_changes == before
    assert apply(conn, ModeSwitch("build", everywhere=True, until=None), cwd="") is not None


def test_everywhere_and_project_slots_are_separate(conn: sqlite3.Connection) -> None:
    p = project(conn)
    apply(conn, BUILD)
    apply(conn, ModeSwitch("learn", everywhere=True, until=None))
    assert sorted(live_modes(conn)) == ["build", "learn"]
    assert mode_on(conn, p) == "build"  # the project's own mode wins
    assert mode_on(conn, None) == "learn"
    apply(conn, LEARN)
    assert mode_on(conn, None) == "learn"
    assert [(t, e) for t, e, _ in mode_facts(conn)] == [("learn", None), ("learn", p)]


def test_until_is_the_first_day_back(conn: sqlite3.Connection) -> None:
    p = project(conn)
    applied = apply(conn, ModeSwitch("build", everywhere=False, until=date(2026, 11, 6)))
    assert applied is not None
    assert memory(conn).fact(applied.fact_id).period.valid_to == date(2026, 11, 6)
    assert mode_on(conn, p, date(2026, 11, 5)) == "build"
    assert mode_on(conn, p, date(2026, 11, 6)) == "learn"
    assert mode_on(conn, p, date(2026, 11, 7)) == "learn"


@pytest.mark.parametrize("until", [date(2026, 11, 4), date(2026, 11, 3)])
def test_until_must_be_later(conn: sqlite3.Connection, until: date) -> None:
    project(conn)
    before = conn.total_changes
    with pytest.raises(ValueError, match="until"):
        apply(conn, ModeSwitch("build", everywhere=False, until=until))
    assert conn.total_changes == before


def test_learn_after_build_ends_build(conn: sqlite3.Connection) -> None:
    p = project(conn)
    first = apply(conn, BUILD)
    apply(conn, LEARN)
    assert first is not None
    kept = memory(conn).fact(first.fact_id)
    # the same day: corrected (owner, 2026-11-11), kept, not deleted
    assert kept.record_status is RecordStatus.CORRECTED
    assert mode_on(conn, p) == "learn"


def test_learn_the_day_after_build_ends_build(conn: sqlite3.Connection) -> None:
    p = project(conn)
    first = apply_mode(
        conn, FixedClock(NOW - timedelta(days=1)), ZONE, BUILD, cwd=HERE, session_id=None
    )
    apply(conn, LEARN)
    assert isinstance(first, ModeApplied)
    assert memory(conn).fact(first.fact_id).period.valid_to == date(2026, 11, 4)
    assert mode_on(conn, p, date(2026, 11, 3)) == "build"
    assert mode_on(conn, p) == "learn"


def test_several_switches_on_one_day_all_apply(conn: sqlite3.Connection) -> None:
    """Wave 2, A5.1: the second switch of a day was refused by the key slot, silently, and
    the task segments on the same marker line were lost with it."""
    p = project(conn)
    for switch, want in ((BUILD, "build"), (LEARN, "learn"), (BUILD, "build"), (LEARN, "learn")):
        assert apply(conn, switch) is not None
        assert mode_on(conn, p) == want
    assert [text for text, _, _ in mode_facts(conn)] == ["learn"]


def test_the_same_mode_again_writes_nothing(conn: sqlite3.Connection) -> None:
    project(conn)
    first = apply(conn, BUILD)
    before = conn.total_changes
    again = apply(conn, BUILD)
    assert first is not None
    assert again is not None
    assert again == ModeApplied(
        first.fact_id, first.episode_id, created_episode=False, changed=False
    )
    assert conn.total_changes == before


def until(mode: str, day: int) -> ModeSwitch:
    return ModeSwitch(mode, everywhere=False, until=date(2026, 11, day))  # type: ignore[arg-type]


def test_a_shortened_until_is_not_outlived_by_the_longer_one(conn: sqlite3.Connection) -> None:
    """Wave 2, A5.5: a timed mode fact was never ended by a later switch, so after a shorter
    `until` passed, the earlier, longer one decided again."""
    p = project(conn)
    apply(conn, until("build", 10))
    apply(conn, until("build", 6))
    assert mode_on(conn, p, date(2026, 11, 5)) == "build"
    assert mode_on(conn, p, date(2026, 11, 7)) == "learn"


def test_a_corrected_project_keeps_its_mode_slot(conn: sqlite3.Connection) -> None:
    """The mode fact keeps the old episode id; the project here is the corrected version."""
    p = project(conn)
    apply(conn, until("build", 10))
    fixed = memory(conn).correct_episode(p, provenance=STATED, reason="typo", title="plot app")
    apply(conn, until("build", 6))
    assert mode_on(conn, fixed.id, date(2026, 11, 7)) == "learn"


def test_the_same_mode_after_a_project_correction_writes_nothing(conn: sqlite3.Connection) -> None:
    p = project(conn)
    apply(conn, BUILD)
    memory(conn).correct_episode(p, provenance=STATED, reason="typo", title="plot app")
    before = conn.total_changes
    again = apply(conn, BUILD)
    assert again is not None
    assert not again.changed
    assert conn.total_changes == before


def test_a_switch_in_between_ends_an_earlier_timed_mode(conn: sqlite3.Connection) -> None:
    p = project(conn)
    apply(conn, until("build", 13))
    apply(conn, LEARN)
    apply(conn, until("build", 6))
    assert mode_on(conn, p, date(2026, 11, 5)) == "build"
    assert mode_on(conn, p, date(2026, 11, 6)) == "learn"
    assert mode_on(conn, p, date(2026, 11, 12)) == "learn"


def test_a_timed_mode_from_an_earlier_day_is_cut_short(conn: sqlite3.Connection) -> None:
    p = project(conn)
    yesterday = apply_mode(
        conn,
        FixedClock(NOW - timedelta(days=1)),
        ZONE,
        until("build", 10),
        cwd=HERE,
        session_id=None,
    )
    assert yesterday is not None
    apply(conn, LEARN)
    assert mode_on(conn, p, date(2026, 11, 3)) == "build"  # yesterday's history stays
    assert mode_on(conn, p, date(2026, 11, 8)) == "learn"


def test_the_same_mode_with_an_end_is_replaced(conn: sqlite3.Connection) -> None:
    p = project(conn)
    timed = apply(conn, ModeSwitch("build", everywhere=False, until=date(2026, 11, 6)))
    open_ = apply(conn, BUILD)  # build without an end replaces the timed one
    assert timed is not None
    assert open_ is not None
    assert open_.changed
    assert open_.fact_id != timed.fact_id
    assert mode_on(conn, p, date(2026, 11, 10)) == "build"
    timed_again = apply(conn, ModeSwitch("build", everywhere=False, until=date(2026, 11, 8)))
    assert timed_again is not None
    assert timed_again.changed
    assert mode_on(conn, p, date(2026, 11, 8)) == "learn"


def test_sensitive_projects_get_nothing(conn: sqlite3.Connection) -> None:
    project(conn, sensitive=True)
    before = conn.total_changes
    assert apply(conn, BUILD) is None
    assert conn.total_changes == before


def test_a_project_inside_a_sensitive_episode_gets_nothing(conn: sqlite3.Connection) -> None:
    hidden = memory(conn).add_episode(
        EpisodeKind.ACTIVITY, "private", provenance=STATED, sensitive=True
    )
    project(conn, parent_id=hidden.id)
    assert apply(conn, BUILD) is None


def test_the_deepest_project_decides(conn: sqlite3.Connection) -> None:
    project(conn, path="/home/example", sensitive=True)
    inner = project(conn)
    applied = apply(conn, BUILD)
    assert applied is not None
    assert applied.episode_id == inner


def test_an_ended_project_is_not_used(conn: sqlite3.Connection) -> None:
    month_ago = memory(conn, NOW - timedelta(days=30))
    old = month_ago.add_episode(EpisodeKind.PROJECT, "plot-app", provenance=STATED, path=HERE).id
    month_ago.end(RecordKind.EPISODE, old, provenance=STATED, at=date(2026, 10, 10))
    applied = apply(conn, BUILD)
    assert applied is not None
    assert applied.created_episode
    assert applied.episode_id != old


def test_one_transaction(conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    apply(conn, ModeSwitch("learn", everywhere=True, until=None))
    held = live_modes(conn)

    def boom(*args: object, **kwargs: object) -> None:
        raise InvalidOperation("forced")

    monkeypatch.setattr(Memory, "end", boom)
    with pytest.raises(InvalidOperation, match="forced"):
        apply(conn, ModeSwitch("build", everywhere=True, until=date(2026, 11, 6)))
    with pytest.raises(InvalidOperation, match="forced"):
        apply(conn, ModeSwitch("build", everywhere=False, until=date(2026, 11, 6)))
    monkeypatch.undo()
    assert live_modes(conn) == held
    assert conn.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0


# --- a parent folder is too broad for a project (wave 2, A5.13; owner, 2026-11-12) -------

HOME = "/home/example"


@pytest.mark.parametrize(
    ("cwd", "home", "broad"),
    [
        ("/", HOME, True),
        ("C:/", "C:/Users/Example", True),
        (HOME, HOME, True),
        (f"{HOME}/", HOME, True),
        (f"{HOME}/Documents", HOME, True),
        (f"{HOME}/Documents/plot-app", HOME, False),
        ("/tmp", HOME, False),
        ("/srv/work", HOME, False),
        ("D:/work", "C:/Users/Example", False),
        ("c:/users/example/documents", "C:/Users/Example", True),
        ("C:/Users/Example/Desktop/plot-app", "C:/Users/Example", False),
        ("/home/example/Documents", "C:/Users/Example", False),
        (f"{HOME}/Documents", None, False),
        ("/", None, True),
        ("C:/", None, True),
        ("C:\\", None, True),
        ("C:\\Users\\Example\\Documents", "/c/Users/Example", True),  # Git Bash's HOME
        ("C:\\Users\\Example\\Documents\\plot-app", "/c/Users/Example", False),
        ("C:/Users/Example/Documents/", "C:\\Users\\Example", True),
        ("C:/work", "C:/Users/Example", False),  # a drive's top folder: not broad (owner)
        ("plot-app", HOME, True),  # relative: can't be placed
        ("", HOME, True),
        ("\\\\server\\share", None, True),  # a UNC root
        ("/w", "/home/u", False),  # a POSIX folder is no Git Bash drive
        ("/c/proj", "/home/u", False),
        ("/w/proj", "/w", True),  # home itself may be a one-letter POSIX folder
        ("//server/share", None, True),  # a share root is a root (wave 2, 0.9)
        ("//server/share/proj", None, False),
    ],
)
def test_broad_folder(cwd: str, home: str | None, broad: bool) -> None:
    assert broad_folder(cwd, home) is broad


def apply_at(
    conn: sqlite3.Connection, cwd: str, switch: ModeSwitch = BUILD
) -> ModeApplied | ModeRefused | None:
    return apply_mode(conn, FixedClock(NOW), ZONE, switch, cwd=cwd, session_id=None, user_home=HOME)


@pytest.mark.parametrize("cwd", [HOME, f"{HOME}/Documents", "/"])
def test_a_switch_in_a_broad_folder_is_refused_and_writes_nothing(
    conn: sqlite3.Connection, cwd: str
) -> None:
    assert apply_at(conn, cwd) == ModeRefused("build")
    assert memory(conn).episodes(states=frozenset(State)) == []
    assert memory(conn).facts(states=frozenset(State)) == []


def test_everywhere_from_a_broad_folder_still_applies(conn: sqlite3.Connection) -> None:
    applied = apply_at(conn, f"{HOME}/Documents", ModeSwitch("build", everywhere=True, until=None))
    assert isinstance(applied, ModeApplied)
    assert applied.episode_id is None


def test_an_existing_project_at_a_broad_folder_still_applies(conn: sqlite3.Connection) -> None:
    e = project(conn, f"{HOME}/Documents")
    applied = apply_at(conn, f"{HOME}/Documents")
    assert isinstance(applied, ModeApplied)
    assert applied.episode_id == e


def test_a_project_folder_below_is_created_as_before(conn: sqlite3.Connection) -> None:
    applied = apply_at(conn, f"{HOME}/Documents/plot-app")
    assert isinstance(applied, ModeApplied)
    assert applied.created_episode
