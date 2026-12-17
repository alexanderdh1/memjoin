"""Moving a project's folder (`move_project`; D-047's shared repo, 2026-12-10)."""

import sqlite3
from datetime import UTC, date, datetime

import pytest

from memjoin.core.clock import FixedClock
from memjoin.core.errors import InvalidOperation, StorageError
from memjoin.core.folders import Checkout, Places
from memjoin.core.ids import RecordKind
from memjoin.core.memory import (
    Category,
    Episode,
    EpisodeKind,
    EventAction,
    Memory,
    Provenance,
    RecordStatus,
    Source,
)
from memjoin.core.projects import MOVE_REASON, add_folder, move_project, remove_folder
from memjoin.core.render import project_here

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
STATED = Provenance(Source.STATED)
OLD = "/home/example/memory-layer"
NEW = "/home/example/shared/memjoin"


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), UTC)


def project(mem: Memory, path: str | None = OLD, title: str = "Memory layer", **kw: object) -> int:
    return mem.add_episode(EpisodeKind.PROJECT, title, provenance=STATED, path=path, **kw).id  # type: ignore[arg-type]


def counts(conn: sqlite3.Connection) -> tuple[int, int]:
    episodes = conn.execute("SELECT count(*) FROM episodes").fetchone()[0]
    events = conn.execute("SELECT count(*) FROM record_events").fetchone()[0]
    return episodes, events


def here(mem: Memory, cwd: str) -> Episode | None:
    return project_here(mem.episodes(), cwd, mem.places())


def test_a_move_corrects_the_project_to_its_new_folder(
    mem: Memory, conn: sqlite3.Connection
) -> None:
    parent = mem.add_episode(EpisodeKind.EDUCATION, "Studies", provenance=STATED).id
    e = project(
        mem,
        parent_id=parent,
        keywords="memory hooks",
        sensitive=False,
        valid_from=date(2026, 10, 30),
        expected_end=date(2027, 6, 1),
    )
    before = conn.execute("SELECT * FROM episodes WHERE id = ?", (e,)).fetchone()
    old, new = move_project(mem, e, NEW)
    assert old.id == e
    assert new.id != e
    assert new.path == NEW
    after = conn.execute("SELECT * FROM episodes WHERE id = ?", (new.id,)).fetchone()
    skipped = {"id", "uuid", "path", "corrects", "record_status", "corrected_by", "recorded_at"}
    for column in before.keys():  # noqa: SIM118  (a Row iterates values; every column but these is copied)
        if column not in skipped:
            assert after[column] == before[column], column
    assert after["corrects"] == e
    moved = mem.episode(e)
    assert (moved.record_status, moved.corrected_by) == (RecordStatus.CORRECTED, new.id)
    [*_, corrected] = mem.events(RecordKind.EPISODE, e)
    assert (corrected.action, corrected.source, corrected.reason) == (
        EventAction.CORRECTED,
        Source.STATED,
        MOVE_REASON,
    )
    assert corrected.session_id is None
    [created] = mem.events(RecordKind.EPISODE, new.id)
    assert (created.action, created.source) == (EventAction.CREATED, Source.STATED)


def test_the_project_is_found_in_its_new_folder_only(mem: Memory) -> None:
    e = project(mem)
    _, new = move_project(mem, e, NEW)
    found = here(mem, NEW + "/src")
    assert found is not None
    assert found.id == new.id
    assert here(mem, OLD) is None


def test_its_facts_and_sub_projects_follow(mem: Memory) -> None:
    e = project(mem)
    child = mem.add_episode(
        EpisodeKind.PROJECT, "plugin", provenance=STATED, parent_id=e, path=OLD + "/plugin"
    ).id
    fact = mem.add_fact(
        "uses SQLite",
        Category.TOOLING,
        provenance=STATED,
        confidence=0.9,
        episode_id=e,
        key="project.storage",
    ).fact.id
    _, new = move_project(mem, e, NEW)
    assert [x.id for x in mem.episode_context(child)][1] == new.id
    assert mem.episode_context(mem.fact(fact).episode_id or 0)[0].id == new.id
    assert mem.fact(fact).record_status is RecordStatus.CURRENT


def test_moving_back_finds_it_in_the_old_folder_again(mem: Memory) -> None:
    e = project(mem)
    _, new = move_project(mem, e, NEW)
    _, back = move_project(mem, new.id, OLD)
    assert mem.episode(new.id).corrected_by == back.id
    assert back.path == OLD
    found = here(mem, OLD)
    assert found is not None
    assert found.id == back.id
    assert here(mem, NEW) is None


def test_an_ended_or_overdue_project_may_move(mem: Memory) -> None:
    ended = project(mem, valid_from=date(2026, 1, 1))
    mem.end(RecordKind.EPISODE, ended, provenance=STATED, at=date(2026, 6, 1))
    overdue = project(mem, "/home/example/thesis", "thesis", expected_end=date(2026, 11, 1))
    assert move_project(mem, ended, NEW)[1].path == NEW
    assert move_project(mem, overdue, "/home/example/shared/thesis")[1].path


@pytest.mark.parametrize("target", ["/home/example/shared", NEW + "/inner"])
def test_a_folder_inside_or_around_another_project_is_fine(mem: Memory, target: str) -> None:
    """The deepest project wins (`project_here`), so nesting either way is allowed."""
    project(mem, NEW, "tasks")
    e = project(mem, "/home/example/other", "other")
    assert move_project(mem, e, target)[1].path == target


@pytest.mark.parametrize(
    ("stored", "given"),
    [
        (OLD, OLD),
        (OLD, OLD + "/"),
        (OLD, OLD + "/src/.."),
        ("C:/Users/example/ml", "c:\\users\\example\\ML"),
        ("C:\\Users\\example\\ml", "C:/Users/example/ml"),
    ],
)
def test_the_same_folder_is_refused(
    mem: Memory, conn: sqlite3.Connection, stored: str, given: str
) -> None:
    e = project(mem, stored)
    before = counts(conn)
    with pytest.raises(InvalidOperation, match=f"^e{e} is in that folder already$"):
        move_project(mem, e, given)
    assert counts(conn) == before


def test_a_posix_and_a_windows_path_are_never_the_same(mem: Memory) -> None:
    e = project(mem, "/C:/x")
    assert move_project(mem, e, "C:/x")[1].path == "C:/x"


def test_a_folder_another_live_project_holds_is_refused(
    mem: Memory, conn: sqlite3.Connection
) -> None:
    holder = project(mem, NEW, "tasks")
    e = project(mem)
    before = counts(conn)
    with pytest.raises(InvalidOperation, match=f"^e{holder} is in that folder already$"):
        move_project(mem, e, NEW.upper() if NEW[1] == ":" else NEW + "/")
    assert counts(conn) == before


def test_an_ended_or_retracted_holder_doesn_t_block(mem: Memory) -> None:
    ended = project(mem, NEW, "old tasks", valid_from=date(2026, 1, 1))
    mem.end(RecordKind.EPISODE, ended, provenance=STATED, at=date(2026, 6, 1))
    gone = project(mem, NEW, "never")
    mem.retract(RecordKind.EPISODE, gone, provenance=STATED, reason="not a project")
    e = project(mem)
    assert move_project(mem, e, NEW)[1].path == NEW


def test_a_project_holding_the_folder_through_a_correction_blocks(mem: Memory) -> None:
    holder = project(mem, "/home/example/t", "tasks")
    head = move_project(mem, holder, NEW)[1].id
    e = project(mem)
    with pytest.raises(InvalidOperation, match=f"^e{head} is in that folder already$"):
        move_project(mem, e, NEW)


def refused(mem: Memory, conn: sqlite3.Connection, episode_id: int, pattern: str) -> None:
    before = counts(conn)
    with pytest.raises(InvalidOperation, match=pattern):
        move_project(mem, episode_id, NEW)
    assert counts(conn) == before


def test_only_a_project_moves(mem: Memory, conn: sqlite3.Connection) -> None:
    e = mem.add_episode(EpisodeKind.EDUCATION, "BSc", provenance=STATED).id
    refused(mem, conn, e, f"^e{e} is not a project \\(education\\)$")


def test_a_corrected_id_names_its_successor(mem: Memory, conn: sqlite3.Connection) -> None:
    e = project(mem)
    middle = move_project(mem, e, "/home/example/a")[1].id
    head = move_project(mem, middle, "/home/example/b")[1].id
    refused(mem, conn, e, f"^e{e} is corrected by e{head}; use that id$")


def test_a_retracted_or_unknown_project_is_refused(mem: Memory, conn: sqlite3.Connection) -> None:
    e = project(mem)
    mem.retract(RecordKind.EPISODE, e, provenance=STATED, reason="not mine")
    refused(mem, conn, e, f"^e{e} is retracted$")
    refused(mem, conn, 999, "^e999 not found$")


@pytest.mark.parametrize("folder", ["", "   "])
def test_an_empty_folder_is_refused(mem: Memory, conn: sqlite3.Connection, folder: str) -> None:
    e = project(mem)
    before = counts(conn)
    with pytest.raises(InvalidOperation, match=r"^give the project's new folder$"):
        move_project(mem, e, folder)
    assert counts(conn) == before


def test_a_project_with_no_folder_gets_one(mem: Memory) -> None:
    e = project(mem, None)
    assert move_project(mem, e, NEW)[1].path == NEW


def test_a_sensitive_project_stays_sensitive_in_its_new_folder(mem: Memory) -> None:
    e = project(mem, sensitive=True)
    _, new = move_project(mem, e, NEW)
    assert new.sensitive
    found = here(mem, NEW)
    assert found is not None
    assert found.sensitive


def test_a_broken_correction_chain_fails_instead_of_hanging(
    mem: Memory, conn: sqlite3.Connection
) -> None:
    a, b = project(mem, "/home/example/a"), project(mem, "/home/example/b")
    conn.execute(
        "UPDATE episodes SET record_status = 'corrected', corrected_by = ? WHERE id = ?", (b, a)
    )
    conn.execute(
        "UPDATE episodes SET record_status = 'corrected', corrected_by = ? WHERE id = ?", (a, b)
    )
    with pytest.raises(StorageError, match="broken correction chain"):
        move_project(mem, a, NEW)


# --- further folders (plan 0015, slice 6) ---

LAPTOP = "C:\\code\\memjoin"


def added(conn: sqlite3.Connection) -> list[tuple[str, bool]]:
    rows = conn.execute("SELECT path, ended_at FROM project_folders ORDER BY id")
    return [(row["path"], row["ended_at"] is not None) for row in rows]


def test_a_project_in_two_folders(mem: Memory, conn: sqlite3.Connection) -> None:
    e, other = project(mem), project(mem, NEW, "Other")
    assert add_folder(mem, e, f" {LAPTOP} ").folders == (OLD, LAPTOP)
    for cwd in (OLD, LAPTOP, "c:\\CODE\\memjoin\\src"):
        found = here(mem, cwd)
        assert found is not None
        assert found.id == e
    assert here(mem, "C:\\code") is None
    assert mem.episode(other).also == ()
    new = mem.correct_episode(e, provenance=STATED, reason="a better name", title="Memory")
    assert mem.episode(new.id).also == (LAPTOP,)  # it counts for the whole chain
    assert [v.also for v in mem.episode_versions()] == [(LAPTOP,), (), (LAPTOP,)]
    found = here(mem, LAPTOP)
    assert found is not None
    assert found.id == new.id
    assert remove_folder(mem, new.id, "c:/code/MEMJOIN/").folders == (OLD,)
    assert here(mem, LAPTOP) is None
    add_folder(mem, new.id, LAPTOP)
    assert added(conn) == [(LAPTOP, True), (LAPTOP, False)]


def test_a_project_without_a_folder_can_get_one(mem: Memory) -> None:
    e = project(mem, None)
    assert add_folder(mem, e, LAPTOP).folders == (LAPTOP,)
    found = here(mem, LAPTOP)
    assert found is not None
    assert found.id == e


def test_folders_that_cant_be_added(mem: Memory, conn: sqlite3.Connection) -> None:
    e, other = project(mem), project(mem, NEW, "Other")
    job = mem.add_episode(EpisodeKind.EDUCATION, "Work", provenance=STATED).id
    gone = project(mem, "/x", "Gone")
    mem.retract(RecordKind.EPISODE, gone, provenance=STATED, reason="wrong")
    add_folder(mem, other, LAPTOP)
    before = added(conn), counts(conn)
    for ref, folder, text in (
        (e, " ", "give the folder to add"),
        (e, OLD + "/", f"e{e} is in that folder already"),
        (e, NEW, f"e{other} is in that folder already"),
        (e, LAPTOP, f"e{other} is in that folder already"),
        (other, LAPTOP, f"e{other} is in that folder already"),
        (99, "/y", "e99 not found"),
        (e, "D:\\", "a whole drive"),
        (e, "/", "a whole drive"),
        (job, "/y", "is not a project"),
        (gone, "/y", "is retracted"),
        (e, "/home/010190-1234", "cpr"),  # an ID number, as `move-project` refuses it
    ):
        with pytest.raises(InvalidOperation, match=text):
            add_folder(mem, ref, folder)
    assert (added(conn), counts(conn)) == before
    with pytest.raises(InvalidOperation, match=f"e{other} is in that folder already"):
        move_project(mem, e, LAPTOP)


def test_folders_that_cant_be_removed(mem: Memory, conn: sqlite3.Connection) -> None:
    e, other = project(mem), project(mem, NEW, "Other")
    add_folder(mem, other, LAPTOP)
    for ref, folder, text in (
        (e, "", "give the folder to remove"),
        (e, OLD, "main folder"),
        (e, LAPTOP, f"was not added to e{e}"),
        (99, LAPTOP, "not found"),
    ):
        with pytest.raises(InvalidOperation, match=text):
            remove_folder(mem, ref, folder)
    assert added(conn) == [(LAPTOP, False)]


def test_a_move_can_keep_the_old_folder(mem: Memory, conn: sqlite3.Connection) -> None:
    _, new = move_project(mem, project(mem), NEW, keep_old=True)
    assert mem.episode(new.id).folders == (NEW, OLD)
    _, bare = move_project(mem, project(mem, None, "Bare"), "/bare", keep_old=True)
    assert mem.episode(bare.id).folders == ("/bare",)
    assert added(conn) == [(OLD, False)]


def test_the_nearest_project_in_any_place(mem: Memory) -> None:
    """The laptop's clone of `/desk/shared`, which lies two folders deeper."""
    remote = "github.com/x/shared"
    lap = "/home/example/code/shared"
    where = Places([Checkout("/desk/shared", remote), Checkout(lap, remote)])

    def at(cwd: str) -> str | None:
        found = project_here(mem.episodes(), cwd, where)
        return found.title if found is not None else None

    project(mem, "/desk", "All work")
    assert at(f"{lap}/app") == "All work"  # the repo lies in it
    project(mem, "/desk/shared/app", "App")
    assert at(f"{lap}/app/src") == "App"
    assert at(f"{lap}/lib") == "All work"
    project(mem, "/home/example", "Everything here")
    assert at(f"{lap}/app") == "App"
    assert at("/home/example/code") == "Everything here"
    project(mem, f"{lap}/app", "Another app")
    assert at(f"{lap}/app") == "Another app"  # its own folder, over the other place
    assert at("/desk/shared/app") == "App"
    ended = project(mem, "/desk/shared/app/old", "Ended")
    mem.end(RecordKind.EPISODE, ended, provenance=STATED, at=date(2026, 12, 1))
    assert at(f"{lap}/app/old") == "Another app"
