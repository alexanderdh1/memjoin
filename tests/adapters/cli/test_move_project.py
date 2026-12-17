"""`memjoin move-project eN FOLDER` (D-047's shared repo, 2026-12-10)."""

import io
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.adapters.cli.main import main
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.ids import new_uuid
from memjoin.core.memory import EpisodeKind, Memory, Provenance, RecordStatus, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.paths import parse_path

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


def cli(home: Path, *argv: str, cwd: str = "/x") -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd=cwd,
        git=None,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    assert cli(h, "init")[0] == 0
    return h


@pytest.fixture
def old(tmp_path: Path) -> Path:
    folder = tmp_path / "memory-layer"
    folder.mkdir()
    return folder


@pytest.fixture
def new(tmp_path: Path) -> Path:
    folder = tmp_path / "shared" / "memjoin"
    folder.mkdir(parents=True)
    return folder


def seed(home: Path, path: Path, title: str = "Memory layer") -> int:
    conn = connect(home / "memory.db")
    try:
        return (
            Memory(conn, FixedClock(NOW))
            .add_episode(
                EpisodeKind.PROJECT, title, provenance=Provenance(Source.STATED), path=str(path)
            )
            .id
        )
    finally:
        conn.close()


def episode_rows(home: Path) -> list[tuple[int, str | None, str]]:
    conn = connect(home / "memory.db")
    try:
        rows = conn.execute("SELECT id, path, record_status FROM episodes ORDER BY id")
        return [(r["id"], r["path"], r["record_status"]) for r in rows]
    finally:
        conn.close()


def same(a: str | None, b: Path) -> bool:
    return a is not None and parse_path(a) == parse_path(str(b.resolve()))


def test_a_project_moves_and_the_line_says_where(home: Path, old: Path, new: Path) -> None:
    e = seed(home, old)
    code, out, err = cli(home, "move-project", f"e{e}", str(new))
    assert (code, err) == (0, "")
    rows = episode_rows(home)
    [(_, old_path, old_status), (head, new_path, new_status)] = rows
    assert old_status == RecordStatus.CORRECTED
    assert new_status == RecordStatus.CURRENT
    assert same(new_path, new)
    assert out == f"moved e{e} Memory layer: {old_path} → {new_path} (now e{head})\n"


def test_the_card_finds_the_project_and_its_tasks_in_the_new_folder(
    home: Path, old: Path, new: Path
) -> None:
    e = seed(home, old, "plot-app")
    conn = connect(home / "memory.db")
    at = "2026-12-01T12:00:00Z"
    conn.execute(
        "INSERT INTO tasks (uuid, title, kind, mode, episode_id, estimate_min, status, "
        "started_at, ended_at, active_s, recorded_at) "
        "VALUES (?, 'CSV export', 'feature', 'build', ?, 45.0, 'done', ?, ?, 1800, ?)",
        (new_uuid(), e, at, at, at),
    )
    conn.close()
    assert cli(home, "move-project", f"e{e}", str(new))[0] == 0
    _, out, _ = cli(home, "profile", "--cwd", str(new / "src"))
    lines = out.split("\n")
    assert any(x.startswith("project here: plot-app") for x in lines)
    assert "past tasks: t1 feature CSV export" in lines
    conn = connect(home / "memory.db")
    try:  # the task itself is untouched: it reaches the project through the correction
        assert conn.execute("SELECT count(*), max(episode_id) FROM tasks").fetchone()[:] == (1, e)
    finally:
        conn.close()
    _, out, _ = cli(home, "profile", "--cwd", str(old))
    assert not any(x.startswith("project here:") for x in out.split("\n"))


@pytest.mark.parametrize("given", [".", "./", "src/..", "../memjoin"])
def test_a_relative_folder_is_taken_from_where_the_command_runs(
    home: Path, old: Path, new: Path, given: str
) -> None:
    (new / "src").mkdir()
    e = seed(home, old)
    assert cli(home, "move-project", f"e{e}", given, cwd=str(new))[0] == 0
    assert same(episode_rows(home)[-1][1], new)


def test_a_missing_folder_writes_nothing(home: Path, old: Path, tmp_path: Path) -> None:
    e = seed(home, old)
    before = episode_rows(home)
    code, out, err = cli(home, "move-project", f"e{e}", str(tmp_path / "nope"))
    assert (code, out) == (1, "")
    assert err.startswith("no folder at ")
    assert episode_rows(home) == before


def test_a_file_is_not_a_folder(home: Path, old: Path, tmp_path: Path) -> None:
    e = seed(home, old)
    file = tmp_path / "a.txt"
    file.write_text("x", encoding="utf-8")
    assert cli(home, "move-project", f"e{e}", str(file))[0] == 1


def test_a_refusal_is_one_line_and_exit_1(home: Path, old: Path) -> None:
    e = seed(home, old)
    before = episode_rows(home)
    code, out, err = cli(home, "move-project", f"e{e}", str(old))
    assert (code, out, err) == (1, "", f"e{e} is in that folder already\n")
    assert cli(home, "move-project", "e999", str(old))[2] == "e999 not found\n"
    assert episode_rows(home) == before


@pytest.mark.parametrize("ref", ["f2", "2", "e", "e0", "e-1", "e1x", "t1"])
def test_a_bad_ref_is_a_usage_error(
    home: Path, old: Path, ref: str, capsys: pytest.CaptureFixture[str]
) -> None:
    seed(home, old)
    before = episode_rows(home)
    code, out, _ = cli(home, "move-project", ref, str(old))
    assert (code, out) == (2, "")
    assert "a project's id, like e2" in capsys.readouterr().err  # argparse prints it
    assert episode_rows(home) == before


def test_an_upper_case_ref_is_fine(home: Path, old: Path, new: Path) -> None:
    e = seed(home, old)
    assert cli(home, "move-project", f"E{e}", str(new))[0] == 0


@pytest.mark.parametrize("argv", [(), ("e1",), ("e1", "a", "b")])
def test_too_few_or_too_many_arguments(home: Path, argv: tuple[str, ...]) -> None:
    assert cli(home, "move-project", *argv)[0] == 2


def test_a_title_on_several_lines_prints_on_one(home: Path, old: Path, new: Path) -> None:
    e = seed(home, old, "Memory\nlayer   app")
    out = cli(home, "move-project", f"e{e}", str(new))[1]
    assert out.startswith(f"moved e{e} Memory layer app: ")
    assert out.count("\n") == 1


def test_an_outdated_schema_is_refused(tmp_path: Path, old: Path) -> None:
    home = tmp_path / "memory"
    home.mkdir()
    conn = connect(home / "memory.db")
    migrate(conn, packaged_migrations()[:3], backup_dir=None, clock=FixedClock(NOW))
    conn.close()
    code, _, err = cli(home, "move-project", "e1", str(old))
    assert code == 1
    assert "migrate" in err


def test_no_data_dir_is_refused(tmp_path: Path, old: Path) -> None:
    home = tmp_path / "none"
    code, _, err = cli(home, "move-project", "e1", str(old))
    assert code == 1
    assert "memjoin init" in err
    assert not home.exists()
