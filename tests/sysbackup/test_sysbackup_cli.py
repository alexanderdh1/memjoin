"""The `sysbackup` command line (phase 6 slices 1, 3 and 4)."""

import io
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from sysbackup_fakes import FakeRunner, keys

import sysbackup
from sysbackup.cli import main
from sysbackup.lock import run_lock
from sysbackup.paths import Home
from sysbackup.restic import Done
from sysbackup.status import iso, read_status, write_status
from sysbackup.timer import System

NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)


def call(
    *argv: str, env: dict[str, str] | None = None, runner: FakeRunner | None = None
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        out=out,
        err=err,
        env=env or {},
        runner=runner or FakeRunner(),
        now=lambda: NOW,
        user_home=Path.cwd() / "nonexistent-user-home",  # absolute on every OS, never written
    )
    return code, out.getvalue(), err.getvalue()


def test_version() -> None:
    assert call("--version") == (0, f"sysbackup {sysbackup.__version__}\n", "")
    assert sysbackup.__version__ == "0.1.0"


def test_no_command_is_a_usage_error() -> None:
    code, out, err = call()
    assert code == 2
    assert out == ""
    assert "usage: sysbackup" in err


def test_an_unknown_command_is_a_usage_error() -> None:
    code, _, err = call("nonsense")
    assert code == 2
    assert "usage: sysbackup" in err


def test_help_exits_zero() -> None:
    code, out, _ = call("--help")
    assert code == 0
    assert "usage: sysbackup" in out


@pytest.mark.parametrize("argv", [["--version"], ["--help"], []])
def test_main_returns_instead_of_exiting(argv: list[str]) -> None:
    code, _, _ = call(*argv)
    assert isinstance(code, int)


# --- run ---


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    """A sysbackup folder with a config of two sets, and a `restic` file on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    program = bin_dir / ("restic.exe" if sys.platform == "win32" else "restic")
    program.write_bytes(b"#!/bin/sh\n")
    program.chmod(0o755)
    home = Home(tmp_path / "sb")
    home.root.mkdir()
    sets = ""
    for name in ("a", "b"):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        (folder / "f.txt").write_bytes(b"x")
        sets += f"[[set]]\nname = \"{name}\"\npath = '{folder}'\n"
    home.config.write_text(f'repository = "repo"\n{sets}', encoding="utf-8")
    return {"SYSBACKUP_HOME": str(home.root), "PATH": str(bin_dir)}


def test_run_prints_one_line_per_set(env: dict[str, str]) -> None:
    fake = FakeRunner()
    code, out, err = call("run", env=env, runner=fake)
    assert (code, err) == (0, "")
    assert out.splitlines() == ["a ok", "b ok", "maintenance ok"]
    assert fake.calls[0].env["RESTIC_PASSWORD_FILE"] == str(
        Path(env["SYSBACKUP_HOME"]) / "password"
    )


def test_run_of_named_sets(env: dict[str, str]) -> None:
    fake = FakeRunner()
    code, out, _ = call("run", "b", env=env, runner=fake)
    assert (code, out.splitlines()) == (0, ["b ok"])


def test_a_failed_set_exits_one(env: dict[str, str]) -> None:
    fake = FakeRunner()
    fake.reply("backup", Done(12, "", ""))
    code, out, _ = call("run", env=env, runner=fake)
    assert code == 1
    assert out.splitlines()[0] == "a wrong-password"


def test_run_without_restic_on_path(env: dict[str, str]) -> None:
    env["PATH"] = str(Path(env["SYSBACKUP_HOME"]) / "nothing-here")
    code, out, err = call("run", env=env)
    assert code == 1
    assert out.splitlines() == ["a restic-missing", "b restic-missing"]
    assert "restic" in err


def test_run_of_an_unknown_set_is_a_usage_error(env: dict[str, str]) -> None:
    code, _, err = call("run", "nope", env=env)
    assert code == 2
    assert "nope" in err


def test_run_without_a_config(tmp_path: Path) -> None:
    code, _, err = call("run", env={"SYSBACKUP_HOME": str(tmp_path / "sb")})
    assert code == 2
    assert "sysbackup init" in err


def test_run_while_another_runs(env: dict[str, str]) -> None:
    with run_lock(Path(env["SYSBACKUP_HOME"]) / "run.lock"):
        code, _, err = call("run", env=env)
    assert code == 1
    assert "another sysbackup run" in err


def test_a_relative_sysbackup_home_is_a_usage_error() -> None:
    code, _, err = call("run", env={"SYSBACKUP_HOME": "relative"})
    assert code == 2
    assert "SYSBACKUP_HOME" in err


def test_init_goes_through(tmp_path: Path) -> None:
    fake = FakeRunner()
    fake.reply("cat config", Done(10, "", ""))
    fake.reply("key list", keys(("tmp1", True), ("neutral", False)))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    program = bin_dir / ("restic.exe" if sys.platform == "win32" else "restic")
    program.write_bytes(b"#!/bin/sh\n")
    program.chmod(0o755)
    env = {"SYSBACKUP_HOME": str(tmp_path / "sb"), "PATH": str(bin_dir)}
    code, out, _ = call("init", "--repository", "rclone:gd:sb", env=env, runner=fake)
    assert code == 0
    assert fake.commands()[0] == "cat config"
    assert "restore" in out


def test_init_without_restic(tmp_path: Path) -> None:
    env = {"SYSBACKUP_HOME": str(tmp_path / "sb"), "PATH": str(tmp_path)}
    code, _, err = call("init", "--repository", "r", env=env)
    assert code == 1
    assert "restic" in err


# --- status (slice 4) ---


def seed(env: dict[str, str], **sets: tuple[str | None, datetime | None]) -> None:
    entries = {
        name: {
            "configured": True,
            "last_run": iso(when) if when else None,
            "result": result,
            "last_backup": iso(when) if when and result != "missing" else None,
            "last_success": None,
        }
        for name, (result, when) in sets.items()
    }
    write_status(
        Home(Path(env["SYSBACKUP_HOME"])).status,
        {"schema": 1, "written": None, "sets": entries, "maintenance": None},
    )


class Refusing(FakeRunner):
    def __call__(self, *args: object, **kwargs: object) -> Done:
        raise AssertionError("status must not run restic")


def test_status_of_good_sets(env: dict[str, str]) -> None:
    seed(env, a=("ok", NOW - timedelta(days=1)), b=("ok", NOW - timedelta(hours=23, minutes=59)))
    code, out, _ = call("status", env=env, runner=Refusing())
    assert code == 0
    assert out.splitlines() == [
        "a: last backup 2026-11-27, 1 day ago",
        "b: last backup 2026-11-27, 0 days ago",
        "maintenance: never ran",
    ]


def test_status_ages_and_the_limit(env: dict[str, str]) -> None:
    seed(env, a=("ok", NOW - timedelta(days=2)), b=("ok", NOW - timedelta(days=3, seconds=1)))
    code, out, _ = call("status", env=env)
    assert code == 1
    assert out.splitlines()[:2] == [
        "a: last backup 2026-11-26, 2 days ago",
        "b: last backup 2026-11-25, 3 days ago · over 3 days old",
    ]


def test_status_mixed(env: dict[str, str], tmp_path: Path) -> None:
    """A stale set isn't hidden by a missing one; every listed set gets a line, in order."""
    text = Home(Path(env["SYSBACKUP_HOME"])).config.read_text(encoding="utf-8")
    text += f"[[set]]\nname = \"c\"\npath = '{tmp_path / 'gone'}'\n"
    Home(Path(env["SYSBACKUP_HOME"])).config.write_text(text, encoding="utf-8")
    seed(env, a=("restic-fatal", NOW - timedelta(days=1)), c=("missing", NOW))
    code, out, _ = call("status", env=env)
    assert code == 1
    assert out.splitlines()[:3] == [
        "a: last backup 2026-11-27, 1 day ago · last run: restic-fatal",
        "b: never backed up",
        "c: folder missing, not backed up",
    ]


def test_status_without_a_status_file(env: dict[str, str]) -> None:
    code, out, _ = call("status", env=env)
    assert code == 1
    assert out.splitlines()[:2] == ["a: never backed up", "b: never backed up"]


def test_status_maintenance_line(env: dict[str, str]) -> None:
    home = Home(Path(env["SYSBACKUP_HOME"]))
    seed(env, a=("ok", NOW), b=("ok", NOW))
    data = read_status(home.status)
    data["maintenance"] = {
        "last_run": "2026-11-27T04:30:00Z",
        "result": "restic-fatal",
        "last_success": "2026-11-20T04:30:00Z",
    }
    write_status(home.status, data)
    assert call("status", env=env)[1].splitlines()[-1] == (
        "maintenance: last ok 2026-11-20 · last run: restic-fatal"
    )


@pytest.mark.parametrize("content", [b"{not json", b'{"schema": 9, "sets": {}}'])
def test_status_of_an_unreadable_file(env: dict[str, str], content: bytes) -> None:
    Home(Path(env["SYSBACKUP_HOME"])).status.write_bytes(content)
    code, _, err = call("status", env=env)
    assert code == 1
    assert "status.json can't be used" in err


def test_status_without_a_config(tmp_path: Path) -> None:
    code, _, err = call("status", env={"SYSBACKUP_HOME": str(tmp_path / "sb")})
    assert code == 2
    assert "sysbackup init" in err


# --- timer (slice 4; the systems themselves are in test_sysbackup_timer.py) ---


def test_timer_needs_an_action(env: dict[str, str]) -> None:
    assert call("timer", env=env)[0] == 2


def timer_call(env: dict[str, str], *argv: str) -> tuple[int, list[list[str]], str]:
    seen: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    tools = {"sysbackup": "/opt/sb/sysbackup", "restic": "/opt/r/restic", "systemctl": "/bin/sc"}
    env["XDG_CONFIG_HOME"] = str(Path(env["SYSBACKUP_HOME"]) / "cfg")
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["timer", *argv],
        out=out,
        err=err,
        env=env,
        now=lambda: NOW,
        user_home=Path.cwd() / "nonexistent-user-home",
        system=System("linux", env, tools.get, run),
        today=date(2026, 11, 28),
    )
    return code, seen, out.getvalue() + err.getvalue()


def test_timer_remove_and_status_work_without_a_config(tmp_path: Path) -> None:
    env = {"SYSBACKUP_HOME": str(tmp_path / "sb")}
    (tmp_path / "sb").mkdir()
    code, _, text = timer_call(env, "status")
    assert (code, "timer: installed" in text) == (0, True)
    code, _, text = timer_call(env, "remove")
    assert code == 0
    code, _, text = timer_call(env, "install")
    assert code == 2
    assert "sysbackup init" in text


def test_timer_install_reaches_the_scheduler(env: dict[str, str]) -> None:
    code, seen, text = timer_call(env, "install", "--at", "05:00")
    assert code == 0, text
    assert [c[2] for c in seen if c[0] == "systemctl"] == ["daemon-reload", "enable"]
    timer_file = Path(env["XDG_CONFIG_HOME"]) / "systemd" / "user" / "sysbackup-run.timer"
    assert "OnCalendar=*-*-* 05:00:00" in timer_file.read_text(encoding="utf-8")


# --- restore and forget-history (slice 5; the steps themselves in test_sysbackup_restore.py) ---


def forgetting(
    env: dict[str, str], *argv: str, answer: str = "", interactive: bool = True
) -> tuple[int, str, str, FakeRunner]:
    fake = FakeRunner()
    old = '{"id": "old1", "time": "2026-11-20T04:30:00Z"}'
    fake.reply("snapshots", Done(0, f"[{old}]", ""), Done(0, f'[{old}, {{"id": "new1"}}]', ""))
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["forget-history", *argv],
        out=out,
        err=err,
        env=env,
        runner=fake,
        now=lambda: NOW,
        user_home=Path.cwd() / "nonexistent-user-home",
        stdin=io.StringIO(answer),
        interactive=interactive,
    )
    return code, out.getvalue(), err.getvalue(), fake


def test_forget_history_asks_in_a_terminal(env: dict[str, str]) -> None:
    code, out, _, fake = forgetting(env, "a", answer="n\n")
    assert code == 1
    assert "Delete all 1 snapshots of a" in out
    assert fake.commands() == ["snapshots --tag a --json"]


def test_forget_history_end_of_input_is_a_no(env: dict[str, str]) -> None:
    code, _, _, fake = forgetting(env, "a", answer="")
    assert code == 1
    assert len(fake.calls) == 1


def test_forget_history_with_a_yes_answer(env: dict[str, str]) -> None:
    code, out, _, _ = forgetting(env, "a", answer="y\n")
    assert code == 0, out
    assert "a: 1 old snapshots deleted and pruned; fresh backup ok" in out


def test_forget_history_outside_a_terminal_needs_yes(env: dict[str, str]) -> None:
    code, _, err, fake = forgetting(env, "a", interactive=False)
    assert code == 2
    assert "--yes" in err
    assert fake.calls == []
    code, _, _, _ = forgetting(env, "a", "--yes", interactive=False)
    assert code == 0


def test_restore_uses_the_list_and_guards_its_folders(env: dict[str, str]) -> None:
    home = Home(Path(env["SYSBACKUP_HOME"]))
    home.password.write_text("pw", encoding="utf-8")
    fake = FakeRunner()
    inside = home.root.parent / "data" / "a" / "restored"
    code, _, err = call("restore", "a", "--target", str(inside), env=env, runner=fake)
    assert code == 2
    assert "inside" in err
    target = home.root.parent / "restored"
    code, out, _ = call("restore", "a", "--target", str(target), env=env, runner=fake)
    assert code == 0
    assert fake.calls[0].env["RESTIC_REPOSITORY"] == "repo"
    assert "restored into" in out


def test_restore_on_a_new_machine_without_a_config(env: dict[str, str], tmp_path: Path) -> None:
    fresh = {**env, "SYSBACKUP_HOME": str(tmp_path / "new-machine")}
    password = tmp_path / "from-the-password-manager"
    password.write_text("pw", encoding="utf-8")
    fake = FakeRunner()
    target = tmp_path / "restored"
    code, _, err = call("restore", "tasks", "--target", str(target), env=fresh, runner=fake)
    assert code == 2
    assert "--repository" in err
    code, _, err = call(
        "restore", "tasks", "--target", str(target), "--repository", "rclone:gd:sb",
        "--password-file", str(password), env=fresh, runner=fake,
    )  # fmt: skip
    assert (code, err) == (0, "")
    assert fake.calls[0].env["RESTIC_PASSWORD_FILE"] == str(password)
    assert fake.calls[0].env["RESTIC_REPOSITORY"] == "rclone:gd:sb"
