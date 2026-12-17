"""`sysbackup restore` and `sysbackup forget-history` (phase 6 slice 5), with a scripted restic.

forget-history takes the fresh backup first and deletes the old snapshots (by id) only once it
worked, so a failure never leaves a set without a backup (reviewer, slice 5 pass 1).
"""

import io
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sysbackup_fakes import FakeRunner

from sysbackup.config import DEFAULT_KEEP, BackupSet, Config
from sysbackup.lock import run_lock
from sysbackup.paths import Home
from sysbackup.restic import Done, Restic
from sysbackup.restore import forget_history, restore
from sysbackup.status import read_status, write_status

NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)
FRESH = {"id": "fresh1", "time": "2026-11-28T04:30:05Z", "hostname": "sysbackup"}


def snaps(*entries: dict[str, str]) -> Done:
    return Done(0, json.dumps(list(entries)), "")


def snap(i: str, day: int, host: str = "sysbackup") -> dict[str, str]:
    return {"id": i, "time": f"2026-11-{day:02d}T04:30:00Z", "hostname": host}


@pytest.fixture
def fake() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def home(tmp_path: Path) -> Home:
    h = Home(tmp_path / "sb")
    h.root.mkdir()
    return h


@pytest.fixture
def config(tmp_path: Path) -> Config:
    sets = []
    for name in ("memjoin", "tasks"):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        (folder / "f.txt").write_bytes(b"x")
        sets.append(BackupSet(name, folder, ()))
    return Config("rclone:gd:sb", DEFAULT_KEEP, tuple(sets))


def tool(fake: FakeRunner, home: Home) -> Restic:
    return Restic("restic", "rclone:gd:sb", home.password, runner=fake, env={})


# --- restore ---


def do_restore(
    fake: FakeRunner,
    home: Home,
    name: str,
    target: Path,
    *,
    host: str | None = None,
    snapshot: str | None = None,
    guarded: tuple[Path, ...] = (),
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = restore(
        name,
        target,
        tool(fake, home),
        host=host,
        snapshot=snapshot,
        guarded=guarded,
        out=out,
        err=err,
    )
    return code, out.getvalue(), err.getvalue()


def test_restore_into_a_new_folder(fake: FakeRunner, home: Home, tmp_path: Path) -> None:
    target = tmp_path / "restored"
    code, out, err = do_restore(fake, home, "tasks", target)
    assert (code, err) == (0, "")
    assert fake.commands() == [f"restore latest:tasks --tag tasks --target {target}"]
    assert "integrity_check" in out or "doctor" in out  # the project's own check comes next


def test_restore_of_one_snapshot_from_one_device(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    target = tmp_path / "restored"
    do_restore(fake, home, "tasks", target, host="pi-1", snapshot="ab12cd")
    assert fake.commands() == [f"restore ab12cd:tasks --tag tasks --host pi-1 --target {target}"]


def test_restore_into_an_empty_existing_folder(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    (tmp_path / "empty").mkdir()
    assert do_restore(fake, home, "tasks", tmp_path / "empty")[0] == 0


def test_restore_never_overwrites(fake: FakeRunner, home: Home, tmp_path: Path) -> None:
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_bytes(b"x")
    (tmp_path / "file").write_bytes(b"x")
    for target in (tmp_path / "full", tmp_path / "file"):
        code, _, err = do_restore(fake, home, "tasks", target)
        assert code == 2
        assert "empty" in err
    assert fake.calls == []


def test_restore_refuses_a_folder_inside_a_backed_up_one(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    """The restored copy would be backed up with that set at the next run."""
    guarded = (tmp_path / "data" / "tasks",)
    code, _, err = do_restore(
        fake, home, "tasks", tmp_path / "data" / "tasks" / "restored", guarded=guarded
    )
    assert code == 2
    assert "inside" in err
    assert fake.calls == []


def test_a_relative_target_is_made_absolute(
    fake: FakeRunner, home: Home, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    do_restore(fake, home, "tasks", Path("restored"))
    assert fake.calls[0].args[-1] == str(tmp_path / "restored")


@pytest.mark.parametrize("name", ["", "Bad", "a b", "--host"])
def test_a_bad_name_never_reaches_restic(
    fake: FakeRunner, home: Home, tmp_path: Path, name: str
) -> None:
    assert do_restore(fake, home, name, tmp_path / "r")[0] == 2
    assert fake.calls == []


def test_a_failed_restore_names_restics_reason(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    fake.reply("restore", Done(1, "", "Fatal: no snapshot found"))
    code, _, err = do_restore(fake, home, "tasks", tmp_path / "r")
    assert code == 1
    assert "restic failed (restic-fatal): Fatal: no snapshot found" in err


# --- forget-history ---


def do_forget(
    fake: FakeRunner,
    home: Home,
    config: Config,
    name: str = "memjoin",
    confirm: Callable[[str], bool] | None = None,
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = forget_history(
        name, config, home, tool(fake, home), now=lambda: NOW, confirm=confirm, out=out, err=err
    )
    return code, out.getvalue(), err.getvalue()


def answering(asked: list[str], answer: bool) -> Callable[[str], bool]:
    def confirm(question: str) -> bool:
        asked.append(question)
        return answer

    return confirm


def scripted(fake: FakeRunner) -> None:
    """Two old snapshots, then the same two plus the fresh one after the run."""
    fake.reply("snapshots", snaps(snap("old1", 20), snap("old2", 27)))
    fake.reply("snapshots", snaps(snap("old1", 20), snap("old2", 27), FRESH))


def test_forget_history_backs_up_first_then_deletes_the_old(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    scripted(fake)
    code, out, err = do_forget(fake, home, config)
    assert (code, err) == (0, "")
    commands = fake.commands()
    assert commands[0] == "snapshots --tag memjoin --json"
    assert commands[1].startswith("backup memjoin --tag memjoin")
    assert commands[2].startswith("forget --tag memjoin --host sysbackup")  # the keep rule
    assert commands[3:] == [
        "snapshots --tag memjoin --json",
        "forget old1 old2 --retry-lock 2m",
        "prune --max-unused 0 --retry-lock 30m",
    ]
    assert all("--unsafe-allow-remove-all" not in c for c in commands)
    assert "memjoin: 2 old snapshots deleted and pruned; fresh backup ok" in out
    assert "hard_delete = true" in out  # B2 only hides deleted files unless told: say so
    log = (home.logs / "sysbackup.log").read_text(encoding="utf-8")
    assert log.splitlines()[-1] == "2026-11-28T04:30:00Z memjoin history-forgotten 0"


def test_an_old_snapshot_the_keep_rule_already_took_isnt_forgotten_again(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    fake.reply("snapshots", snaps(snap("old1", 20), snap("old2", 27)))
    fake.reply("snapshots", snaps(snap("old2", 27), FRESH))
    assert do_forget(fake, home, config)[0] == 0
    assert "forget old2 --retry-lock 2m" in fake.commands()


def test_a_failed_fresh_backup_deletes_nothing(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    scripted(fake)
    fake.reply("backup", Done(3, "", ""))
    code, _, err = do_forget(fake, home, config)
    assert code == 1
    assert "nothing was deleted" in err
    assert not any(c.startswith("forget old") for c in fake.commands())
    assert not any(c.startswith("prune") for c in fake.commands())


def test_a_failed_forget_keeps_the_fresh_backup_and_says_so(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    scripted(fake)
    fake.reply("forget", Done(0, "", ""), Done(11, "", ""))  # the keep rule, then ours
    code, _, err = do_forget(fake, home, config)
    assert code == 1
    assert "old snapshots are still there" in err
    assert not any(c.startswith("prune") for c in fake.commands())


@pytest.mark.parametrize("failure", [Done(11, "", ""), Done(-2, "", "")])
def test_a_failed_prune_says_to_run_it_again(
    fake: FakeRunner, home: Home, config: Config, failure: Done
) -> None:
    scripted(fake)
    fake.reply("prune", failure)
    code, _, err = do_forget(fake, home, config)
    assert code == 1
    assert "not pruned yet" in err


def test_a_set_no_longer_listed_is_forgotten_without_a_fresh_backup(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    write_status(
        home.status,
        {
            "schema": 1,
            "written": "x",
            "sets": {
                "old": {
                    "configured": False,
                    "last_run": "2026-11-20T04:30:00Z",
                    "result": "ok",
                    "last_backup": "2026-11-20T04:30:00Z",
                    "last_success": "2026-11-20T04:30:00Z",
                }
            },
            "maintenance": None,
        },
    )
    fake.reply("snapshots", snaps(snap("o1", 19), snap("o2", 20, host="pi-1")))
    code, out, _ = do_forget(fake, home, config, "old")
    assert code == 0
    assert fake.commands() == [
        "snapshots --tag old --json",
        "forget o1 o2 --retry-lock 2m",
        "prune --max-unused 0 --retry-lock 30m",
    ]
    assert "not in the list: no fresh backup" in out
    assert "pi-1" in out  # another device would upload it again if it still holds it
    entry = read_status(home.status)["sets"]["old"]
    assert (entry["last_backup"], entry["last_success"]) == (None, None)


def test_a_typo_with_no_snapshots_never_prunes(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    fake.reply("snapshots", snaps())
    asked: list[str] = []
    code, _, err = do_forget(fake, home, config, "memlayr", confirm=answering(asked, True))
    assert code == 2
    assert "no set and no snapshots" in err
    assert asked == []
    assert fake.commands() == ["snapshots --tag memlayr --json"]


def test_a_listed_set_whose_folder_is_gone_is_forgotten_without_a_backup(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    (config.sets[0].path / "f.txt").unlink()
    config.sets[0].path.rmdir()
    fake.reply("snapshots", snaps(snap("old1", 20)))
    asked: list[str] = []
    code, out, _ = do_forget(fake, home, config, confirm=answering(asked, True))
    assert code == 0
    assert fake.commands() == [
        "snapshots --tag memjoin --json",
        "forget old1 --retry-lock 2m",
        "prune --max-unused 0 --retry-lock 30m",
    ]
    assert "with no fresh backup" in asked[0]
    assert "take it out of config.toml" in out


def test_the_question_says_a_fresh_backup_comes_first(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    scripted(fake)
    asked: list[str] = []
    do_forget(fake, home, config, confirm=answering(asked, False))
    assert "after a fresh backup" in asked[0]
    assert "can take a while over the network" in asked[0]


def test_a_long_history_is_forgotten_in_chunks(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    many = [snap(f"s{i:03d}", 1 + i % 27) for i in range(120)]
    fake.reply("snapshots", snaps(*many), snaps(*many, FRESH))
    assert do_forget(fake, home, config)[0] == 0
    ours = [c for c in fake.commands() if c.startswith("forget s")]
    assert [len(c.split()) - 3 for c in ours] == [50, 50, 20]


def test_a_forget_that_times_out(fake: FakeRunner, home: Home, config: Config) -> None:
    scripted(fake)
    fake.reply("forget", Done(0, "", ""), Done(-2, "", ""))
    code, _, err = do_forget(fake, home, config)
    assert code == 1
    assert "restic-timeout" in err


def test_restore_through_a_link_into_a_backed_up_folder_is_refused(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    inside = tmp_path / "data" / "tasks" / "restored"
    inside.mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(inside, target_is_directory=True)
    except OSError:
        pytest.skip("no privilege to make symlinks")
    code, _, err = do_restore(fake, home, "tasks", link, guarded=(tmp_path / "data" / "tasks",))
    assert code == 2
    assert "inside" in err


def test_no_snapshot_to_forget(fake: FakeRunner, home: Home, config: Config) -> None:
    fake.reply("snapshots", snaps(), snaps(FRESH))
    code, out, _ = do_forget(fake, home, config)
    assert code == 0
    assert "no old snapshot" in out
    assert not any(c.startswith("forget fresh1") for c in fake.commands())


def test_the_question_shows_what_goes(fake: FakeRunner, home: Home, config: Config) -> None:
    scripted(fake)
    asked: list[str] = []

    def no(question: str) -> bool:
        asked.append(question)
        return False

    code, _, _ = do_forget(fake, home, config, confirm=no)
    assert code == 1
    [question] = asked
    assert "2 snapshots" in question
    assert "2026-11-20" in question
    assert "2026-11-27" in question
    assert fake.commands() == ["snapshots --tag memjoin --json"]


def test_a_yes_goes_ahead(fake: FakeRunner, home: Home, config: Config) -> None:
    scripted(fake)
    assert do_forget(fake, home, config, confirm=lambda q: True)[0] == 0


@pytest.mark.parametrize("name", ["", "Bad", "a b"])
def test_forget_history_of_a_bad_name_never_reaches_restic(
    fake: FakeRunner, home: Home, config: Config, name: str
) -> None:
    assert do_forget(fake, home, config, name)[0] == 2
    assert fake.calls == []


def test_forget_history_holds_the_lock_for_the_whole_sequence(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    scripted(fake)
    held: list[bool] = []
    real = fake.__call__

    def watching(argv: Any, env: Any, cwd: Any, t: float) -> Done:
        try:
            with run_lock(home.lock):
                held.append(False)
        except Exception:
            held.append(True)
        return real(argv, env, cwd, t)

    out, err = io.StringIO(), io.StringIO()
    restic = Restic("restic", "repo", home.password, runner=watching, env={})
    code = forget_history(
        "memjoin", config, home, restic, now=lambda: NOW, confirm=None, out=out, err=err
    )
    assert code == 0, err.getvalue()
    assert held
    assert all(held)


def test_forget_history_while_another_run_is_going(
    fake: FakeRunner, home: Home, config: Config
) -> None:
    with run_lock(home.lock):
        code, _, err = do_forget(fake, home, config)
    assert code == 1
    assert "another sysbackup run" in err
    assert fake.calls == []
