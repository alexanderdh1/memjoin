"""`sysbackup init` (phase 6 slice 3), with a scripted restic.

The neutral key (probed 2026-11-28): restic won't remove the key it opened the repository
with, so the repository is made under a throwaway password, the neutral key gets the real
one, and the throwaway key is removed. A step that fails leaves the throwaway in
`password.init`, so the next `init` picks up where it stopped.
"""

import io
from pathlib import Path
from typing import Any

import pytest
from sysbackup_fakes import FakeRunner, keys

from sysbackup.config import load
from sysbackup.init import init
from sysbackup.paths import Home
from sysbackup.restic import Done, Restic

REPO = "rclone:gd:sysbackup"
ADD = "key add --host sysbackup --user sysbackup --new-password-file"


@pytest.fixture
def fake() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def home(tmp_path: Path) -> Home:
    return Home(tmp_path / "sb")


def call(
    fake: FakeRunner, home: Home, repository: str | None = REPO, *, user_home: Path
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()

    def restic_for(repo: str) -> Restic:
        return Restic("restic", repo, home.password, runner=fake, env={})

    code = init(home, repository, restic_for, user_home=user_home, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def throwaway(home: Home) -> Path:
    return home.root / "password.init"


def names(home: Home) -> list[str]:
    return sorted(p.name for p in home.root.iterdir() if p.is_file())


def test_a_new_repository_gets_only_the_neutral_key(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    fake.reply("cat config", Done(10, "", ""), Done(0, "", ""))
    fake.reply("key list", keys(("tmp1", True), ("neutral", False)))
    code, out, err = call(fake, home, user_home=tmp_path)
    assert (code, err) == (0, "")
    pw, tmp = str(home.password), str(throwaway(home))
    probe = str(home.root / "password.new")
    assert list(zip(fake.commands(), fake.passwords(), strict=True)) == [
        ("cat config", probe),
        ("init", tmp),
        (f"{ADD} {pw}", tmp),
        ("cat config", pw),
        ("key list --json", tmp),
        ("key remove tmp1", pw),
    ]
    assert names(home) == ["config.toml", "password"]
    password = home.password.read_text(encoding="utf-8")
    assert len(password) >= 32
    assert password not in out
    assert str(home.password) in out
    assert "restore" in out
    config = load(home.root, user_home=tmp_path)
    assert config.repository == REPO
    assert config.host == "sysbackup"
    assert [s.name for s in config.sets] == ["memjoin", "tasks", "assistant"]
    assert config.sets[0].exclude == ("transcripts", "backups")
    assert config.sets[1].exclude == ("backups",)  # tasks' own local copies stay local too


def test_init_again_changes_nothing(fake: FakeRunner, home: Home, tmp_path: Path) -> None:
    fake.reply("cat config", Done(10, "", ""), Done(0, "", ""))
    fake.reply("key list", keys(("tmp1", True), ("neutral", False)))
    call(fake, home, user_home=tmp_path)
    before = {n: (home.root / n).read_bytes() for n in names(home)}
    again = FakeRunner()
    code, out, _ = call(again, home, None, user_home=tmp_path)
    assert code == 0
    assert again.commands() == ["cat config"]
    assert {n: (home.root / n).read_bytes() for n in names(home)} == before
    assert "already" in out


def test_a_password_that_doesnt_open_the_repository(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    home.root.mkdir(parents=True)
    home.password.write_text("some password", encoding="utf-8")
    fake.reply("cat config", Done(12, "", "Fatal: wrong password or no key found"))
    code, _, err = call(fake, home, user_home=tmp_path)
    assert code == 1
    assert fake.commands() == ["cat config"]
    assert "doesn't open" in err


def test_an_existing_repository_with_no_password_here_writes_none(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    fake.reply("cat config", Done(12, "", ""))
    code, _, err = call(fake, home, user_home=tmp_path)
    assert code == 1
    assert fake.commands() == ["cat config"]
    assert "already exists" in err
    assert "password" not in names(home)
    assert "password.new" not in names(home)


def test_an_empty_password_file_is_refused(fake: FakeRunner, home: Home, tmp_path: Path) -> None:
    home.root.mkdir(parents=True)
    home.password.write_text("  \n", encoding="utf-8")
    code, _, err = call(fake, home, user_home=tmp_path)
    assert code == 1
    assert fake.calls == []
    assert "empty" in err


def test_a_failed_key_step_keeps_the_throwaway(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    fake.reply("cat config", Done(10, "", ""))
    fake.reply("key add", Done(1, "", "Fatal: something"))
    code, _, err = call(fake, home, user_home=tmp_path)
    assert code == 1
    assert throwaway(home).is_file()
    assert home.password.is_file()
    assert "init again" in err


def test_init_resumes_after_a_failed_key_add(fake: FakeRunner, home: Home, tmp_path: Path) -> None:
    home.root.mkdir(parents=True)
    home.password.write_text("real", encoding="utf-8")
    throwaway(home).write_text("temporary", encoding="utf-8")
    fake.reply("cat config", Done(12, "", ""), Done(0, "", ""), Done(0, "", ""))
    fake.reply("key list", keys(("tmp1", True), ("neutral", False)))
    code, _, _ = call(fake, home, user_home=tmp_path)
    assert code == 0
    pw, tmp = str(home.password), str(throwaway(home))
    assert list(zip(fake.commands(), fake.passwords(), strict=True)) == [
        ("cat config", pw),
        ("cat config", tmp),
        (f"{ADD} {pw}", tmp),
        ("cat config", pw),
        ("key list --json", tmp),
        ("key remove tmp1", pw),
    ]
    assert not throwaway(home).exists()


def test_init_resumes_after_a_failed_key_removal_and_spares_other_keys(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    home.root.mkdir(parents=True)
    home.password.write_text("real", encoding="utf-8")
    throwaway(home).write_text("temporary", encoding="utf-8")
    fake.reply("key list", keys(("tmp1", True), ("neutral", False), ("recovery", False)))
    fake.reply("key remove", Done(1, "", ""))
    code, _, _ = call(fake, home, user_home=tmp_path)
    assert code == 1
    assert throwaway(home).is_file()

    again = FakeRunner()
    again.reply("key list", keys(("tmp1", True), ("neutral", False), ("recovery", False)))
    code, _, _ = call(again, home, user_home=tmp_path)
    assert code == 0
    assert [c for c in again.commands() if c.startswith("key remove")] == ["key remove tmp1"]
    assert not throwaway(home).exists()


def test_a_throwaway_that_no_longer_opens_is_just_deleted(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    home.root.mkdir(parents=True)
    home.password.write_text("real", encoding="utf-8")
    throwaway(home).write_text("temporary", encoding="utf-8")
    fake.reply("key list", Done(12, "", ""))
    code, _, _ = call(fake, home, user_home=tmp_path)
    assert code == 0
    assert not any(c.startswith("key remove") for c in fake.commands())
    assert not throwaway(home).exists()


def test_the_config_names_the_repository(fake: FakeRunner, home: Home, tmp_path: Path) -> None:
    fake.reply("cat config", Done(10, "", ""))
    fake.reply("key list", keys(("tmp1", True), ("neutral", False)))
    assert call(fake, home, user_home=tmp_path)[0] == 0  # writes the config
    other = FakeRunner()
    code, _, err = call(other, home, "rclone:gd:elsewhere", user_home=tmp_path)
    assert code == 2
    assert other.calls == []
    assert "rclone:gd:sysbackup" in err


def test_a_first_init_that_fails_early_binds_no_repository(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    """A typo in --repository mustn't stick: the list is written once a repository exists."""
    fake.reply("cat config", Done(1, "", "Fatal: rclone: didn't find section in config file"))
    assert call(fake, home, "rclone:typo:sb", user_home=tmp_path)[0] == 1
    assert not home.config.exists()
    again = FakeRunner()
    again.reply("cat config", Done(10, "", ""))
    again.reply("key list", keys(("tmp1", True), ("neutral", False)))
    assert call(again, home, REPO, user_home=tmp_path)[0] == 0
    assert load(home.root, user_home=tmp_path).repository == REPO


def test_a_failed_restic_init_keeps_the_throwaway_for_the_retry(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    """restic may have made the repository before failing (a timeout): only the throwaway
    opens it then, so it is kept and used again."""
    fake.reply("cat config", Done(10, "", ""))
    fake.reply("init", Done(-2, "", ""))
    assert call(fake, home, user_home=tmp_path)[0] == 1
    kept = throwaway(home).read_bytes()
    assert home.config.exists()  # the repository may exist now: bound to this address
    again = FakeRunner()
    again.reply("cat config", Done(10, "", ""))
    again.reply("key list", keys(("tmp1", True), ("neutral", False)))
    seen: list[bytes] = []
    real = again.__call__

    def watching(argv: Any, env: Any, cwd: Any, t: float) -> Done:
        if argv[1] == "init":
            seen.append(Path(env["RESTIC_PASSWORD_FILE"]).read_bytes())
        return real(argv, env, cwd, t)

    out, err = io.StringIO(), io.StringIO()
    code = init(
        home,
        None,
        lambda r: Restic("restic", r, home.password, runner=watching, env={}),
        user_home=tmp_path,
        out=out,
        err=err,
    )
    assert code == 0, err.getvalue()
    assert seen == [kept]


def test_a_first_init_needs_a_repository(fake: FakeRunner, home: Home, tmp_path: Path) -> None:
    code, _, err = call(fake, home, None, user_home=tmp_path)
    assert code == 2
    assert "--repository" in err
    assert fake.calls == []


def test_restic_failing_otherwise_names_its_error(
    fake: FakeRunner, home: Home, tmp_path: Path
) -> None:
    fake.reply("cat config", Done(1, "", "Fatal: rclone: token expired"))
    code, _, err = call(fake, home, user_home=tmp_path)
    assert code == 1
    assert "restic-fatal" in err
    assert "token expired" in err  # the owner's own terminal: restic's reason helps
    assert "password" not in names(home)
