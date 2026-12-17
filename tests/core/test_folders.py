"""One folder in several places (`core/folders.py`; plan 0015, slice 6)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path, PurePath

import pytest

from memjoin.core import folders
from memjoin.core.clock import FixedClock
from memjoin.core.folders import (
    Checkout,
    Places,
    find_checkout,
    is_checkout,
    keep_checkout,
    normalise_remote,
    places,
    unknown_checkouts,
)
from memjoin.core.memory import EpisodeKind, Memory, Provenance, Source
from memjoin.core.paths import parse_path
from memjoin.core.sessions import Sessions, StartSource

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)
STATED = Provenance(Source.STATED)
REMOTE = "github.com/x/y"


# --- an address ---


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/x/y",
        "https://user:tok3n@GitHub.com/X/Y.git",
        "https://tok3n@github.com:443/x/y/",
        "http://github.com/x/y.git/",
        "ssh://git@github.com:22/x/y.git",
        "git://github.com/x/y",
        "git@github.com:X/Y.git",
        "github.com:x/y",
        "git@github.com:/x/y",
        "  https://github.com/x/y \n",
    ],
)
def test_one_address_however_it_is_written(url: str) -> None:
    assert normalise_remote(url) == REMOTE


@pytest.mark.parametrize(
    ("url", "found"),
    [
        ("https://gitlab.com/a/b/c.git", "gitlab.com/a/b/c"),
        ("git@github-work:x/y.git", "github-work/x/y"),  # an alias of ssh: its own address
        ("https://localhost/x", "localhost/x"),
        ("C:/code/y", None),
        ("C:\\code\\y", None),
        ("c:y", None),
        ("/srv/git/y", None),
        ("../y", None),
        ("file:///srv/y", None),
        ("file://host/srv/y", None),
        ("\\\\srv\\y", None),
        ("//srv/y", None),
        ("https://github.com", None),
        ("https://github.com/", None),
        ("git@github.com:", None),
        ("https://[bad/x", None),
        ("https://github.com/x/y z", None),
        ("git@host:tok3n@x/y", None),
        ("https://github.com/" + "x" * 300, None),
        ("", None),
    ],
)
def test_other_addresses(url: str, found: str | None) -> None:
    assert normalise_remote(url) == found


# --- reading `.git` ---


def repo(root: Path, config: str = f'[remote "origin"]\n\turl = https://{REMOTE}.git\n') -> Path:
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "config").write_bytes(config.encode())
    return root


def found(cwd: Path, home: Path | None = None) -> Checkout | None:
    return find_checkout(str(cwd), None if home is None else str(home))


def test_the_repo_a_folder_is_in(tmp_path: Path) -> None:
    root = repo(tmp_path / "shared")
    (root / "a" / "b").mkdir(parents=True)
    expected = Checkout(str(root), REMOTE)
    assert found(root) == found(root / "a" / "b") == expected
    assert found(root / "gone" / "since") == expected
    inner = repo(root / "a" / "inner", '[remote "origin"]\nurl = git@github.com:x/inner\n')
    assert found(inner) == Checkout(str(inner), "github.com/x/inner")


@pytest.mark.parametrize(
    "config",
    [
        '[core]\r\n\tbare = false\r\n[remote "origin"]\r\n\turl = https://github.com/x/y\r\n',
        '[Remote "origin"]\nURL=https://github.com/x/y # mine\n',
        '[remote "origin"] url = "https://github.com/x/y"\n',
        '[remote "fork"]\nurl = https://github.com/z/y\n[remote "origin"]\n'
        "pushurl = https://github.com/push/y\nurl = https://github.com/x/y\n"
        'url = https://github.com/second/y\n[branch "main"]\nurl = no\n',
        '[remote "upstream"]\n\turl = https://github.com/x/y\n',
        '[url "https://tok3n@github.com/"]\n\tinsteadOf = gh:\n'
        '[remote "origin"]\n\turl = https://github.com/x/y\n',
    ],
)
def test_gits_own_ways_to_write_it(tmp_path: Path, config: str) -> None:
    assert found(repo(tmp_path / "r", config)) == Checkout(str(tmp_path / "r"), REMOTE)


@pytest.mark.parametrize(
    "config",
    [
        "",
        "[core]\nurl = https://github.com/x/y\n",
        '[remote "a"]\nurl = https://github.com/x/y\n[remote "b"]\nurl = https://github.com/z/y\n',
        '[remote "origin"]\nurl = /srv/y\n',
        '[remote "origin"]\n',
    ],
)
def test_no_address_no_checkout(tmp_path: Path, config: str) -> None:
    assert found(repo(tmp_path / "r", config)) is None


def test_an_inner_repo_without_an_address_is_not_the_outer_one(tmp_path: Path) -> None:
    outer = repo(tmp_path / "outer")
    assert found(repo(outer / "inner", "")) is None


def test_what_cant_be_read_is_no_checkout(tmp_path: Path) -> None:
    for name, data in (("binary", b"\xff\xfe"), ("huge", b"#" * 200_001)):
        root = repo(tmp_path / name)
        (root / ".git" / "config").write_bytes(data)
        assert found(root) is None
    root = repo(tmp_path / "none")
    (root / ".git" / "config").unlink()
    assert found(root) is None
    assert find_checkout("", None) is find_checkout("relative", None) is None
    assert find_checkout(str(tmp_path / "a\0b"), None) is None


def test_a_linked_worktree_is_its_repo(tmp_path: Path) -> None:
    main = repo(tmp_path / "main")
    linked = main / ".git" / "worktrees" / "w"
    linked.mkdir(parents=True)
    (linked / "commondir").write_text("../..\n")
    work = tmp_path / "w"
    work.mkdir()
    (work / ".git").write_text(f"gitdir: {linked.as_posix()}\n")
    assert found(work) == Checkout(str(work), REMOTE)


def test_a_submodule_has_its_own_address(tmp_path: Path) -> None:
    main = repo(tmp_path / "main")
    module = main / ".git" / "modules" / "sub"
    module.mkdir(parents=True)
    (module / "config").write_text('[remote "origin"]\nurl = https://github.com/x/sub\n')
    (main / "sub").mkdir()
    (main / "sub" / ".git").write_text("gitdir: ../.git/modules/sub\n")
    assert found(main / "sub") == Checkout(str(main / "sub"), "github.com/x/sub")


def test_a_git_file_leads_to_no_network_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows would sign in there."""
    opened: list[str] = []
    real = folders._text

    def text(path: Path) -> str:
        opened.append(str(path))
        return real(path)

    monkeypatch.setattr(folders, "_text", text)
    work = tmp_path / "w"
    work.mkdir()
    for target in ("//evil/share/x", "\\\\evil\\share\\x"):
        (work / ".git").write_text(f"gitdir: {target}\n")
        assert found(work) is None
    (work / ".git").write_text("no such line")
    assert found(work) is None
    assert set(opened) == {str(work / ".git")}


def test_a_repo_of_the_home_folder_is_none(tmp_path: Path) -> None:
    """Dotfiles: what lies below is not the repo's."""
    home = repo(tmp_path / "users") / "example"
    (home / "app").mkdir(parents=True)
    assert found(home / "app", home) is None
    assert found(home / "app") == Checkout(str(tmp_path / "users"), REMOTE)
    repo(home)
    assert found(home / "app", home) is None
    assert found(repo(home / "own"), home) == Checkout(str(home / "own"), REMOTE)


@pytest.mark.parametrize(
    ("root", "remote", "good"),
    [
        ("C:\\code", REMOTE, True),
        ("/code", REMOTE, True),
        ("C:\\", REMOTE, False),
        ("/", REMOTE, False),
        ("code", REMOTE, False),
        ("", REMOTE, False),
        ("/" + "x" * 1_000, REMOTE, False),
        ("/code", "https://github.com/x/y", False),
        ("/code", "tok3n@github.com/x/y", False),
        ("/code", "github.com", False),
        ("/code", "", False),
    ],
)
def test_what_the_server_takes(root: str, remote: str, good: bool) -> None:
    assert is_checkout(Checkout(root, remote)) is good


# --- the same folder ---


def test_where_a_folder_is() -> None:
    desk, lap, pi = "C:\\Code\\Shared", "D:\\shared", "/home/example/shared"
    where = Places([Checkout(desk, REMOTE), Checkout(lap, REMOTE), Checkout(pi, REMOTE)])
    assert where.of(lap) == (lap, desk, pi)
    assert where.of("c:\\code\\shared\\app\\src") == (
        "c:\\code\\shared\\app\\src",
        "D:\\shared\\app\\src",
        "/home/example/shared/app/src",
    )
    assert where.of(f"{pi}/app/../lib/")[1:] == ("C:\\Code\\Shared\\lib", "D:\\shared\\lib")
    for outside in ("C:\\Code", "C:\\Code\\Shared2", "/home/example", "", "  ", "D:shared"):
        assert where.of(outside) == (outside,)


def test_many_repos_cost_little(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every prompt asks: each root is read once, and no two of them are compared."""
    read: list[str] = []

    def count(text: str) -> PurePath:
        read.append(text)
        return parse_path(text)

    monkeypatch.setattr(folders, "parse_path", count)
    where = Places(Checkout(f"/code/{n}", f"github.com/x/{n % 200}") for n in range(300))
    assert where.of("/code/7/src") == ("/code/7/src", "/code/207/src")
    assert len(read) == 301


def test_another_address_is_another_repo() -> None:
    where = Places([Checkout("/a/app", "github.com/x/app"), Checkout("/b/app", "github.com/z/app")])
    assert where.of("/a/app") == ("/a/app",)
    assert Places([]).of("/a/app") == ("/a/app",)


# --- in the database ---


@pytest.fixture
def device(conn: sqlite3.Connection) -> int:
    for name in ("desk", "lap"):
        conn.execute(
            "INSERT INTO devices (uuid, name, added_at) VALUES (?, ?, '2026-12-15T12:00:00Z')",
            (name, name),
        )
    return 1


def test_the_last_word_about_a_folder_counts(conn: sqlite3.Connection, device: int) -> None:
    keep_checkout(conn, 1, Checkout("C:\\app", REMOTE))
    keep_checkout(conn, 2, Checkout("D:\\app", REMOTE))
    keep_checkout(conn, 1, Checkout("C:\\app", REMOTE))
    assert places(conn).of("D:\\app") == ("D:\\app", "C:\\app")
    keep_checkout(conn, 1, Checkout("c:\\APP", "github.com/x/other"))
    assert places(conn).of("D:\\app") == ("D:\\app",)
    assert conn.execute("SELECT count(*) FROM checkouts").fetchone()[0] == 2


def test_one_path_with_another_repo_on_each_pc() -> None:
    """Whose session it is can't be told; what must stay hidden is hidden in all of them."""
    other = "github.com/x/other"
    same = [Checkout("C:\\app", REMOTE), Checkout("c:\\APP", other)]
    where = Places([*same, Checkout("/lap/app", REMOTE), Checkout("/pi/app", other)])
    assert where.of("C:\\app\\src") == ("C:\\app\\src",)
    assert where.of("/lap/app") == ("/lap/app",)
    assert set(where.every("C:\\app")) == {"C:\\app", "/lap/app", "/pi/app"}


def test_the_repos_a_server_hasnt_heard_of(
    conn: sqlite3.Connection, device: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of every project, however many sessions there are, and of the newest sessions."""
    clock = FixedClock(NOW)
    monkeypatch.setattr(folders, "_MAX_FOLDERS", 4)
    names = ("known", "work", "pro", "more", "old")
    known, worked, project, added, old = (repo(tmp_path / name) for name in names)
    keep_checkout(conn, 1, Checkout(str(known), REMOTE))
    cwds = [old, known / "a", worked, worked / "b", tmp_path / "none"]
    for number, cwd in enumerate(cwds):
        Sessions(conn, clock).start(
            f"s{number}", cwd=str(cwd), transcript_src=None, source=StartSource.STARTUP
        )
    memory = Memory(conn, clock, UTC)
    e = memory.add_episode(EpisodeKind.PROJECT, "Pro", provenance=STATED, path=str(project))
    memory.add_folder(e.id, str(added), provenance=STATED)
    got = [c.root for c in unknown_checkouts(conn, None)]
    assert sorted(got) == sorted(map(str, (worked, project, added)))
    keep_checkout(conn, 1, Checkout(str(known), "github.com/x/older"))  # or another PC's
    assert Checkout(str(known), REMOTE) in unknown_checkouts(conn, None)
