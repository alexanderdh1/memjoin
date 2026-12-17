"""One folder in several places (plan 0015, question 8).

A project is found by its folder, and the same project has another folder on another PC. So a
session's folder is looked up in every place it has (`Places.of`). Two things say that two
folders are the same:

- **A git repo** that both PCs have: the same remote address, and the same folder inside the
  repo. `Checkout` is one PC's copy of a repo; `Places` compares them. Nothing is stored per
  project, so two projects in one repo stay two, and one that is made later is found as well.
- **The user's word** (`memjoin add-folder`), kept in `project_folders`.

Never a folder's name alone: two projects called `app` would become one.

Nothing here runs git: `find_checkout` reads `.git` itself. Stdlib only.
"""

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePath
from urllib.parse import urlsplit

from memjoin.core.paths import parse_path, path_within

MAX_PATH = 1_000  # characters
MAX_REMOTE = 300
MAX_CHECKOUTS = 100  # in one message
_MAX_CONFIG = 200_000  # bytes; git's own file is a few hundred
_MAX_FOLDERS = 200  # of sessions


@dataclass(frozen=True)
class Checkout:
    """A PC has the repo `remote` (like `github.com/x/y`) in the folder `root`."""

    root: str
    remote: str


class Places:
    """Where a folder is. Without checkouts, as on one machine: only where it is."""

    def __init__(self, checkouts: Iterable[Checkout]) -> None:
        self._every = [(parse_path(c.root), c.remote) for c in dict.fromkeys(checkouts)]
        remotes: dict[PurePath, set[str]] = {}  # a path knows how its system compares
        for root, remote in self._every:
            remotes.setdefault(root, set()).add(remote)
        self._sure = [(root, remote) for root, remote in self._every if len(remotes[root]) == 1]

    def of(self, folder: str) -> tuple[str, ...]:
        """The folder itself, then the same one in the other checkouts of its repo. A folder
        that holds one repo on this PC and another on that PC leads nowhere: whose session it
        is can't be told, and one project's facts must not be shown in another."""
        return _places(folder, self._sure)

    def every(self, folder: str) -> tuple[str, ...]:
        """As `of`, with every place it may have: for what must stay hidden or left out."""
        return _places(folder, self._every)


def _places(folder: str, checkouts: list[tuple[PurePath, str]]) -> tuple[str, ...]:
    if not checkouts or not folder.strip():
        return (folder,)
    path = parse_path(folder)
    found = {path: folder}
    above = {path, *path.parents}
    for here, remote in checkouts:
        if here not in above:
            continue
        inside = path.relative_to(here).parts
        for there, other in checkouts:
            if other == remote:
                place = there.joinpath(*inside)
                found.setdefault(place, str(place))
    return tuple(found.values())


def places(conn: sqlite3.Connection) -> Places:
    """Of every PC, also one that sends no more: its folders still name the same projects."""
    rows = conn.execute("SELECT root, remote FROM checkouts ORDER BY device_id, root")
    return Places(Checkout(row["root"], row["remote"]) for row in rows)


def keep_checkout(conn: sqlite3.Connection, device_id: int, checkout: Checkout) -> None:
    """What a PC said last about the folder counts. Inside the caller's transaction. Nothing
    ends a row: a folder that is gone still names the project of its old sessions."""
    for row in conn.execute(
        "SELECT root FROM checkouts WHERE device_id = ?", (device_id,)
    ).fetchall():
        if same_folder(row["root"], checkout.root):
            conn.execute(
                "DELETE FROM checkouts WHERE device_id = ? AND root = ?", (device_id, row["root"])
            )
    conn.execute(
        "INSERT INTO checkouts (device_id, root, remote) VALUES (?, ?, ?)",
        (device_id, checkout.root, checkout.remote),
    )


def same_folder(a: str, b: str) -> bool:
    """As `paths.path_within` compares: Windows paths case-insensitively, never Windows with
    POSIX."""
    first, second = parse_path(a), parse_path(b)
    return type(first) is type(second) and first == second


# --- a repo's address ---

_HOST = r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?"
_REMOTE = re.compile(rf"{_HOST}(?:/[^/\s@:?#\\]+)+")
_SCP = re.compile(r"(?:[^@/\\:\s]+@)?([^@/\\:\s]{2,}):(?!//)(.+)")  # git@host:x/y; never `C:/x`


def normalise_remote(url: str) -> str | None:
    """`github.com/x/y` for every way to write that address. None: a local path, or nothing
    that names a repo. A user name, password, token and port are dropped, so they never leave
    this PC."""
    text = url.strip()
    if "://" in text:
        try:
            parts = urlsplit(text)
            host, path = parts.hostname or "", parts.path
        except ValueError:
            return None
        if parts.scheme.casefold() not in ("https", "http", "ssh", "git", "git+ssh"):
            return None
    elif (match := _SCP.fullmatch(text)) is not None:
        host, path = match[1], match[2]
    else:
        return None
    path = path.strip("/").casefold().removesuffix(".git").rstrip("/")
    found = f"{host.casefold()}/{path}"
    return found if is_remote(found) else None


def is_remote(text: str) -> bool:
    """Whether it looks like what `normalise_remote` gives."""
    return len(text) <= MAX_REMOTE and _REMOTE.fullmatch(text) is not None


def is_checkout(checkout: Checkout) -> bool:
    """Whether it can be used; the server asks it of a PC's word too."""
    root = checkout.root
    return is_remote(checkout.remote) and 0 < len(root) <= MAX_PATH and placeable(parse_path(root))


def placeable(root: PurePath) -> bool:
    """Absolute, and not a whole drive: everything on it would be in it."""
    return root.is_absolute() and root.parent != root


# --- reading `.git` ---


def unknown_checkouts(conn: sqlite3.Connection, user_home: str | None) -> list[Checkout]:
    """This PC's repos that the server hasn't heard of, among the folders of every project and
    of the newest sessions. So a project is found on the second PC once the first has sent
    anything at all, and a sensitive one isn't shown there for lack of a session in it.

    It looks at every one of these folders, and a drive that isn't there can take seconds to
    say so: nothing for a hook to wait for."""
    known = {Checkout(*row) for row in conn.execute("SELECT root, remote FROM checkouts")}
    projects = conn.execute(
        "SELECT path FROM episodes WHERE path IS NOT NULL UNION SELECT path FROM project_folders"
    )
    sessions = conn.execute(
        "SELECT cwd FROM sessions WHERE trim(cwd) <> '' GROUP BY cwd ORDER BY max(id) DESC LIMIT ?",
        (_MAX_FOLDERS,),
    )
    found: dict[str, Checkout] = {}
    for folder in dict.fromkeys(row[0] for rows in (projects, sessions) for row in rows):
        if any(path_within(folder, root) for root in found):
            continue
        checkout = find_checkout(folder, user_home)
        if checkout is not None:
            found[checkout.root] = checkout
    return [checkout for checkout in found.values() if checkout not in known][:MAX_CHECKOUTS]


def find_checkout(cwd: str, user_home: str | None) -> Checkout | None:
    """The repo that `cwd` is in, with its remote; None without one, or if anything about it
    can't be read.

    A repo of the whole home folder (dotfiles), or of one above it, is none: every folder in
    it would count as the repo's, tracked or not, and two that only share a name would become
    one."""
    if not cwd.strip() or not Path(cwd).is_absolute():  # nor a folder of another system
        return None
    try:
        for folder in (Path(cwd), *Path(cwd).parents):
            git = folder / ".git"
            if git.is_dir():
                config = git / "config"
            elif git.is_file():
                linked = _linked(git, folder)
                if linked is None:
                    return None
                config = linked
            else:
                continue
            root = str(folder)
            if user_home and path_within(user_home, root):
                return None
            remote = _remote(_text(config))
            found = Checkout(root, remote or "")
            return found if is_checkout(found) else None
    except OSError, ValueError:  # gone, not ours to read, not UTF-8, an impossible name
        return None
    return None


def _linked(git: Path, folder: Path) -> Path | None:
    """The settings of a linked worktree (its `commondir` leads to the repo's own folder) or
    of a submodule. Nothing on a network share is opened because a file in a folder says so:
    Windows would sign in there."""
    match = re.match(r"gitdir:\s*(.+?)\s*\Z", _text(git))
    if match is None:
        return None
    target = _follow(folder, match[1], folder)
    if target is None:
        return None
    common = target / "commondir"
    if common.is_file():
        target = _follow(target, _text(common).strip(), folder)
        if target is None:
            return None
    return target / "config"


def _follow(base: Path, text: str, repo: Path) -> Path | None:
    """The text is checked too: on POSIX `\\\\host\\x` is an odd local name, not a share, but
    the same folder opened on Windows would sign in there, so both refuse it."""
    target = base / text
    shared = _on_a_share(Path(text)) or _on_a_share(target)
    return None if shared and not _on_a_share(repo) else target


def _on_a_share(path: Path) -> bool:
    return str(path).replace("/", "\\").startswith("\\\\")


def _text(path: Path) -> str:
    with path.open("rb") as file:
        data = file.read(_MAX_CONFIG + 1)
    if len(data) > _MAX_CONFIG:
        raise ValueError("far bigger than git's own files")
    return data.decode("utf-8")


_SECTION = re.compile(r'\s*\[\s*([A-Za-z0-9.-]+)(?:\s+"((?:[^"\\]|\\.)*)")?\s*\]')
_URL = re.compile(r"\s*url\s*=\s*(.*)", re.IGNORECASE)


def _remote(config: str) -> str | None:
    """`origin`'s address, else that of the only remote."""
    urls: dict[str, str] = {}
    name: str | None = None
    for line in config.splitlines():
        section = _SECTION.match(line)
        if section is not None:
            name = section[2] if section[1].casefold() == "remote" else None
            line = line[section.end() :]
        url = _URL.match(line)
        if url is not None and name is not None:
            urls.setdefault(name, _value(url[1]))  # git fetches from the first one
    if "origin" in urls:
        return normalise_remote(urls["origin"])
    return normalise_remote(next(iter(urls.values()))) if len(urls) == 1 else None


def _value(text: str) -> str:
    """Without quotes, and without a comment after the value."""
    quoted = re.match(r'"((?:[^"\\]|\\.)*)"', text)
    if quoted is not None:
        return re.sub(r"\\(.)", r"\1", quoted[1])
    return re.split(r"\s[#;]", text, maxsplit=1)[0].strip()
