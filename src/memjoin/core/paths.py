"""Where the data lives (CLAUDE.md: `~/.personal-memory/`, override with `MEMORY_HOME`), and
how stored folder paths compare."""

import hashlib
import ntpath
import posixpath
import re
from collections.abc import Mapping
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

DB_NAME = "memory.db"
CONFIG_NAME = "config.toml"
OUTBOX_NAME = "outbox.db"  # on a PC whose memory is on a server
COPY_FOR = "copy-for.txt"  # beside the copy that `retire` made: the place it is for
MOVED_TO = "moved-to.txt"  # where the memory went (`core.moving`)
PACKAGE_FILE = Path(__file__)  # whose checkout decides the default (tests swap it)
WORKTREE_HOME = ".memory-home"  # in the project's folder, gitignored
ERROR_LOG = Path("logs") / "hook-errors.log"
MARKER_LOG = Path("logs") / "markers.log"  # marker segments not acted on (first words only)
SWEEP_STAMP = Path("logs") / "last-sweep"  # when the daily sweep last started
RETENTION_LOG = Path("logs") / "retention.log"  # expired transcript copies (ids only)
FORGET_LOG = Path("logs") / "forget.log"  # forgotten records (kind and uuid only)
HOOK_TIMES_LOG = Path("logs") / "hook-times.log"  # hook durations (time, event, ms)
AUTO_LOG = Path("logs") / "auto-runs.log"  # one line per `consolidate --auto` call (numbers only)
AUTO_STOPPED = Path("logs") / "auto-stopped"  # present: `--auto` refuses until `--resume`
PLUGIN_VERSION = Path("logs") / "plugin-version"  # the plugin version that last started a session


UNTIMED_NOTE = "untimed turn: no task"  # its `logs/markers.log` note, counted by `markers`


def untimed_turn_file(home: Path, session_id: int) -> Path:
    """An empty file: this session's last turn was 10+ min of work with no task open, and
    Claude isn't told yet (owner, 2026-11-17)."""
    return home / "logs" / f"untimed-turn-{session_id}"


def refused_end_file(home: Path, session_id: int) -> Path:
    """An empty file: this session's last `task done` was refused, and Claude isn't told yet."""
    return home / "logs" / f"refused-end-{session_id}"


def refused_mode_file(home: Path, session_id: int) -> Path:
    """An empty file: this session's last mode switch was refused (a folder too broad for a
    project, wave 2 A5.13), and Claude isn't told yet."""
    return home / "logs" / f"refused-mode-{session_id}"


def lookup_file(home: Path, ext_id: str) -> Path:
    """An empty file: this session started in look-up mode (`core.delivery`). Named by a digest
    of Claude Code's session id, as is the next one by its folder: no text of a payload
    reaches a file name."""
    return home / "logs" / f"lookup-{_digest(ext_id)}"


def lookup_next_file(home: Path, cwd: str) -> Path:
    """What a session that ended with `/clear` or `/resume` in this folder leaves for the one
    that follows it in the same window: the time and its mode."""
    return home / "logs" / f"lookup-next-{_digest(cwd)}"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def user_home(env: Mapping[str, str]) -> str | None:
    """The user's home folder as the OS names it: `USERPROFILE` first (Windows; Git Bash's
    `HOME` is `/c/…`), then `HOME`."""
    return env.get("USERPROFILE") or env.get("HOME") or None


def data_dir(env: Mapping[str, str]) -> Path:
    """`MEMORY_HOME` (with `~` expanded), else `default_home()`. Code in a linked git worktree
    is unfinished work beside the installed copy, so its default is a throwaway folder in its
    own project (as the source lies there, `uv run` included): a new migration there must
    never meet the real database (plan 0015)."""
    home = env.get("MEMORY_HOME")
    if home:
        return Path(home).expanduser()
    if _in_linked_worktree(PACKAGE_FILE):
        return PACKAGE_FILE.parents[3] / WORKTREE_HOME  # <project>/src/memjoin/core/
    return default_home()


def default_home() -> Path:
    """The real data dir when `MEMORY_HOME` doesn't move it."""
    return Path.home() / ".personal-memory"


def _in_linked_worktree(file: Path) -> bool:
    """Whether the nearest `.git` above `file` is a linked worktree's: a file that points to
    `…/worktrees/<name>` (a submodule's points to `…/modules/<name>`). One that can't be read
    counts as a worktree, the safe side."""
    for folder in file.parents:
        git = folder / ".git"
        if git.is_dir():
            return False
        if git.is_file():
            try:
                target = re.split(rb"[\\/]", git.read_bytes().strip())
            except OSError:
                return True
            return target[-2:-1] == [b"worktrees"]
    return False


# A UNC path with either slash (`//server/share`, as the batch header writes `\\server\share`;
# wave 2, 0.9). Exactly two leading slashes and a share; three or more stay POSIX.
_UNC = re.compile(r"[\\/]{2}[^\\/]+[\\/][^\\/]")


def parse_path(text: str) -> PurePath:
    """A stored folder path: Windows paths compare case-insensitively, POSIX paths as written.
    Windows: a drive (`C:/`), any backslash, or a UNC share with forward slashes."""
    if re.match(r"[A-Za-z]:[\\/]", text) or "\\" in text or _UNC.match(text):
        return PureWindowsPath(ntpath.normpath(text))
    return PurePosixPath(posixpath.normpath(text))


def resolve_folder(value: str, *, cwd: str, home: str | None) -> str:
    """A folder argument as the user typed it, made absolute and normal (wave 2, A6.11): `~`
    or `~/…` (`~\\…`) under `home`, a relative one under `cwd`, each in its own flavour
    (`parse_path`). PowerShell passes `~` through unexpanded, and project folders are
    absolute, so `--cwd .` matched none. What can't be placed stays as written: `~` with no
    absolute home, `~user`, a drive-relative `C:foo`."""
    text = value.strip()
    if text == "~" or text[:2] in ("~/", "~\\"):
        if not home or not parse_path(home.strip()).is_absolute():
            return value
        text = home.strip() + text[1:]
    elif text.startswith("~"):
        return value
    if re.match(r"[A-Za-z]:(?![\\/])", text):  # drive-relative: which folder is unknown
        return value
    path = parse_path(text)
    if path.is_absolute():
        return str(path)
    return str(parse_path(str(parse_path(cwd) / text)))


def path_within(path: str, root: str) -> bool:
    """`path` is `root` or inside it, by whole components; Windows never matches POSIX."""
    where, top = parse_path(path), parse_path(root)
    return type(where) is type(top) and (where == top or top in where.parents)
