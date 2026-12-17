"""`memjoin export` (design chunk 10, "Export"): write the Markdown files and commit them in the
data dir's local git.

- One read snapshot: the files are rendered inside one read transaction, so a hook writing
  meanwhile can't make a file disagree with itself. The export never writes the database.
- A file is replaced (temp file, then rename) only when its bytes changed; a file that can't
  be replaced is reported and the others are still written. Temp files are made outside
  `export/` (`locks/export-tmp/`, same volume). Other files in `export/` are left alone.
- **Only the public files are ever staged**, by name (never `sensitive.md`, a stray file
  or a leftover temp file).
- **`sensitive.md` is never committed:** before every commit git itself must say the file is
  ignored (`check-ignore`, which also honours `.git/info/exclude`) and not tracked
  (`ls-files`); otherwise the commit is skipped.
- Git runs with no prompts, hooks (`core.hooksPath` is an empty folder: not even a
  post-commit hook), signing or line-ending conversion, with the repository
  given explicitly (`GIT_DIR` and friends from the caller's environment are dropped), and a
  timeout. A git problem never fails the export itself.
- One export at a time (a lock beside the data, not inside `export/`).
"""

import os
import sqlite3
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import tzinfo
from pathlib import Path
from typing import Literal

from memjoin.adapters.cli.common import error_count, session_card
from memjoin.core.backups import BackupBusyError, backup_lock
from memjoin.core.clock import Clock, local_date
from memjoin.core.config import Config
from memjoin.core.export import EXPORT_FILES, export_files, record_ids

EXPORT_DIR = "export"
SENSITIVE = f"{EXPORT_DIR}/sensitive.md"
GIT_TIMEOUT_S = 30
_GIT_CONFIG = [
    "-c", "commit.gpgsign=false",
    "-c", "core.autocrlf=false",
    "-c", "core.safecrlf=false",
    "-c", "user.name=memjoin",
    "-c", "user.email=memjoin@localhost",
]  # fmt: skip
# Variables that point git at another repository's parts (wave 2, A6.5: `--git-dir` doesn't
# override GIT_COMMON_DIR, so a stray one would send refs, objects and `gc` elsewhere).
_DROPPED_ENV = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_PREFIX",
)

GitStatus = Literal["committed", "unchanged", "reset", "no-repo", "no-git", "skipped", "failed"]
AFTER_FORGET = "export after forget"
BECAME_SENSITIVE = "export after a record became sensitive"


@dataclass(frozen=True)
class ExportResult:
    changed: tuple[str, ...]
    failed: tuple[str, ...]
    git: GitStatus
    note: str = ""  # why git skipped or failed: one short line, no record content


class ExportBusyError(Exception):
    """Another export holds the lock."""


def write_export(
    conn: sqlite3.Connection,
    home: Path,
    clock: Clock,
    *,
    zone: tzinfo | None,
    config: Config,
    git: str | None,
    env: Mapping[str, str] | None = None,
) -> ExportResult:
    try:
        with backup_lock(home / "locks" / "export"):
            files = _render(conn, home, clock, zone, config)
            changed, failed = _write(home / EXPORT_DIR, home / "locks" / "export-tmp", files)
            public = [f"{EXPORT_DIR}/{name}" for name in files if name != "sensitive.md"]
            hidden = record_ids(files.get("sensitive.md", ""))
            status, note = _commit(home, clock, zone, git, env, public, hidden)
            return ExportResult(changed, failed, status, note)
    except BackupBusyError:
        raise ExportBusyError("another export is running") from None


def _render(
    conn: sqlite3.Connection, home: Path, clock: Clock, zone: tzinfo | None, config: Config
) -> dict[str, str]:
    conn.execute("BEGIN")  # one snapshot for every file
    try:
        card = session_card(
            conn, clock, cwd=None, config=config, zone=zone, hook_errors=error_count(home)
        )
        return export_files(conn, clock, zone, card=card.text)
    finally:
        conn.execute("ROLLBACK")


def _write(
    folder: Path, scratch: Path, files: dict[str, str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    folder.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    changed, failed = [], []
    for name, text in files.items():
        path = folder / name
        data = text.encode("utf-8")
        try:
            if path.is_file() and path.read_bytes() == data:
                continue
            tmp = scratch / f"{name}.tmp"
            try:
                tmp.write_bytes(data)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        except OSError:
            failed.append(name)
            continue
        changed.append(name)
    return tuple(sorted(changed)), tuple(sorted(failed))


def _commit(
    home: Path,
    clock: Clock,
    zone: tzinfo | None,
    git: str | None,
    env: Mapping[str, str] | None,
    public: list[str],
    hidden: set[str] | None = None,
) -> tuple[GitStatus, str]:
    """Commit the public files; or, when a record the last commit published is sensitive
    now (`hidden`: the ids `sensitive.md` holds), replace the history as after a forget, so
    its old text leaves git (wave 2, A1.8; owner, 2026-11-12). The last commit is read, not
    the files on disk: a refused reset is then tried again by the next export."""
    if not (home / ".git").is_dir():
        return "no-repo", ""
    if git is None:
        return "no-git", ""
    run = _runner(home, git, env)

    try:
        if run("check-ignore", "-q", "--no-index", "--", SENSITIVE).returncode != 0:
            return "skipped", "git does not ignore export/sensitive.md"
        if run("ls-files", "--error-unmatch", "--", SENSITIVE).returncode == 0:
            return "skipped", "export/sensitive.md is tracked by git"
        if hidden and hidden & _published(run, public):
            return reset_history(home, clock, zone, git, env, message=BECAME_SENSITIVE)
        added = run("add", "--", *public)
        if added.returncode != 0:
            return "failed", _last_line(added.stderr)
        if run("diff", "--cached", "--quiet", "--", *public).returncode == 0:
            return "unchanged", ""
        message = f"export {local_date(clock.now(), zone).isoformat()}"
        done = run("commit", "-q", "--no-verify", "-m", message, "--", *public)
        if done.returncode != 0:
            return "failed", _last_line(done.stderr)
    except (OSError, subprocess.SubprocessError) as exc:
        return "failed", type(exc).__name__
    return "committed", ""


def _published(
    run: Callable[..., subprocess.CompletedProcess[bytes]], public: list[str]
) -> set[str]:
    """The record ids the last commit holds in the public files (none before a first commit)."""
    ids: set[str] = set()
    for path in public:
        shown = run("show", f"HEAD:{path}")
        if shown.returncode == 0:
            ids |= record_ids(shown.stdout.decode("utf-8", errors="replace"))
    return ids


def _last_line(stderr: bytes) -> str:
    lines = stderr.decode("utf-8", errors="replace").strip().splitlines()
    return " ".join(lines[-1].split())[:200] if lines else "git exited with an error"


GIT_TEXT: dict[GitStatus, str] = {
    "committed": "committed",
    "unchanged": "no changes",
    "reset": "history reset (a record became sensitive; its old commits are gone)",
    "no-repo": "no repository (run memjoin init)",
    "no-git": "git not found",
    "skipped": "skipped",
    "failed": "commit failed",
}


def report(result: ExportResult) -> str:
    """The owner's lines: which files changed, and what git did."""
    files = (
        f"export: {len(result.changed)} files changed ({', '.join(result.changed)})"
        if result.changed
        else "export: no changes"
    )
    lines = [files]
    if result.failed:
        lines.append(f"export: could not write {', '.join(result.failed)}")
    git = GIT_TEXT[result.git] + (f": {result.note}" if result.note else "")
    lines.append(f"git: {git}")
    return "\n".join(lines) + "\n"


ResetStatus = Literal["reset", "no-repo", "no-git", "skipped", "failed"]


def reset_history(
    home: Path,
    clock: Clock,
    zone: tzinfo | None,
    git: str | None,
    env: Mapping[str, str] | None = None,
    message: str = AFTER_FORGET,
) -> tuple[ResetStatus, str]:
    """Replace the export's git history with one commit of the current export (owner
    decision 3: after a forget, old commits keep the forgotten text). Every ref but the
    current branch is deleted (tags, other branches, stash, notes), `ORIG_HEAD`-style files
    removed, the reflog expired and unreachable objects pruned; then exactly one commit must
    be left. Running it again on a one-commit history gives the same result. A detached HEAD
    or a `sensitive.md` git doesn't ignore is refused before anything changes."""
    if not (home / ".git").is_dir():
        return "no-repo", ""
    if git is None:
        return "no-git", ""
    run = _runner(home, git, env)
    try:
        if run("check-ignore", "-q", "--no-index", "--", SENSITIVE).returncode != 0:
            return "skipped", "git does not ignore export/sensitive.md"
        if run("ls-files", "--error-unmatch", "--", SENSITIVE).returncode == 0:
            return "skipped", "export/sensitive.md is tracked by git"
        head = run("symbolic-ref", "-q", "HEAD")
        branch = head.stdout.decode("utf-8", errors="replace").strip()
        if head.returncode != 0 or not branch:
            return "failed", "HEAD is detached; check out a branch in the data dir"
        # the export's own files by name, as an export stages them: a glob took strays too
        # (wave 2, A6.9); one that is missing is left out
        public = [
            f"{EXPORT_DIR}/{name}"
            for name in EXPORT_FILES
            if f"{EXPORT_DIR}/{name}" != SENSITIVE and (home / EXPORT_DIR / name).is_file()
        ]
        if public and run("add", "--", *sorted(public)).returncode != 0:
            return "failed", "git add failed"
        tree = run("write-tree")
        if tree.returncode != 0:
            return "failed", _last_line(tree.stderr)
        text = f"{message} {local_date(clock.now(), zone).isoformat()}"
        commit = run("commit-tree", tree.stdout.decode().strip(), "-m", text)
        if commit.returncode != 0:
            return "failed", _last_line(commit.stderr)
        if run("update-ref", branch, commit.stdout.decode().strip()).returncode != 0:
            return "failed", "git update-ref failed"
        refs = run("for-each-ref", "--format=%(refname)").stdout.decode("utf-8", "replace")
        for ref in refs.split():
            if ref != branch and run("update-ref", "-d", ref).returncode != 0:
                return "failed", "a ref couldn't be deleted"
        for name in ("ORIG_HEAD", "FETCH_HEAD", "MERGE_HEAD", "CHERRY_PICK_HEAD"):
            (home / ".git" / name).unlink(missing_ok=True)
        for step in (("reflog", "expire", "--expire=now", "--all"), ("gc", "--prune=now", "-q")):
            if run(*step).returncode != 0:
                return "failed", f"git {step[0]} failed"
        left = run("rev-list", "--all", "--count").stdout.decode().strip()
        if left != "1":
            return "failed", "more than one commit is left"
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError) as exc:
        return "failed", type(exc).__name__
    return "reset", ""


def _runner(
    home: Path, git: str, env: Mapping[str, str] | None
) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    base = dict(env if env is not None else os.environ)
    for key in _DROPPED_ENV:
        base.pop(key, None)
    base["GIT_TERMINAL_PROMPT"] = "0"
    no_hooks = home / "locks" / "no-hooks"
    no_hooks.mkdir(parents=True, exist_ok=True)
    # The data dir's own repository, named outright: with only `-C home`, a broken `.git`
    # let git find an enclosing repository, commit the export into it, and a forget's history
    # reset would have wiped that repository (wave 2, A6.5).
    pinned = [f"--git-dir={(home / '.git').resolve()}", f"--work-tree={home.resolve()}"]
    prefix = [git, "-C", str(home), *pinned, *_GIT_CONFIG, "-c", f"core.hooksPath={no_hooks}"]

    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [*prefix, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=GIT_TIMEOUT_S,
            env=base,
            check=False,
        )

    return run


def export_after_forget(
    conn: sqlite3.Connection,
    home: Path,
    clock: Clock,
    *,
    zone: tzinfo | None,
    config: Config,
    git: str | None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """The export a forget ends with: the files, then the history reset. Returns the report
    lines; raises RuntimeError when either is incomplete (the forget then stays pending). No
    repository is complete: there is no history to clean. A repository without git is not:
    its old commits still hold the text (wave 2, A1.2), so `--finish` must run with git."""
    result = write_export(conn, home, clock, zone=zone, config=config, git=git, env=env)
    lines = [f"export: {len(result.changed)} files changed"]
    if result.failed or result.git in ("failed", "skipped"):
        lines.append(f"export: {GIT_TEXT[result.git]}")
        raise ExportIncomplete(lines)
    status, note = reset_history(home, clock, zone, git, env)
    text = {
        "reset": "git: history reset to one commit",
        "no-repo": "git: no repository (nothing to reset)",
        "no-git": "git: git not found, history not reset; run `memjoin forget --finish` with git",
        "skipped": "git: history not reset",
        "failed": "git: history reset failed",
    }[status]
    lines.append(f"{text}: {note}" if note else text)
    if status in ("failed", "skipped", "no-git"):
        raise ExportIncomplete(lines)
    return lines


class ExportIncomplete(RuntimeError):
    """The export or the history reset after a forget didn't finish; `lines` says how."""

    def __init__(self, lines: list[str]) -> None:
        super().__init__("export incomplete")
        self.lines = lines
