"""`memjoin export`: the Markdown files, the local git commit, and the export after a run."""

import io
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from git_safety import temp_only
from memjoin.adapters.cli import exporting
from memjoin.adapters.cli.main import _export_after, main
from memjoin.core.backups import backup_lock
from memjoin.core.clock import FixedClock
from memjoin.core.config import Config
from memjoin.core.db import connect
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
GIT = shutil.which("git")
needs_git = pytest.mark.skipif(GIT is None, reason="git not installed")


def cli(home: Path, *argv: str, git: str | None = GIT) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=git,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # The owner's own git settings must not matter: an empty global config by default.
    empty = tmp_path / "gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    h = tmp_path / "memory"
    assert cli(h, "init")[0] == 0
    return h


def git(home: Path, *args: str) -> str:
    assert GIT is not None
    done = subprocess.run(
        [GIT, "-C", str(temp_only(home)), *args], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def commits(home: Path) -> int:
    out = git(home, "rev-list", "--count", "HEAD")
    return int(out) if out.isdigit() else 0


def add_fact(home: Path, text: str, *, sensitive: bool = False) -> None:
    conn = connect(home / "memory.db")
    try:
        Memory(conn, FixedClock(NOW), UTC).add_fact(
            text,
            Category.TOOLING,
            provenance=Provenance(Source.STATED),
            confidence=0.9,
            sensitive=sensitive,
        )
    finally:
        conn.close()


@needs_git
def test_first_export_writes_every_file_and_commits(home: Path) -> None:
    add_fact(home, "uses walrus tools", sensitive=True)
    code, out, err = cli(home, "export")
    assert (code, err) == (0, "")
    names = sorted(p.name for p in (home / "export").iterdir())
    assert names == sorted(
        [
            "facts.md",
            "knowledge.md",
            "learning.md",
            "profile.md",
            "runs.md",
            "sensitive.md",
            "sessions.md",
            "time.md",
        ]
    )
    assert out.splitlines()[0].startswith("export: 8 files changed (facts.md, knowledge.md")
    assert out.splitlines()[-1] == "git: committed"
    assert git(home, "ls-files", "export/sensitive.md") == ""
    assert "walrus" in (home / "export" / "sensitive.md").read_text(encoding="utf-8")
    assert git(home, "log", "-1", "--format=%s") == "export 2026-11-01"
    assert "walrus" not in git(home, "log", "-p", "--all")


@needs_git
def test_an_unchanged_export_writes_and_commits_nothing(home: Path) -> None:
    cli(home, "export")
    before = {p.name: p.stat().st_mtime_ns for p in (home / "export").iterdir()}
    code, out, _ = cli(home, "export")
    assert code == 0
    assert out == "export: no changes\ngit: no changes\n"
    assert {p.name: p.stat().st_mtime_ns for p in (home / "export").iterdir()} == before
    assert commits(home) == 1


@needs_git
def test_a_change_rewrites_only_its_files_and_commits_once(home: Path) -> None:
    cli(home, "export")
    add_fact(home, "uses R")
    code, out, _ = cli(home, "export")
    assert code == 0
    assert "facts.md" in out.splitlines()[0]
    assert "runs.md" not in out.splitlines()[0]
    assert commits(home) == 2


def test_without_a_repository_the_files_are_still_written(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    code, out, _ = cli(home, "export", git=None)
    assert code == 0
    assert out.splitlines()[-1] == "git: no repository (run memjoin init)"
    assert (home / "export" / "facts.md").is_file()


@needs_git
def test_without_git_the_files_are_still_written(home: Path) -> None:
    code, out, _ = cli(home, "export", git=None)
    assert code == 0
    assert out.splitlines()[-1] == "git: git not found"


@needs_git
def test_a_negated_ignore_rule_skips_the_commit(home: Path) -> None:
    with (home / ".gitignore").open("a", encoding="utf-8") as f:
        f.write("!/export/sensitive.md\n")
    code, out, _ = cli(home, "export")
    assert code == 0
    assert out.splitlines()[-1] == "git: skipped: git does not ignore export/sensitive.md"
    assert commits(home) == 0


@needs_git
def test_an_ignore_rule_in_info_exclude_is_enough(home: Path) -> None:
    text = (home / ".gitignore").read_text(encoding="utf-8")
    (home / ".gitignore").write_text(text.replace("/export/sensitive.md\n", ""), "utf-8")
    exclude = home / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text("/export/sensitive.md\n", encoding="utf-8")
    _code, out, _ = cli(home, "export")
    assert out.splitlines()[-1] == "git: committed"
    assert git(home, "ls-files", "export/sensitive.md") == ""


@needs_git
def test_a_tracked_sensitive_file_skips_the_commit(home: Path) -> None:
    cli(home, "export")
    git(home, "add", "-f", "export/sensitive.md")
    git(home, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "oops")
    add_fact(home, "uses R")
    _code, out, _ = cli(home, "export")
    assert out.splitlines()[-1] == "git: skipped: export/sensitive.md is tracked by git"
    assert commits(home) == 2


@needs_git
def test_signing_and_commit_hooks_cannot_stop_or_hang_it(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "signing"
    config.write_text("[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = no-such-gpg\n", "utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    hook = home / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    _code, out, _ = cli(home, "export")
    assert out.splitlines()[-1] == "git: committed"


@needs_git
def test_a_stale_index_lock_fails_the_commit_and_stays(home: Path) -> None:
    lock = home / ".git" / "index.lock"
    lock.write_text("", encoding="utf-8")
    code, out, _ = cli(home, "export")
    assert code == 0
    assert out.splitlines()[-1].startswith("git: commit failed: ")
    assert lock.exists()
    assert (home / "export" / "facts.md").is_file()


def test_a_file_that_cannot_be_replaced_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    real = Path.replace

    def replace(self: Path, target: Path) -> Path:
        if Path(target).name == "facts.md":
            raise PermissionError("open in an editor")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    code, out, _ = cli(home, "export", git=None)
    assert code == 1
    assert "export: could not write facts.md" in out
    assert (home / "export" / "time.md").is_file()
    assert not (home / "export" / "facts.md").exists()
    assert not list((home / "export").glob(".*.tmp"))


def test_export_as_a_file_is_an_error(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    (home / "export").write_text("not a folder", encoding="utf-8")
    code, _, err = cli(home, "export", git=None)
    assert code == 1
    assert "can't write" in err


def test_a_stray_file_is_left_alone(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    (home / "export").mkdir()
    (home / "export" / "notes.txt").write_text("mine", encoding="utf-8")
    code, out, _ = cli(home, "export", git=None)
    assert code == 0
    assert "notes.txt" not in out
    assert (home / "export" / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_a_running_export_makes_the_next_one_busy(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    with backup_lock(home / "locks" / "export"):
        code, _, err = cli(home, "export", git=None)
    assert code == 1
    assert "busy" in err


def test_an_export_never_writes_the_database(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    add_fact(home, "uses R")
    watcher = connect(home / "memory.db")
    try:
        before = watcher.execute("PRAGMA data_version").fetchone()[0]
        cli(home, "export", git=None)
        assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
    finally:
        watcher.close()


def test_an_export_error_after_a_run_keeps_the_runs_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("x")

    monkeypatch.setattr(exporting, "write_export", boom)
    err = io.StringIO()
    conn = connect(home / "memory.db")
    try:
        _export_after(conn, home, FixedClock(NOW), UTC, Config(), None, err)
    finally:
        conn.close()
    assert err.getvalue() == "export: failed (RuntimeError)\n"


@needs_git
def test_strays_and_leftover_temp_files_are_never_committed(home: Path) -> None:
    add_fact(home, "uses walrus tools", sensitive=True)
    (home / "export").mkdir()
    (home / "export" / ".sensitive.md.tmp").write_text("walrus", encoding="utf-8")
    (home / "export" / "notes.txt").write_text("mine", encoding="utf-8")
    cli(home, "export")
    tracked = git(home, "ls-files").split()
    assert "export/notes.txt" not in tracked
    assert "export/.sensitive.md.tmp" not in tracked
    assert "export/facts.md" in tracked
    assert "walrus" not in git(home, "log", "-p", "--all")


@needs_git
def test_a_history_reset_stages_only_the_export_files(home: Path) -> None:
    """Wave 2, A6.9: the reset staged `export/*.md` by glob, so a stray `.md` was committed."""
    add_fact(home, "uses walrus tools", sensitive=True)
    cli(home, "export")
    stray = home / "export" / "notes.md"
    stray.write_text("mine", encoding="utf-8")
    (home / "export" / "time.md").unlink()  # a public file that is missing: skipped
    assert exporting.reset_history(home, FixedClock(NOW), UTC, GIT) == ("reset", "")
    tree = git(home, "ls-tree", "-r", "--name-only", "HEAD").split()
    assert "export/notes.md" not in tree
    assert "export/sensitive.md" not in tree
    assert "export/facts.md" in tree
    assert stray.read_text(encoding="utf-8") == "mine"  # left alone on disk


def test_the_export_file_names_are_the_ones_written(tmp_path: Path) -> None:
    from memjoin.core.export import EXPORT_FILES, export_files
    from memjoin.core.migrate import migrate, packaged_migrations

    conn = connect(tmp_path / "m.db")
    migrate(conn, packaged_migrations(), backup_dir=None, clock=FixedClock(NOW))
    assert list(export_files(conn, FixedClock(NOW), UTC)) == list(EXPORT_FILES)
    assert "sensitive.md" in EXPORT_FILES  # written, never staged


@needs_git
def test_no_hook_runs_not_even_post_commit(home: Path, tmp_path: Path) -> None:
    marker = tmp_path / "hook-ran"
    hooks = home / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    for name in ("post-commit", "pre-commit"):
        hook = hooks / name
        hook.write_text(f"#!/bin/sh\ntouch '{marker.as_posix()}'\n", encoding="utf-8")
        hook.chmod(0o755)
    _code, out, _ = cli(home, "export")
    assert out.splitlines()[-1] == "git: committed"
    assert not marker.exists()


def test_a_failing_write_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    real = Path.write_bytes

    def write_bytes(self: Path, data: bytes) -> int:
        if self.name == "facts.md.tmp":
            real(self, data[:3])
            raise OSError("disk full")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    code, out, _ = cli(home, "export", git=None)
    assert code == 1
    assert "could not write facts.md" in out
    assert not list((home / "locks" / "export-tmp").iterdir())


def test_a_quiet_export_after_a_successful_run(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    err = io.StringIO()
    conn = connect(home / "memory.db")
    try:
        _export_after(conn, home, FixedClock(NOW), UTC, Config(), None, err)
    finally:
        conn.close()
    assert err.getvalue() == ""
    assert (home / "export" / "facts.md").is_file()


@needs_git
def test_git_never_reaches_a_repository_around_the_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2, A6.5: with a broken `.git` in the data dir, `git -C home` found the enclosing
    repository: the export committed into it, and a forget's history reset would wipe it."""
    empty = tmp_path / "gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    outer = tmp_path / "outer"
    outer.mkdir()
    assert GIT is not None
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "outer"]):
        subprocess.run(
            [GIT, "-C", str(outer), "-c", "user.name=x", "-c", "user.email=x@x", *args],
            check=True,
            capture_output=True,
        )
    home = outer / "memory"
    assert cli(home, "init", git=None)[0] == 0
    (home / ".git").mkdir()  # broken: an empty folder
    add_fact(home, "uses uv daily")
    cli(home, "export")
    log = subprocess.run(
        [GIT, "-C", str(outer), "rev-list", "--count", "HEAD"], capture_output=True, text=True
    )
    assert log.stdout.strip() == "1"  # nothing was committed into the outer repository
    from memjoin.adapters.cli import exporting

    status, _ = exporting.reset_history(home, FixedClock(NOW), UTC, GIT)
    assert status in ("failed", "skipped", "no-repo")
    log = subprocess.run(
        [GIT, "-C", str(outer), "rev-list", "--count", "HEAD"], capture_output=True, text=True
    )
    assert log.stdout.strip() == "1"


@needs_git
def test_a_stray_git_common_dir_cant_send_the_export_elsewhere(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert GIT is not None
    outer = tmp_path / "outer"
    subprocess.run([GIT, "init", "-q", str(outer)], check=True, capture_output=True)
    monkeypatch.setenv("GIT_COMMON_DIR", str(outer / ".git"))
    add_fact(home, "uses uv daily")
    assert cli(home, "export")[0] == 0
    monkeypatch.delenv("GIT_COMMON_DIR")
    refs = subprocess.run(
        [GIT, "-C", str(outer), "for-each-ref"], capture_output=True, text=True
    ).stdout
    assert refs == ""  # nothing landed in the other repository
    assert commits(home) == 1


# --- a record that becomes sensitive (wave 2, A1.8; owner, 2026-11-12) ---


def mem_of(home: Path) -> Memory:
    return Memory(connect(home / "memory.db"), FixedClock(NOW), UTC)


def fact_id(home: Path, text: str, **kw: object) -> int:
    mem = mem_of(home)
    return mem.add_fact(
        text,
        Category.TOOLING,
        provenance=Provenance(Source.STATED),
        confidence=0.9,
        **kw,  # type: ignore[arg-type]
    ).fact.id


@needs_git
def test_a_record_made_sensitive_resets_the_history(home: Path) -> None:
    f = fact_id(home, "uses walrus tools")
    cli(home, "export")
    assert "walrus" in git(home, "log", "-p", "--all")
    mem_of(home).correct_fact(
        f, provenance=Provenance(Source.STATED), reason="private", sensitive=True
    )
    code, out, _ = cli(home, "export")
    assert code == 0
    assert "history reset" in out
    assert commits(home) == 1
    assert "walrus" not in git(home, "log", "-p", "--all")
    assert "walrus" in (home / "export" / "sensitive.md").read_text(encoding="utf-8")
    assert "export/sensitive.md" not in git(home, "ls-files").split()
    cli(home, "export")  # again: nothing more to hide, a normal export
    assert commits(home) == 1


@needs_git
def test_a_new_record_already_sensitive_resets_nothing(home: Path) -> None:
    fact_id(home, "uses uv daily")
    cli(home, "export")
    fact_id(home, "uses walrus tools", sensitive=True)
    fact_id(home, "uses ruff")
    out = cli(home, "export")[1]
    assert "history reset" not in out
    assert commits(home) == 2


@needs_git
def test_a_record_moved_into_a_sensitive_episode_resets_the_history(home: Path) -> None:
    mem = mem_of(home)
    clinic = mem.add_episode(
        EpisodeKind.PROJECT, "clinic", provenance=Provenance(Source.STATED), sensitive=True
    ).id
    f = fact_id(home, "uses walrus tools")
    cli(home, "export")
    mem_of(home).correct_fact(
        f, provenance=Provenance(Source.STATED), reason="move", episode_id=clinic
    )
    assert "history reset" in cli(home, "export")[1]
    assert "walrus" not in git(home, "log", "-p", "--all")


@needs_git
def test_a_project_made_sensitive_resets_the_history(home: Path) -> None:
    mem = mem_of(home)
    e = mem.add_episode(EpisodeKind.PROJECT, "walrus-app", provenance=Provenance(Source.STATED)).id
    cli(home, "export")
    mem_of(home).correct_episode(
        e, provenance=Provenance(Source.STATED), reason="private", sensitive=True
    )
    assert "history reset" in cli(home, "export")[1]
    assert "walrus" not in git(home, "log", "-p", "--all")


@needs_git
def test_a_mention_inside_a_line_is_no_trigger(home: Path) -> None:
    mem = mem_of(home)
    e = mem.add_episode(
        EpisodeKind.PROJECT, "clinic", provenance=Provenance(Source.STATED), sensitive=True
    ).id
    fact_id(home, f"see e{e} for the setup")  # a public line that names the id only in text
    cli(home, "export")
    fact_id(home, "uses ruff")
    assert "history reset" not in cli(home, "export")[1]


@needs_git
def test_a_reset_that_git_refuses_is_reported_and_commits_nothing(home: Path) -> None:
    f = fact_id(home, "uses walrus tools")
    cli(home, "export")
    mem_of(home).correct_fact(
        f, provenance=Provenance(Source.STATED), reason="private", sensitive=True
    )
    kept = (home / ".gitignore").read_text(encoding="utf-8")
    (home / ".gitignore").write_text("/*\n!/export/\n!/.gitignore\n", encoding="utf-8")
    out = cli(home, "export")[1]
    assert "skipped" in out
    assert "export/sensitive.md" not in git(home, "ls-files").split()
    # fixed: the next export still sees the text in the last commit, and resets
    (home / ".gitignore").write_text(kept, encoding="utf-8")
    assert "history reset" in cli(home, "export")[1]
    assert "walrus" not in git(home, "log", "-p", "--all")


def test_without_a_repository_a_sensitive_change_still_writes(tmp_path: Path) -> None:
    home = tmp_path / "memory"
    cli(home, "init", git=None)
    f = fact_id(home, "uses walrus tools")
    cli(home, "export", git=None)
    mem_of(home).correct_fact(
        f, provenance=Provenance(Source.STATED), reason="private", sensitive=True
    )
    code, out, _ = cli(home, "export", git=None)
    assert code == 0
    assert "history reset" not in out
    assert "walrus" in (home / "export" / "sensitive.md").read_text(encoding="utf-8")
