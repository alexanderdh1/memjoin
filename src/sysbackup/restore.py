"""`sysbackup restore` and `sysbackup forget-history`.

**restore** is a thin wrapper around `restic restore latest:<set> --tag <set>`, which puts the
set's files straight into the target (each snapshot's tree is `<set>/`). It never writes into
a folder that holds anything, nor inside a folder that is backed up (the copy would go into
that set's next backup). By default it takes the newest snapshot of the set from any device,
since a restore usually happens on a new machine; `--host` and `--snapshot` narrow it.

**forget-history** is what follows a hard delete such as `memjoin forget`: the set's history
still holds what was deleted. It takes a fresh backup of the set first, then deletes every
older snapshot of the set, from every device, by id, and prunes with `--max-unused 0` so their
data really leaves the repository. A failed fresh backup deletes nothing, so a set is never
left with no backup. A set no longer in the list gets no fresh backup; its snapshots just go.
"""

import json
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from sysbackup.config import Config, valid_name
from sysbackup.lock import Busy, run_lock
from sysbackup.paths import Home
from sysbackup.restic import Done, Restic, error_word
from sysbackup.run import log_line, run_locked
from sysbackup.status import StatusError, iso, read_status, write_status

_TIMEOUT = 6 * 3600.0
_CHUNK = 50  # snapshot ids per `forget` call


def restore(
    name: str,
    target: Path,
    restic: Restic,
    *,
    host: str | None,
    snapshot: str | None,
    guarded: tuple[Path, ...],
    out: IO[str],
    err: IO[str],
) -> int:
    """`guarded`: the listed sets' folders, which the target may not be inside."""
    if not valid_name(name) or (host is not None and not valid_name(host)):
        err.write(f"sysbackup: not a set name: {name!r}\n")
        return 2
    if snapshot is not None and not snapshot.isalnum():
        err.write(f"sysbackup: not a snapshot id: {snapshot!r}\n")
        return 2
    target = target.absolute()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        err.write(f"sysbackup: {target} must be a new or empty folder; nothing was restored\n")
        return 2
    real = target.resolve()  # a link into a backed-up folder counts as inside it
    for folder in guarded:
        if target.is_relative_to(folder) or real.is_relative_to(folder.resolve()):
            err.write(f"sysbackup: {target} is inside {folder}, which is backed up\n")
            return 2
    args = ["restore", f"{snapshot or 'latest'}:{name}", "--tag", name]
    if host is not None:
        args += ["--host", host]
    done = restic(*args, "--target", str(target), timeout=_TIMEOUT)
    if done.code != 0:
        err.write(f"sysbackup: {_reason(done)}\n")
        return 1
    out.write(
        f"{name} restored into {target}.\n"
        "Next: stop the program that uses the folder (close Claude Code), move the restored "
        "folder into place, and run the project's own check (memjoin doctor, or "
        "PRAGMA integrity_check on another project's database).\n"
    )
    return 0


def forget_history(
    name: str,
    config: Config,
    home: Home,
    restic: Restic,
    *,
    now: Callable[[], datetime],
    confirm: Callable[[str], bool] | None,
    out: IO[str],
    err: IO[str],
) -> int:
    """`confirm` None means the user already said yes (`--yes`)."""
    if not valid_name(name):
        err.write(f"sysbackup: not a set name: {name!r}\n")
        return 2
    try:
        with run_lock(home.lock):
            return _Forget(name, config, home, restic, now, out, err).go(confirm)
    except Busy as exc:
        err.write(f"sysbackup: {exc}\n")
        return 1


class _Forget:
    def __init__(
        self,
        name: str,
        config: Config,
        home: Home,
        restic: Restic,
        now: Callable[[], datetime],
        out: IO[str],
        err: IO[str],
    ) -> None:
        self.name, self.config, self.home, self.restic = name, config, home, restic
        self.now, self.out, self.err = now, out, err

    def go(self, confirm: Callable[[str], bool] | None) -> int:
        old = self._snapshots()
        if old is None:
            return 1
        listed_set = next((s for s in self.config.sets if s.name == self.name), None)
        # A listed set whose folder is gone (a deleted project) is forgotten like an unlisted
        # one: there is nothing to back up fresh.
        fresh = listed_set is not None and listed_set.path.is_dir()
        if listed_set is None and not old:
            self.err.write(f"sysbackup: no set and no snapshots named {self.name!r}\n")
            return 2  # a typo must not prune the whole repository
        if confirm is not None and not confirm(self._question(old, fresh)):
            self.out.write("nothing was deleted\n")
            return 1
        if fresh:
            report = run_locked(
                self.config, self.home, self.restic, now=self.now, only=(self.name,)
            )
            result = report.sets[0].result
            if result != "ok":
                return self._fail(
                    f"the fresh backup failed ({result}), so nothing was deleted; fix that and "
                    "run sysbackup forget-history again",
                    result,
                )
            still = self._snapshots()
            if still is None:
                return 1
            present = {s["id"] for s in still}
            old = [s for s in old if s["id"] in present]  # the keep rule may have taken some
        ids = [s["id"] for s in old]
        for start in range(0, len(ids), _CHUNK):  # a long history stays under argv limits
            done = self.restic(
                "forget", *ids[start : start + _CHUNK], "--retry-lock", "2m", timeout=_TIMEOUT
            )
            if done.code != 0:
                return self._fail(
                    f"{_reason(done)}; the old snapshots are still there, run sysbackup "
                    "forget-history again",
                    error_word(done.code),
                )
        done = self.restic("prune", "--max-unused", "0", "--retry-lock", "30m", timeout=_TIMEOUT)
        if done.code != 0:
            return self._fail(
                f"{_reason(done)}; the old snapshots are forgotten but their data is not pruned "
                "yet: run sysbackup forget-history again",
                error_word(done.code),
            )
        if not fresh:
            self._clear_status()
        log_line(self.home, iso(self.now()), self.name, "history-forgotten", 0)
        self.out.write(self._summary(old, fresh, listed_set is not None))
        return 0

    def _snapshots(self) -> list[dict[str, Any]] | None:
        done = self.restic("snapshots", "--tag", self.name, "--json", timeout=_TIMEOUT)
        if done.code != 0:
            self.err.write(f"sysbackup: {_reason(done)}\n")
            return None
        try:
            found = json.loads(done.stdout) or []
            return [s for s in found if isinstance(s, dict) and isinstance(s.get("id"), str)]
        except ValueError, TypeError:
            self.err.write("sysbackup: restic's snapshot list can't be read\n")
            return None

    def _question(self, old: Sequence[dict[str, Any]], fresh: bool) -> str:
        then = "after a fresh backup, " if fresh else "with no fresh backup, "
        slow = "Pruning repacks the repository and can take a while over the network. "
        if not old:
            return f"{self.name} has no snapshot yet. {slow}Take a fresh backup and prune? [y/N] "
        days = sorted(str(s.get("time", ""))[:10] for s in old)
        hosts = ", ".join(sorted({str(s.get("hostname", "?")) for s in old}))
        return (
            f"Delete all {len(old)} snapshots of {self.name} ({days[0]} to {days[-1]}, from "
            f"{hosts}) from the repository, {then}for good? {slow}[y/N] "
        )

    def _summary(self, old: Sequence[dict[str, Any]], fresh: bool, listed: bool) -> str:
        if fresh:
            done = "fresh backup ok"
        elif listed:
            done = "its folder is missing: no fresh backup (take it out of config.toml)"
        else:
            done = "not in the list: no fresh backup"
        if old:
            line = f"{self.name}: {len(old)} old snapshots deleted and pruned; {done}\n"
        else:
            line = f"{self.name}: no old snapshot to delete; {done}\n"
        others = sorted({str(s.get("hostname")) for s in old} - {self.config.host})
        if others:
            line += (
                f"note: snapshots from {', '.join(others)} were deleted too; a device that "
                "still holds the data will back it up again, so delete it there first\n"
            )
        if self.config.repository.startswith("rclone:"):
            line += (
                "note: a cloud remote may keep deleted files: on Backblaze B2 the rclone "
                "remote needs hard_delete = true\n"
            )
        return line

    def _clear_status(self) -> None:
        """No snapshot of the set is left, so the status mustn't say it was backed up."""
        try:
            status = read_status(self.home.status)
        except StatusError:
            return
        entry = status["sets"].get(self.name)
        if entry is None:
            return
        entry["last_backup"] = entry["last_success"] = None
        status["written"] = iso(self.now())
        try:
            write_status(self.home.status, status)
        except OSError:
            log_line(self.home, iso(self.now()), "-", "status-unwritable", None)

    def _fail(self, message: str, word: str) -> int:
        log_line(self.home, iso(self.now()), self.name, f"forget-history-{word}", None)
        self.err.write(f"sysbackup: {message}\n")
        return 1


def _reason(done: Done) -> str:
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    reason = f": {lines[-1].strip()[:200]}" if lines else ""
    return f"restic failed ({error_word(done.code)}){reason}"
