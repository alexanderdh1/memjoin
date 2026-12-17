"""`sysbackup run`: stage, back up and keep each set, then the weekly maintenance.

Each set runs on its own, so one set's failure costs only that set. Per set: the consistent
copy into `staging/<set>/`; `restic backup <set>` from inside `staging/`, so the snapshot's
tree is `<set>/` wherever `staging/` sits (probed: `restore latest:<set>` then gives the files
straight back); the copy is removed once restic has it; then the keep rule, per set by tag and
grouped by host and tags, so no set's rule touches another's snapshots or another device's.
`status.json` is written after each set, so a killed run keeps what it did.

The weekly maintenance (`prune`, then `check` of one twelfth of the data, the next twelfth
after each good check, so 12 checks read it all) runs only on a full run, since `prune` locks
the whole repository. A failed
maintenance makes the run not ok and is tried again the next day. A `prune` that worked
before a failed `check` runs again too (one stamp; cheap at this size).
"""

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sysbackup.config import BackupSet, Config
from sysbackup.lock import run_lock
from sysbackup.paths import Home
from sysbackup.restic import Restic, error_word
from sysbackup.stage import remove_tree, stage
from sysbackup.status import StatusError, empty, iso, parse_instant, read_status, write_status

LOG_NAME = "sysbackup.log"
MAINTENANCE_EVERY = timedelta(days=6)  # a daily run a little early still counts the week
_BACKUP_TIMEOUT = 6 * 3600.0  # a first upload over a slow line
_ENTRY_KEYS = ("last_run", "result", "last_backup", "last_success")


class UnknownSet(ValueError):
    pass


@dataclass(frozen=True)
class SetOutcome:
    name: str
    result: str  # ok, missing, or an error word


@dataclass(frozen=True)
class RunReport:
    sets: tuple[SetOutcome, ...]
    maintenance: str | None  # None: it wasn't due (or not a full run)

    def ok(self) -> bool:
        return all(s.result in ("ok", "missing") for s in self.sets) and self.maintenance in (
            None,
            "ok",
        )


def run_sets(
    config: Config,
    home: Home,
    restic: Restic | None,
    *,
    now: Callable[[], datetime],
    only: Sequence[str] = (),
) -> RunReport:
    """Run the sets named in `only` (all when empty); `restic` None means it wasn't found.
    Raises UnknownSet for a name that isn't in the config and `Busy` while another run holds
    the lock, both before anything is written."""
    names = [s.name for s in config.sets]
    for name in only:
        if name not in names:
            raise UnknownSet(f"no set named {name!r} in config.toml")
    with run_lock(home.lock):
        return run_locked(config, home, restic, now=now, only=only)


def run_locked(
    config: Config,
    home: Home,
    restic: Restic | None,
    *,
    now: Callable[[], datetime],
    only: Sequence[str] = (),
) -> RunReport:
    """`run_sets` for a caller that already holds the run lock (forget-history), with names
    already checked."""
    selected = [s for s in config.sets if not only or s.name in only]
    return _Run(config, home, restic, now).go(selected, maintain=not only)


def log_line(home: Home, stamp: str, name: str, result: str, code: int | None) -> None:
    """One line in `logs/sysbackup.log`: instant, set, result, restic's exit code (`-` when
    restic didn't run). Never a file name or restic's output."""
    home.logs.mkdir(parents=True, exist_ok=True)
    with (home.logs / LOG_NAME).open("a", encoding="utf-8", newline="\n") as file:
        file.write(f"{stamp} {name} {result} {'-' if code is None else code}\n")


class _Run:
    def __init__(
        self, config: Config, home: Home, restic: Restic | None, now: Callable[[], datetime]
    ) -> None:
        self.config, self.home, self.restic, self.now = config, home, restic, now
        try:
            self.status = read_status(home.status)
        except StatusError:
            self.status = empty()
            self._log("-", "status-unreadable", None)
        listed = {s.name for s in config.sets}
        for name, entry in self.status["sets"].items():
            entry["configured"] = name in listed
        for backup_set in config.sets:
            self.status["sets"].setdefault(
                backup_set.name, {"configured": True, **dict.fromkeys(_ENTRY_KEYS)}
            )

    def go(self, selected: Sequence[BackupSet], *, maintain: bool) -> RunReport:
        outcomes = []
        for backup_set in selected:
            stamp = iso(self.now())
            entry = self.status["sets"][backup_set.name]
            result, code = self._one(backup_set, entry, stamp)
            entry["last_run"], entry["result"] = stamp, result
            self._log(backup_set.name, result, code, stamp)
            self._save(stamp)
            outcomes.append(SetOutcome(backup_set.name, result))
        maintenance = None
        if maintain and self.restic is not None and self._maintenance_due():
            maintenance = self._maintain()
        return RunReport(tuple(outcomes), maintenance)

    def _one(
        self, backup_set: BackupSet, entry: dict[str, Any], stamp: str
    ) -> tuple[str, int | None]:
        if self.restic is None:
            return "restic-missing", None
        staged = stage(backup_set, self.home.staging)
        if staged.status != "ok":
            return staged.status if staged.error is None else staged.error, None
        name, host = backup_set.name, self.config.host
        try:
            done = self.restic(
                "backup", name, "--tag", name, "--host", host, "--retry-lock", "2m", "--json",
                "--quiet", cwd=self.home.staging, timeout=_BACKUP_TIMEOUT,
            )  # fmt: skip
        finally:
            with contextlib.suppress(OSError):
                remove_tree(self.home.staging / name)
        if done.code != 0:
            return error_word(done.code), done.code
        entry["last_backup"] = stamp
        keep = self.config.keep
        done = self.restic(
            "forget", "--tag", name, "--host", host, "--group-by", "host,tags",
            "--keep-daily", str(keep.daily), "--keep-weekly", str(keep.weekly),
            "--keep-monthly", str(keep.monthly), "--retry-lock", "2m",
        )  # fmt: skip
        if done.code != 0:
            return error_word(done.code), done.code
        entry["last_success"] = stamp
        return "ok", 0

    def _maintenance_due(self) -> bool:
        when = parse_instant((self.status.get("maintenance") or {}).get("last_success"))
        return when is None or self.now() - when >= MAINTENANCE_EVERY

    def _maintain(self) -> str:
        assert self.restic is not None
        stamp = iso(self.now())
        entry = self.status.get("maintenance") or {"last_success": None}
        last = entry.get("subset")
        twelfth = last % 12 + 1 if isinstance(last, int) and 1 <= last <= 12 else 1
        done = self.restic("prune", "--retry-lock", "30m", timeout=_BACKUP_TIMEOUT)
        if done.code == 0:
            done = self.restic(
                "check", "--read-data-subset", f"{twelfth}/12", "--retry-lock", "30m",
                timeout=_BACKUP_TIMEOUT,
            )  # fmt: skip
        result = "ok" if done.code == 0 else error_word(done.code)
        entry.update(last_run=stamp, result=result)
        if result == "ok":
            entry["last_success"] = stamp
            entry["subset"] = twelfth  # the next check reads the next twelfth
        self.status["maintenance"] = entry
        self._log("maintenance", result, done.code, stamp)
        self._save(stamp)
        return result

    def _save(self, stamp: str) -> None:
        """A status that can't be written is logged; the backups go on."""
        self.status["written"] = stamp
        try:
            write_status(self.home.status, self.status)
        except OSError:
            self._log("-", "status-unwritable", None, stamp)

    def _log(self, name: str, result: str, code: int | None, stamp: str | None = None) -> None:
        log_line(self.home, stamp or iso(self.now()), name, result, code)
