"""`sysbackup init`: the folder, the password, the list and the repository. Idempotent.

The password is made here (random, 43 characters) and never printed: the owner copies it from
the file into the password manager and onto paper. A password is written only once restic has
said no repository exists at the address, so an existing repository never gets a wrong file.

restic's key file names a host and a user in clear text, so the repository gets a key with a
neutral name only. restic won't remove the key it opened the repository with (probed
2026-11-28), so the repository is made under a throwaway password (`password.init`), the
neutral key gets the real one, and the throwaway's key is removed, found by opening with the
throwaway itself, so no other key (a recovery key the owner added) is ever touched. A failed
step keeps `password.init`, and the next `init` goes on from there.
"""

import json
import os
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import IO

from sysbackup.config import Config, ConfigError, load, parse
from sysbackup.paths import Home
from sysbackup.restic import Done, Restic, error_word

TEMPLATE = """\
# sysbackup: the folders to back up, one [[set]] each. A folder that doesn't exist is skipped.
repository = {repository}
host = "sysbackup"
keep = {{ daily = 7, weekly = 4, monthly = 6 }}

[[set]]
name = "memjoin"
path = "~/.personal-memory"
exclude = ["transcripts", "backups"]

[[set]]
name = "tasks"
path = "~/.personal-tasks"
exclude = ["backups"]

[[set]]
name = "assistant"
path = "~/.personal-assistant"
"""


class _Stop(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def init(
    home: Home,
    repository: str | None,
    restic_for: Callable[[str], Restic],
    *,
    user_home: Path,
    out: IO[str],
    err: IO[str],
) -> int:
    """`repository` is needed only when there is no `config.toml` yet."""
    try:
        _Init(home, restic_for, user_home, out).go(repository)
    except _Stop as stop:
        err.write(f"sysbackup init: {stop.message}\n")
        return stop.code
    return 0


class _Init:
    def __init__(
        self, home: Home, restic_for: Callable[[str], Restic], user_home: Path, out: IO[str]
    ) -> None:
        self.home, self.restic_for, self.user_home, self.out = home, restic_for, user_home, out
        self.pending: str | None = None  # a new config.toml, not yet written

    def go(self, repository: str | None) -> None:
        self.home.root.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            self.home.root.chmod(0o700)
        self.home.logs.mkdir(exist_ok=True)
        config = self._config(repository)
        restic, host = self.restic_for(config.repository), config.host
        if self.home.password.exists():
            if not self.home.password.read_text(encoding="utf-8").strip():
                raise _Stop(1, f"the password file {self.home.password} is empty")
            fresh = self._with_password(restic, host)
        else:
            fresh = self._without_password(restic, host)
        self._report(config, fresh)

    def _config(self, repository: str | None) -> Config:
        if self.home.config.exists():
            try:
                config = load(self.home.root, user_home=self.user_home)
            except ConfigError as exc:
                raise _Stop(2, str(exc)) from None
            if repository is not None and repository != config.repository:
                raise _Stop(
                    2,
                    f"config.toml names the repository {config.repository}; edit it there to "
                    "use another one",
                )
            return config
        if not repository:
            raise _Stop(2, "the first init needs --repository (e.g. rclone:b2:BUCKET/sysbackup)")
        # Written only once a repository may exist there (`_bind`), so a mistyped address
        # that fails at once never sticks.
        self.pending = TEMPLATE.format(repository=json.dumps(repository))
        try:
            return parse(self.pending, user_home=self.user_home, home=self.home.root)
        except ConfigError as exc:
            raise _Stop(2, str(exc)) from None

    def _bind(self) -> None:
        if self.pending is not None and not self.home.config.exists():
            self.home.config.write_bytes(self.pending.encode("utf-8"))
        self.pending = None

    def _with_password(self, restic: Restic, host: str) -> bool:
        done = restic("cat", "config")
        if done.code == 0:
            self._bind()
            if self.home.throwaway.exists():
                self._remove_throwaway_key(restic, opened=True)
            return False
        if done.code == 10:
            self._new_repository(restic, host)
            return True
        if done.code == 12:
            throwaway = self.home.throwaway
            if throwaway.exists() and restic("cat", "config", password_file=throwaway).code == 0:
                self._bind()
                self._add_neutral_key(restic, host)
                self._remove_throwaway_key(restic, opened=False)
                return True
            raise _Stop(1, f"the password in {self.home.password} doesn't open {restic.repository}")
        raise _failed(done)

    def _without_password(self, restic: Restic, host: str) -> bool:
        candidate = self.home.root / "password.new"
        candidate.unlink(missing_ok=True)
        _write_secret(candidate, secrets.token_urlsafe(32))
        done = restic("cat", "config", password_file=candidate)
        if done.code != 10:
            candidate.unlink()
            if done.code in (0, 12):
                raise _Stop(
                    1,
                    f"a repository already exists at {restic.repository}; put its password "
                    f"in {self.home.password} and run sysbackup init again",
                )
            raise _failed(done)
        candidate.replace(self.home.password)
        self._new_repository(restic, host)
        return True

    def _new_repository(self, restic: Restic, host: str) -> None:
        """A throwaway left by an earlier try is used again: restic may have made the
        repository before failing (a timeout), and then only that password opens it."""
        throwaway = self.home.throwaway
        if not throwaway.exists():
            _write_secret(throwaway, secrets.token_urlsafe(32))
        self._bind()
        done = restic("init", password_file=throwaway)
        if done.code != 0:
            raise self._unfinished(done)
        self._add_neutral_key(restic, host)
        self._remove_throwaway_key(restic, opened=False)

    def _add_neutral_key(self, restic: Restic, host: str) -> None:
        done = restic(
            "key", "add", "--host", host, "--user", host,
            "--new-password-file", str(self.home.password),
            password_file=self.home.throwaway,
        )  # fmt: skip
        if done.code != 0:
            raise self._unfinished(done)

    def _remove_throwaway_key(self, restic: Restic, *, opened: bool) -> None:
        """`opened`: the real password is already known to open the repository."""
        if not opened:
            done = restic("cat", "config")
            if done.code != 0:
                raise self._unfinished(done)
        listing = restic("key", "list", "--json", password_file=self.home.throwaway)
        if listing.code == 12:  # the throwaway's key is gone already
            self.home.throwaway.unlink()
            return
        if listing.code != 0:
            raise self._unfinished(listing)
        try:
            ids = [k["id"] for k in json.loads(listing.stdout) if k.get("current")]
        except ValueError, TypeError, KeyError:
            ids = []
        if len(ids) != 1 or not isinstance(ids[0], str):
            raise _Stop(1, "can't tell which key is the temporary one; nothing was removed")
        done = restic("key", "remove", ids[0])
        if done.code != 0:
            raise self._unfinished(done)
        self.home.throwaway.unlink()

    def _unfinished(self, done: Done) -> _Stop:
        failed = _failed(done)
        return _Stop(
            1,
            f"{failed.message}. The temporary password stays in {self.home.throwaway}; "
            "run sysbackup init again to finish",
        )

    def _report(self, config: Config, fresh: bool) -> None:
        repo, host = config.repository, config.host
        first = "sysbackup is set up" if fresh else "sysbackup was already set up"
        self.out.write(
            f"{first}: repository {repo}, host {host}.\n"
            f"The restic password is in {self.home.password}. Keep a copy in your password "
            "manager and on paper: without it, no backup can be restored.\n"
            "Next: sysbackup run (the first backup), then sysbackup timer install.\n"
            "To restore one set with restic alone (no sysbackup needed):\n"
            f"  restic -r {repo} snapshots --tag tasks\n"
            f"  restic -r {repo} restore latest:tasks --tag tasks --host {host} "
            "--target <a new empty folder>\n"
        )


def _failed(done: Done) -> _Stop:
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    reason = f": {lines[-1].strip()[:200]}" if lines else ""
    return _Stop(1, f"restic failed ({error_word(done.code)}){reason}")


def _write_secret(path: Path, text: str) -> None:
    """User-only from the start (POSIX); on Windows the user's profile folder already is."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as file:
        file.write(text)
