"""The files in the sysbackup folder (`~/.sysbackup/`, override `SYSBACKUP_HOME`)."""

from dataclasses import dataclass
from pathlib import Path

STATUS_NAME = "status.json"  # a contract: memjoin's card reads this file (plan slice 6)


@dataclass(frozen=True)
class Home:
    root: Path

    @property
    def config(self) -> Path:
        return self.root / "config.toml"

    @property
    def password(self) -> Path:
        """restic's password; user-only, never in a data dir or the repo."""
        return self.root / "password"

    @property
    def staging(self) -> Path:
        """`staging/<set>/`: each set's consistent copy, made fresh before each run."""
        return self.root / "staging"

    @property
    def status(self) -> Path:
        return self.root / STATUS_NAME

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def lock(self) -> Path:
        """Held by the OS for a whole run (one run at a time)."""
        return self.root / "run.lock"

    @property
    def throwaway(self) -> Path:
        """The first, temporary password while `init` sets up the neutral key."""
        return self.root / "password.init"
