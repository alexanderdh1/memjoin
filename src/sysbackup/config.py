"""The list of backup sets: `config.toml` in the sysbackup folder.

```toml
repository = "rclone:b2:BUCKET/sysbackup"
host = "sysbackup"                # optional; restic's host name, neutral, one per device
keep = { daily = 7, weekly = 4, monthly = 6 }   # optional; a missing key keeps its default

[[set]]
name = "memjoin"                  # [a-z0-9-], 1-32 characters: the restic tag
path = "~/.personal-memory"       # absolute, or under ~ (the user's home)
exclude = ["transcripts"]         # optional; top-level names inside the folder
```

A bad file is refused as a whole with one message, never half-used. Unknown keys are refused
too, so a typo (`exlude`) can't silently drop an exclude. Paths are compared after `normpath`
and `normcase` (no `resolve()`: a folder may not exist yet, and symlinks are not followed).
"""

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, TypeGuard

from sysbackup.paths import Home

# A name never starts with `-`, so it can't read as a flag where restic sees it.
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}", re.ASCII)


def valid_name(name: object) -> TypeGuard[str]:
    """A set or host name: 1-32 of a-z, 0-9 and -, not starting with -."""
    return isinstance(name, str) and _NAME.fullmatch(name) is not None


_TOP_KEYS = frozenset({"repository", "host", "keep", "set"})
DEFAULT_HOST = "sysbackup"
_SET_KEYS = frozenset({"name", "path", "exclude"})
_KEEP_KEYS = ("daily", "weekly", "monthly")


class ConfigError(Exception):
    """A config that can't be used; the message names the file and the place."""


@dataclass(frozen=True)
class Keep:
    daily: int
    weekly: int
    monthly: int


@dataclass(frozen=True)
class BackupSet:
    name: str
    path: Path  # expanded and normalised
    exclude: tuple[str, ...]


@dataclass(frozen=True)
class Config:
    repository: str
    keep: Keep
    sets: tuple[BackupSet, ...]
    host: str = DEFAULT_HOST  # restic's host: neutral, one per device


DEFAULT_KEEP = Keep(7, 4, 6)


def default_home(env: Mapping[str, str], user_home: Path) -> Path:
    """`SYSBACKUP_HOME` (a leading `~` is `user_home`), else `user_home/.sysbackup`. A relative
    value is refused: the daily task runs from another working folder."""
    value = env.get("SYSBACKUP_HOME")
    if not value:
        return user_home / ".sysbackup"
    path = _absolute(value, user_home)
    if path is None:
        raise ConfigError(f"SYSBACKUP_HOME must be an absolute path or start with ~/: {value!r}")
    return path


def load(home: Path, *, user_home: Path) -> Config:
    """`home/config.toml`, parsed; every error names the file."""
    path = Home(home).config
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise ConfigError(f"no config at {path}; run `sysbackup init`") from None
    except OSError as exc:
        raise ConfigError(f"{path}: can't be read ({type(exc).__name__})") from None
    try:
        text = raw.decode("utf-8-sig")  # Notepad may write a byte order mark
    except UnicodeDecodeError:
        raise ConfigError(f"{path}: not UTF-8") from None
    return parse(text, user_home=user_home, home=home, source=str(path))


def parse(text: str, *, user_home: Path, home: Path, source: str = "config.toml") -> Config:
    try:
        return _parse(text, user_home, home)
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from None


def _parse(text: str, user_home: Path, home: Path) -> Config:
    if not home.is_absolute():
        raise ConfigError(f"the sysbackup folder must be an absolute path: {home}")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"not valid TOML: {exc}") from None
    _no_unknown(data, _TOP_KEYS, "")
    repository = data.get("repository")
    if not isinstance(repository, str) or not repository.strip():
        raise ConfigError("repository: a non-empty string is required")
    repository = repository.strip()
    host = data.get("host", DEFAULT_HOST)
    if not valid_name(host):
        raise ConfigError("host must be 1-32 of a-z, 0-9 and -, not starting with -")
    keep = _keep(data.get("keep", {}))
    blocks = data.get("set")
    if blocks is None or blocks == []:
        raise ConfigError("no [[set]] blocks: list at least one folder")
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise ConfigError("set: write each folder as a [[set]] block")
    sets: list[BackupSet] = []
    for number, block in enumerate(blocks, start=1):
        backup_set = _set(block, number, user_home, home)
        for earlier in sets:
            if earlier.name == backup_set.name:
                raise ConfigError(f"set {number}: the name {backup_set.name!r} is used twice")
            if _overlaps(earlier.path, backup_set.path):
                raise ConfigError(
                    f"set {number} ({backup_set.name}): the same folder as set "
                    f"{earlier.name!r}, or one inside the other"
                )
        sets.append(backup_set)
    return Config(repository, keep, tuple(sets), host)


def _keep(value: object) -> Keep:
    if not isinstance(value, dict):
        raise ConfigError("keep: a table like { daily = 7, weekly = 4, monthly = 6 }")
    _no_unknown(value, frozenset(_KEEP_KEYS), "keep.")
    numbers = []
    for key in _KEEP_KEYS:
        number = value.get(key, getattr(DEFAULT_KEEP, key))
        if type(number) is not int or number < 0:  # bool is an int subclass
            raise ConfigError(f"keep.{key}: a whole number, 0 or more")
        numbers.append(number)
    if not any(numbers):
        raise ConfigError("keep: all three are 0, which keeps nothing")
    return Keep(*numbers)


def _set(block: dict[str, Any], number: int, user_home: Path, home: Path) -> BackupSet:
    name = block.get("name")
    if not valid_name(name):
        raise ConfigError(f"set {number}: name must be 1-32 of a-z, 0-9 and -, not starting with -")
    where = f"set {number} ({name})"
    _no_unknown(block, _SET_KEYS, f"{where}: ")
    raw = block.get("path")
    path = _absolute(raw, user_home) if isinstance(raw, str) else None
    if path is None:
        raise ConfigError(f"{where}: path must be an absolute folder or start with ~/")
    if _overlaps(path, home):
        raise ConfigError(f"{where}: path overlaps the sysbackup folder {home}")
    return BackupSet(name, path, _exclude(block.get("exclude", []), where))


def _exclude(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"{where}: exclude must be a list of names")
    names: list[str] = []
    for item in value:
        if (
            not isinstance(item, str)
            or item in ("", ".", "..")
            or "/" in item
            or "\\" in item
            or item in names
        ):
            raise ConfigError(
                f"{where}: exclude holds {item!r}; each entry is one top-level name, once"
            )
        names.append(item)
    return tuple(names)


def _no_unknown(table: dict[str, Any], known: frozenset[str], prefix: str) -> None:
    unknown = sorted(set(table) - known)
    if unknown:
        raise ConfigError(f"{prefix}{unknown[0]}: unknown key")


def _absolute(text: str, user_home: Path) -> Path | None:
    """`text` with a leading `~` or `~/` as `user_home`, normalised; None unless absolute."""
    if text == "~" or text.startswith("~/") or (os.sep == "\\" and text.startswith("~\\")):
        text = str(user_home) + text[1:]
    elif text.startswith("~"):
        return None  # another user's home
    if not text:
        return None
    path = Path(os.path.normpath(text))
    return path if path.is_absolute() else None


def _key(path: Path) -> PurePath:
    return PurePath(os.path.normcase(os.path.normpath(path)))


def _overlaps(path: Path, home: Path) -> bool:
    a, b = _key(path), _key(home)
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)
