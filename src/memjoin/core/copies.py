"""This PC's copies of the server's database (plan 0015, question 4): read by the hooks, made by
the sender, never written to.

Each is a file of its own, `copy/copy-<n>.db`, and the highest number is the newest. A hook that
reads one keeps it while the next arrives, so no open file is ever replaced, which Windows may
refuse. A file gets its name only when it is whole. Older ones are deleted after each contact;
one that is open then goes the next time.

Beside each lies `copy-<n>.json`, what the server says of itself (`About`).
"""

import contextlib
import json
import os
import re
import sqlite3
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from memjoin.core.card import MAX_BUDGET, MIN_BUDGET
from memjoin.core.clock import local_zone
from memjoin.core.config import DEFAULT_CARD_TOKENS, Config
from memjoin.core.errors import StorageError

FOLDER = "copy"
_NAME = re.compile(r"copy-([0-9]{1,15})\.(db|json)", re.ASCII)
_OURS = re.compile(r"copy-[0-9]{1,15}\.(?:db|json)(?:\.[0-9]+\.tmp)?", re.ASCII)
_TRIES = 3
_NOTE, _NOTES = 200, 5  # characters, lines


class OtherSchema(StorageError):
    """The copy is of another version than this code reads."""


@dataclass(frozen=True)
class About:
    """What the server says beside its database. `zone`, `card_max_tokens`, `languages` and
    `exclude_known` are its settings, which hold for every PC (`core.config.Config`); only
    these are sent, never the file. `notes`: lines for the card about the server itself."""

    zone: str | None = None
    card_max_tokens: int = DEFAULT_CARD_TOKENS
    languages: tuple[str, ...] = ("en",)
    exclude_known: bool = True
    notes: tuple[str, ...] = ()

    def config(self) -> Config:
        return Config(
            self.zone,
            self.card_max_tokens,
            languages=self.languages,
            exclude_known=self.exclude_known,
        )


def decode_about(data: object) -> About:
    """Raises ValueError. A field from a newer server is ignored, a missing one has its
    default."""
    if not isinstance(data, dict):
        raise ValueError("not an object")
    found = {field.name: data[field.name] for field in fields(About) if field.name in data}
    for name in ("languages", "notes"):
        texts = found.get(name, [])
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise ValueError(f"{name} is no list of texts")
        if name in found:
            found[name] = tuple(" ".join(text.split())[:_NOTE] for text in texts[:_NOTES])
    about = About(**found)
    tokens = about.card_max_tokens
    if not isinstance(tokens, int) or not isinstance(about.exclude_known, bool):
        raise ValueError("a setting has another type")
    if about.zone is not None:
        local_zone(str(about.zone))  # a ValueError: not known on this PC
    return replace(about, card_max_tokens=min(max(tokens, MIN_BUDGET), MAX_BUDGET))


@dataclass(frozen=True)
class Copy:
    number: int
    path: Path

    def about(self) -> About:
        """Nothing when the file is gone or damaged: the next contact writes it again."""
        try:
            text = self.path.with_suffix(".json").read_text(encoding="utf-8")
            return decode_about(json.loads(text))
        except OSError, ValueError:
            return About()


def newest(home: Path) -> Copy | None:
    try:
        names = [path.name for path in (home / FOLDER).iterdir()]
    except FileNotFoundError:
        return None
    found = [int(m[1]) for name in names if (m := _NAME.fullmatch(name)) and m[2] == "db"]
    return Copy(max(found), _path(home, max(found))) if found else None


def newest_number(home: Path) -> int:
    """0: there is none."""
    found = newest(home)
    return 0 if found is None else found.number


def read_copy(home: Path, schema: int) -> tuple[sqlite3.Connection, About] | None:
    """The newest copy, for reading only, and what came with it; None: there is none. Raises
    `OtherSchema` when this code can't read it."""
    for attempt in range(1, _TRIES + 1):
        copy = newest(home)
        if copy is None:
            return None
        try:
            conn = _open(copy.path, schema)
        except sqlite3.OperationalError:
            if attempt == _TRIES or copy.path.exists():
                raise
            continue  # a newer one replaced it between the look and the open
        about = copy.about()
        if attempt == _TRIES or newest_number(home) == copy.number:
            return conn, about
        conn.close()  # a newer one came, and what lay beside this one may be gone
    return None


def _open(path: Path, schema: int) -> sqlite3.Connection:
    # `immutable`: nobody changes this file, so SQLite needs no lock and makes nothing beside it
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, autocommit=True)
    try:
        conn.row_factory = sqlite3.Row
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version != schema:
            raise OtherSchema(f"the copy has version {version}, this code reads {schema}")
        return conn
    except BaseException:
        conn.close()
        raise


def install(home: Path, data: bytes, about: About) -> Copy:
    """Make `data` the newest copy."""
    folder = home / FOLDER
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = _path(home, newest_number(home) + 1)
    _write(path.with_suffix(".json"), json.dumps(asdict(about)).encode())
    _write(path, data)  # last: the name of the `.db` makes it the newest
    return Copy(newest_number(home), path)


def sweep_old(home: Path) -> bool:
    """`clean`; and whether nothing but the newest is left."""
    clean(home)
    keep = newest(home)
    try:
        ours = [path for path in (home / FOLDER).iterdir() if _OURS.fullmatch(path.name)]
    except FileNotFoundError:
        return True
    return all(keep is not None and path.stem == keep.path.stem for path in ours)


def clean(home: Path) -> None:
    """Delete all but the newest. What can't be deleted now is tried again next time."""
    keep = newest(home)
    with contextlib.suppress(FileNotFoundError):
        for path in list((home / FOLDER).iterdir()):
            mine = keep is not None and path.stem == keep.path.stem  # never of a `.tmp`
            if _OURS.fullmatch(path.name) and not mine:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)


def _path(home: Path, number: int) -> Path:
    return home / FOLDER / f"copy-{number}.db"


def _write(path: Path, data: bytes) -> None:
    """Whole or not at all, also when the power goes."""
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        flags = os.O_CREAT | os.O_TRUNC | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        fd = os.open(temp, flags, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
