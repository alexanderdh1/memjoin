"""The numbered copies on a PC: a reader is never disturbed, and old ones go."""

import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from memjoin.core import copies
from memjoin.core.copies import (
    About,
    OtherSchema,
    clean,
    decode_about,
    install,
    newest,
    newest_number,
    read_copy,
)


def database(tmp_path: Path, n: int, version: int = 20) -> bytes:
    path = tmp_path / "made.db"
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path, autocommit=True)) as conn:
        conn.execute("CREATE TABLE t (n INTEGER)")
        conn.execute("INSERT INTO t VALUES (?)", (n,))
        conn.execute(f"PRAGMA user_version = {version}")
    return path.read_bytes()


def value(home: Path) -> int:
    found = read_copy(home, 20)
    assert found is not None
    with closing(found[0]) as conn:
        return int(conn.execute("SELECT n FROM t").fetchone()["n"])


@pytest.fixture(params=["plain", "a b#c%d?e" if sys.platform != "win32" else "a b#c%d"])
def home(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    home = tmp_path / str(request.param)
    home.mkdir()
    return home


def names(home: Path) -> list[str]:
    return sorted(path.name for path in (home / "copy").iterdir())


def test_the_highest_number_is_read(home: Path, tmp_path: Path) -> None:
    assert (newest(home), newest_number(home), read_copy(home, 20)) == (None, 0, None)
    for n in range(1, 12):  # 10 comes after 9
        install(home, database(tmp_path, n), About(notes=(f"note {n}",)))
        assert value(home) == n
    found = newest(home)
    assert found is not None
    assert found.about() == About(notes=("note 11",))
    clean(home)
    assert names(home) == ["copy-11.db", "copy-11.json"]


def test_reading_leaves_nothing_and_cant_write(home: Path, tmp_path: Path) -> None:
    install(home, database(tmp_path, 1), About())
    found = read_copy(home, 20)
    assert found is not None
    with closing(found[0]) as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM t")
    assert names(home) == ["copy-1.db", "copy-1.json"]


def test_an_open_copy_is_not_disturbed(home: Path, tmp_path: Path) -> None:
    install(home, database(tmp_path, 1), About())
    found = read_copy(home, 20)
    assert found is not None
    with closing(found[0]) as conn:
        install(home, database(tmp_path, 2), About())
        clean(home)
        assert conn.execute("SELECT n FROM t").fetchone()[0] == 1
        assert value(home) == 2
    clean(home)  # Windows keeps an open file until now
    assert names(home) == ["copy-2.db", "copy-2.json"]


def test_leftovers_go_and_other_files_stay(home: Path, tmp_path: Path) -> None:
    install(home, database(tmp_path, 1), About())
    folder = home / "copy"
    for name in ("copy-9.db.123.tmp", "copy-1.json.5.tmp", "copy-0.json", "notes.txt", "copy-x.db"):
        (folder / name).write_bytes(b"x")
    assert newest_number(home) == 1  # no temporary file is ever the newest
    clean(home)
    assert names(home) == ["copy-1.db", "copy-1.json", "copy-x.db", "notes.txt"]


def test_a_write_that_fails_leaves_the_old_copy(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(home, database(tmp_path, 1), About())

    def full(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError, match="No space"):
        install(home, database(tmp_path, 2), About())
    assert names(home) == ["copy-1.db", "copy-1.json"]
    assert value(home) == 1


@pytest.mark.parametrize("version", [19, 21])
def test_another_versions_copy_is_not_read(home: Path, tmp_path: Path, version: int) -> None:
    install(home, database(tmp_path, 1, version), About())
    with pytest.raises(OtherSchema):
        read_copy(home, 20)


def test_a_damaged_copy_raises_and_a_replaced_one_doesnt(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(home, database(tmp_path, 1), About())
    looked = newest(home)
    install(home, database(tmp_path, 2), About())
    clean(home)
    answers = [looked]
    real = copies.newest
    with monkeypatch.context() as patch:  # it went between the look and the open
        patch.setattr(copies, "newest", lambda home: answers.pop() if answers else real(home))
        assert value(home) == 2
    (home / "copy" / "copy-3.db").write_bytes(b"not a database at all" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        read_copy(home, 20)


@pytest.mark.parametrize(
    "text", [None, "", "[]", "{", '{"languages": "en"}', '{"zone": "No/Where"}']
)
def test_without_a_good_about_the_defaults_hold(
    home: Path, tmp_path: Path, text: str | None
) -> None:
    copy = install(home, database(tmp_path, 1), About(card_max_tokens=700))
    beside = copy.path.with_suffix(".json")
    if text is None:
        beside.unlink()
    else:
        beside.write_text(text, encoding="utf-8")
    assert copy.about() == About()


def test_what_the_server_says_is_bounded() -> None:
    found = decode_about(
        {
            "zone": "Europe/Copenhagen",
            "card_max_tokens": 10**9,
            "languages": ["en", "da"],
            "exclude_known": False,
            "notes": ["a\nb", "x" * 900, *"cdefg"],
            "from a newer server": 1,
        }
    )
    assert found.zone == "Europe/Copenhagen"
    assert found.languages == ("en", "da")
    assert found.config().card_max_tokens == 1500
    assert not found.config().exclude_known
    assert found.notes[0] == "a b"
    assert [len(note) for note in found.notes] == [3, 200, 1, 1, 1]
    assert decode_about({"card_max_tokens": 1}).card_max_tokens >= 50
    bad: list[object] = [{"card_max_tokens": "9"}, {"exclude_known": 1}, {"notes": [1]}, []]
    for wrong in (*bad, {"zone": 5}):
        with pytest.raises(ValueError, match=r"."):
            decode_about(wrong)


def test_settings_that_go_while_they_are_read(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A contact brings a newer copy just as a hook opens this one: never the defaults."""
    install(home, database(tmp_path, 1), About(zone="Etc/GMT-1"))
    real = copies._open
    opened: list[str] = []

    def open_then_replace(path: Path, schema: int) -> sqlite3.Connection:
        conn = real(path, schema)
        if not opened:
            install(home, database(tmp_path, 2), About(zone="Etc/GMT-2"))
            clean(home)
            path.with_suffix(".json").unlink(missing_ok=True)
        opened.append(path.name)
        return conn

    monkeypatch.setattr(copies, "_open", open_then_replace)
    found = read_copy(home, 20)
    assert found is not None
    with closing(found[0]) as conn:
        assert (conn.execute("SELECT n FROM t").fetchone()["n"], found[1].zone) == (2, "Etc/GMT-2")
    assert opened == ["copy-1.db", "copy-2.db"]
