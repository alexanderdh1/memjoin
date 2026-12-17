"""The small file that remembers which plugin version last started a session."""

from pathlib import Path

import pytest

from memjoin.core.paths import PLUGIN_VERSION
from memjoin.core.plugin_version import is_version, read, record


@pytest.mark.parametrize("text", ["0.1.0", "12.34.56", "123456.0.0", "01.2.3"])
def test_a_version_is_three_short_numbers(text: str) -> None:
    assert is_version(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1.2",
        "1.2.3.4",
        "1.2.3\n",
        "1.2.3 ",
        " 1.2.3",
        "../x",
        "1.2.x",
        "1234567.0.0",
        "1" * 10_000 + ".0.0",
        chr(0x661) + ".2.3",  # an Arabic-Indic digit
    ],
)
def test_anything_else_isnt(text: str) -> None:
    assert not is_version(text)


def file_in(home: Path) -> Path:
    return home / PLUGIN_VERSION


def test_nothing_recorded_reads_as_none(tmp_path: Path) -> None:
    assert read(tmp_path) is None


def test_record_then_read(tmp_path: Path) -> None:
    record(tmp_path, "0.1.0")
    assert read(tmp_path) == "0.1.0"
    assert file_in(tmp_path).read_bytes() == b"0.1.0"


def test_a_new_version_replaces_the_old_and_leaves_no_temp_file(tmp_path: Path) -> None:
    record(tmp_path, "0.1.0")
    record(tmp_path, "0.2.0")
    assert read(tmp_path) == "0.2.0"
    assert [p.name for p in file_in(tmp_path).parent.iterdir()] == [file_in(tmp_path).name]


def test_the_same_version_isnt_rewritten(tmp_path: Path) -> None:
    record(tmp_path, "0.1.0")
    before = file_in(tmp_path).stat().st_mtime_ns
    record(tmp_path, "0.1.0")
    assert file_in(tmp_path).stat().st_mtime_ns == before


def test_a_damaged_file_is_replaced(tmp_path: Path) -> None:
    file_in(tmp_path).parent.mkdir()
    file_in(tmp_path).write_bytes(b"\xff\xfe")
    record(tmp_path, "0.1.0")
    assert read(tmp_path) == "0.1.0"


def test_a_failed_write_raises_and_leaves_no_temp_file(tmp_path: Path) -> None:
    file_in(tmp_path).mkdir(parents=True)
    with pytest.raises(OSError):  # noqa: PT011 - which one depends on the platform
        record(tmp_path, "0.1.0")
    assert [p.name for p in file_in(tmp_path).parent.iterdir()] == [file_in(tmp_path).name]


@pytest.mark.parametrize("data", [b"0.1", b"\xff\xfe", b"<some text>", b"1.2.3\n", b"1" * 100_000])
def test_a_damaged_file_reads_as_an_error(tmp_path: Path, data: bytes) -> None:
    file_in(tmp_path).parent.mkdir()
    file_in(tmp_path).write_bytes(data)
    with pytest.raises(ValueError, match="damaged") as caught:
        read(tmp_path)
    assert "some text" not in str(caught.value)
