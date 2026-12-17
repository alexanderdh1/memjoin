"""`memjoin review` on the command line (slice 6 cycle 15)."""

import io
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memjoin.adapters.cli.main import main
from memjoin.core.clock import FixedClock
from memjoin.core.db import connect
from memjoin.core.memory import Category, Memory, Provenance, Source

NOW = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)


def cli(home: Path, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(argv),
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd="/x",
        git=None,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    assert cli(h, "init")[0] == 0
    return h


def seed(home: Path, n: int) -> list[int]:
    conn = connect(home / "memory.db")
    try:
        mem = Memory(conn, FixedClock(NOW), UTC)
        return [
            mem.add_fact(
                f"note {i} with enough words to fill a page quickly enough",
                Category.OTHER,
                confidence=0.9,
                provenance=Provenance(Source.STATED),
            ).fact.id
            for i in range(n)
        ]
    finally:
        conn.close()


def test_an_empty_review(home: Path) -> None:
    code, out, _ = cli(home, "review")
    assert code == 0
    assert out.startswith("memjoin review · page 1/1\n")
    assert "nothing to review" in out


def test_pages_cover_every_record_once(home: Path) -> None:
    ids = seed(home, 120)
    code, first, _ = cli(home, "review")
    assert code == 0
    total = int(first.splitlines()[0].rsplit("/", 1)[1])
    assert total >= 2
    pages = [first] + [cli(home, "review", "--page", str(i))[1] for i in range(2, total + 1)]
    text = "".join(pages)
    for fact_id in ids:
        assert text.count(f"(f{fact_id})") == 1


def test_a_page_that_doesnt_exist(home: Path) -> None:
    code, out, err = cli(home, "review", "--page", "2")
    assert code == 1
    assert out == ""
    assert "page 2 of 1 doesn't exist" in err


@pytest.mark.parametrize("page", ["0", "x", "-1", "1.5", chr(178)])
def test_a_bad_page_number(home: Path, page: str) -> None:
    assert cli(home, "review", "--page", page)[0] == 2


def test_not_set_up(tmp_path: Path) -> None:
    code, _, err = cli(tmp_path / "none", "review")
    assert code == 1
    assert "memjoin init" in err
