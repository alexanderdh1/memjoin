"""What a PC's hooks showed, in the server's injection log (plan 0015, slice 4): a log line,
which may never hold back an item that matters."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from made_up_days import LAPTOP, LATER, PC, at, data_home, query
from memjoin.adapters.cli.applying import HookItem, ShownItem, apply_hook, apply_shown
from memjoin.adapters.cli.recording import Seen
from memjoin.adapters.cli.wire import decode_copy, decode_shown, encode_copy, encode_shown
from memjoin.core.copies import About
from memjoin.core.db import connect
from memjoin.core.devices import Answer
from memjoin.core.pages import changes

SHOWN = ShownItem(at(3), "s1", "prompt", 12, 48, ("f1", "t2"), False)
ROWS = "SELECT session_id, source, at, tokens, chars, refs, truncated FROM injection_log"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = data_home(tmp_path / "server")
    with closing(connect(home / "memory.db")) as conn:
        item = HookItem(at(0), Seen("SessionStart", "s1", "/code"), 60, None)
        apply_hook(conn, home, PC, 1, 0, item, received=LATER, zone=None)
    return home


def put(home: Path, seq: int, item: ShownItem | Exception, outbox: str = PC) -> Answer:
    with closing(connect(home / "memory.db")) as conn:
        return apply_shown(conn, outbox, seq, 0, item, received=LATER)


def test_it_is_logged_once_at_its_own_time(home: Path) -> None:
    for _ in range(2):
        assert put(home, 2, replace(SHOWN, truncated=True)) == Answer(2, "applied", {})
    row = (1, "prompt", "2026-12-15T12:03:00Z", 12, 48, '["f1", "t2"]', 1)
    assert query(home, ROWS) == [row]
    assert query(home, "SELECT last_at FROM devices WHERE name = 'pc'") == [(row[2],)]


def test_a_session_that_isnt_here_or_is_forgotten(home: Path) -> None:
    assert put(home, 2, replace(SHOWN, session="unknown")) == Answer(2, "applied", {})
    with closing(connect(home / "memory.db")) as conn:
        conn.execute("UPDATE sessions SET forgotten_at = '2026-12-15T12:05:00Z'")
    assert put(home, 3, SHOWN) == Answer(3, "applied", {})
    assert query(home, ROWS) == []


def test_another_pcs_session(home: Path) -> None:
    found = put(home, 1, SHOWN, LAPTOP)
    assert found == Answer(1, "applied", {"errors": [["session", "OtherDevice"]]})
    assert query(home, ROWS) == []


def test_bad_ones_dont_hold_back_what_comes_after(home: Path) -> None:
    for seq in range(2, 7):
        item = ValueError("private") if seq % 2 else replace(SHOWN, source="poem")
        answer = put(home, seq, item)
        assert answer.status == "applied"
        assert [step for step, _ in answer.result["errors"]] == ["injected"]
    with closing(connect(home / "memory.db")) as conn:
        stop = HookItem(at(9), Seen("Stop", "s1", "/code"), 60, None)
        assert apply_hook(conn, home, PC, 7, 0, stop, received=LATER, zone=None).status == "applied"


def body(**changes: Any) -> dict[str, Any]:
    shown = {"source": "prompt", "tokens": 12, "chars": 48, "refs": ["f1", "t2"]}
    return dict(encode_shown(5, 4, at(3), "s1", {**shown, "truncated": False, **changes}))


def test_it_arrives_as_it_was_sent() -> None:
    assert decode_shown(body()) == SHOWN
    assert decode_shown({**body(), "from a newer PC": 1}) == SHOWN
    assert decode_shown(body(refs=[])).refs == ()


@pytest.mark.parametrize(
    "wrong",
    [
        body(tokens=-1),
        body(chars="9"),
        body(tokens=True),
        body(source=None),
        body(refs="f1"),
        body(refs=[1]),
        {**body(), "shown": None},
        {**body(), "session": None},
        {**body(), "at": "now"},
    ],
)
def test_the_wrong_shape_is_a_value_error(wrong: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"."):
        decode_shown(wrong)


def test_settings_this_pc_cant_use_are_said() -> None:
    sent = encode_copy(20, changes(b"", b""), About(zone="Nowhere/Land", languages=("da",)))
    _, about = decode_copy(sent)
    assert about.zone is None
    assert about.notes == (
        "memjoin: this PC can't use the server's settings (an unknown time zone?)",
    )
