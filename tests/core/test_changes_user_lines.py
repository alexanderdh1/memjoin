"""A change that rests on the user's own word cites a user line (review wave 2, 0.7; wave 1 B3).

`stated` and `confirmed` provenance, a `confirm`, `said` evidence and a `stated` relation must
point at a line the user wrote, not at Claude's text. Without line roles (`user_lines` None, or
a session missing from the map because its copy can't be read) nothing changes.
"""

import json
from collections.abc import Mapping
from typing import Any

import pytest

from memjoin.core.changes import ChangeList, parse_change_list
from memjoin.core.queue import RunPart

PARTS = [RunPart(41, 0, 20), RunPart(42, 5, 9)]
USER = {41: frozenset({0, 2, 4}), 42: frozenset({5})}  # the rest are Claude's lines


def parse(changes: list[Any], user_lines: Mapping[int, frozenset[int]] | None = USER) -> ChangeList:
    text = json.dumps({"run": "r7", "changes": changes})
    return parse_change_list(text, run_id=7, parts=PARTS, user_lines=user_lines)


def accepted(change: dict[str, Any], **kw: Any) -> bool:
    result = parse([change], **kw)
    return bool(result.changes) and not result.rejected


def reason(change: dict[str, Any], **kw: Any) -> str:
    result = parse([change], **kw)
    assert result.changes == []
    [rejected] = result.rejected
    return rejected.reason


FACT = {
    "op": "add_fact",
    "text": "3rd sem BSc Biology",
    "category": "situation",
    "source": "stated",
    "evidence": "said semester started",
}
TARGETED = {"target": "f5", "evidence": "said so", "reason": "changed"}


def test_a_stated_fact_on_claudes_line_is_rejected() -> None:
    assert "ref must be the user's own line" in reason({**FACT, "ref": "s41#3"})


def test_a_stated_fact_on_a_user_line_and_an_observed_one_anywhere_pass() -> None:
    assert accepted({**FACT, "ref": "s41#2"})
    assert accepted({**FACT, "source": "observed", "ref": "s41#3"})


def test_a_confirm_rests_on_the_users_word() -> None:
    confirm = {"op": "confirm", "target": "f5", "evidence": "said yes"}
    assert "ref must be the user's own line" in reason({**confirm, "ref": "s41#1"})
    assert accepted({**confirm, "ref": "s41#0"})


@pytest.mark.parametrize("op", ["end", "retract", "correct"])
def test_stated_ends_corrections_and_retractions(op: str) -> None:
    change: dict[str, Any] = {"op": op, "source": "stated", "ref": "s41#3", **TARGETED}
    if op == "correct":
        change["changes"] = {"text": "x"}
    assert "ref must be the user's own line" in reason(change)
    assert accepted({**change, "source": "observed"})


def test_said_evidence_needs_a_user_line_and_shown_does_not() -> None:
    evidence = {
        "op": "add_evidence",
        "concept": "git rebase",
        "domain": "git",
        "note": "taught in lesson, not tested",
        "level": "heard_of",
    }
    assert "ref must be the user's own line" in reason({**evidence, "kind": "said", "ref": "s41#3"})
    assert accepted({**evidence, "kind": "shown", "independence": "hinted", "ref": "s41#3"})


def test_a_stated_relation_needs_a_user_line_and_a_model_one_does_not() -> None:
    relate = {"op": "relate", "from": "a", "kind": "requires", "to": "b", "domain": "git"}
    assert reason({**relate, "source": "stated", "ref": "s41#3"}) == (
        "ref must be the user's own line for a stated relation"
    )
    assert accepted({**relate, "source": "stated", "ref": "s41#2"})
    assert accepted({**relate, "source": "model", "ref": "s41#3"})


def test_without_line_roles_nothing_changes() -> None:
    assert accepted({**FACT, "ref": "s41#3"}, user_lines=None)


def test_a_session_whose_copy_was_unreadable_is_not_checked() -> None:
    only_42 = {42: frozenset({5})}
    assert accepted({**FACT, "ref": "s41#3"}, user_lines=only_42)
    assert "ref must be the user's own line" in reason({**FACT, "ref": "s42#6"}, user_lines=only_42)


def test_a_session_without_user_lines_has_no_line_to_cite() -> None:
    assert "ref must be the user's own line" in reason(
        {**FACT, "ref": "s42#5"}, user_lines={42: frozenset()}
    )


def test_the_batch_range_is_checked_first() -> None:
    assert reason({**FACT, "ref": "s42#2"}) == "ref is not a line in this batch"


def test_a_change_on_a_rejected_labelled_episode_fails_too() -> None:
    episode = {
        "op": "add_episode",
        "label": "new1",
        "kind": "education",
        "title": "BSc Biology",
        "source": "stated",
        "evidence": "said studies biology",
        "ref": "s41#3",
    }
    result = parse([episode, {**FACT, "episode": "new1", "ref": "s41#2"}])
    assert result.changes == []
    assert [r.index for r in result.rejected] == [0, 1]
    assert "rejected change" in result.rejected[1].reason


def test_the_check_holds_whatever_order_the_fields_come_in() -> None:
    ref_first = {"ref": "s41#3", **FACT}
    assert next(iter(ref_first)) == "ref"
    assert reason(ref_first) == "ref must be the user's own line for source stated"
