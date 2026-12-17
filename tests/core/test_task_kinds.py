"""Whose pace a task measures (phase 4 cycle 11; `docs/decisions.md`, "Calibration by pace")."""

import pytest

from memjoin.core.task_kinds import PACES, TASK_KINDS, default_pace


def test_the_paces() -> None:
    assert PACES == ("claude", "user")


@pytest.mark.parametrize(
    ("kind", "pace"),
    [
        ("feature", "claude"),
        ("bugfix", "claude"),
        ("refactor", "claude"),
        ("exercise", "user"),
        ("reading", "user"),
        ("writing", "claude"),
        ("research", "claude"),
        ("admin", "claude"),
        ("other", "claude"),
    ],
)
def test_the_pace_a_kind_starts_with(kind: str, pace: str) -> None:
    assert default_pace(kind) == pace


def test_only_reading_and_exercise_are_the_users() -> None:
    assert {kind for kind in TASK_KINDS if default_pace(kind) == "user"} == {"reading", "exercise"}


def test_an_unknown_kind_has_no_pace() -> None:
    with pytest.raises(ValueError, match="kind"):
        default_pace("chores")
