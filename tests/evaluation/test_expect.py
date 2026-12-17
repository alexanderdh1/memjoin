"""An expectation's `category` may name one category or several (owner, 2026-11-17: the
`domain-exception` fact is right as a preference or as a learning fact)."""

from typing import Any

import pytest

from memjoin.evaluation.expect import parse_expectations
from memjoin.evaluation.score import _matches, _Record


def one(**fields: Any) -> Any:
    item = {"kinds": ["fact"], "groups": [["short*"]], **fields}
    return parse_expectations([item], "s1")[0]


def test_one_category_is_kept() -> None:
    assert one(category="learning").categories == ("learning",)


def test_several_categories_are_kept_in_order() -> None:
    assert one(category=["preference", "learning"]).categories == ("preference", "learning")


def test_no_category_means_any() -> None:
    assert one().categories == ()


@pytest.mark.parametrize("value", [[], [3], 3, "", True, "prefrence", ["preference", "lerning"]])
def test_a_bad_category_is_refused(value: object) -> None:
    with pytest.raises(ValueError, match="s1"):
        one(category=value)


def fact(category: str) -> _Record:
    return _Record("fact", 1, "short answers in general", "short answers", category, None)


@pytest.mark.parametrize(
    ("category", "met"), [("preference", True), ("learning", True), ("tooling", False)]
)
def test_a_record_matches_any_listed_category(category: str, met: bool) -> None:
    expected = one(category=["preference", "learning"])
    assert bool(_matches(expected, [fact(category)], ("fact",))) is met


def test_without_a_category_every_category_matches() -> None:
    assert _matches(one(), [fact("tooling")], ("fact",))


def test_the_label_names_the_categories() -> None:
    assert "preference|learning" in one(category=["preference", "learning"]).label()
