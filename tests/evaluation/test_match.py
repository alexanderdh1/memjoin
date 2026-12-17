import pytest

from memjoin.evaluation.match import group_matches, lint, term_matches


@pytest.mark.parametrize(
    ("term", "text", "expected"),
    [
        ("stat*", "Statistics course", True),
        ("stat*", "ecstatic about it", False),
        ("stat*", "Stat class", True),
        ("stat*", "the state of it", True),  # known limit of prefixes
        ("plot", "plot-app folder", True),  # punctuation is a boundary
        ("ggplot", "uses ggplot for charts", True),
        ("ggplot", "uses ggplot2 for charts", False),
        ("ggplot", "GGPLOT, mostly", True),
        ("Østrig", "a trip to østrig", True),
        ("plot app", "the plot  app folder", True),
        ("semester", "3rd semester", True),
        ("semester", "semesters", False),  # whole words: no plural matching
        ("straße", "STRASSE 5", True),  # casefold, not lower
    ],
)
def test_term_matches(term: str, text: str, expected: bool) -> None:
    assert term_matches(term, text) is expected


@pytest.mark.parametrize("term", ["", "  ", "*", " * "])
def test_an_empty_term_is_an_error(term: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        term_matches(term, "anything")


def test_an_empty_group_is_an_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        group_matches([], "anything")


def test_a_group_matches_on_any_term() -> None:
    assert group_matches(["genetik", "genetics"], "Genetics course")
    assert not group_matches(["genetik", "genetics"], "biology")


def test_lint_flags_short_terms_and_broad_groups() -> None:
    seed = ["R scripts", "plot-app charts", "plot colours", "plot sizes", "plot fonts"]
    problems = lint([["R"], ["UI*"], ["plot"], ["charts", "ggplot"]], seed)
    assert problems == [
        "term 'R' is shorter than 4 characters",
        "term 'UI*' is shorter than 4 characters",
        "group ['plot'] matches 4 seed records",
    ]


def test_lint_boundaries() -> None:
    three = ["plot a", "plot b", "plot c"]
    assert lint([["abc"], ["abcd"], ["plot"]], three) == ["term 'abc' is shorter than 4 characters"]


def test_lint_passes_clean_groups() -> None:
    assert lint([["genetics", "genetik"], ["stat*"]], ["Genetics course"]) == []
