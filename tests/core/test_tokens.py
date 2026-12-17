import pytest

from memjoin.core.tokens import TRUNCATED, HeuristicTokenCounter, TokenCounter, truncate


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("a", 1),
        ("a" * 32, 10),
        ("a" * 33, 11),
        ("æøå", 1),
        # a family emoji is 7 code points: characters are counted, not bytes or glyphs
        ("\U0001f468‍\U0001f469‍\U0001f467‍\U0001f466", 3),
    ],
)
def test_default_counts_ceil_chars_over_3_2(text: str, expected: int) -> None:
    counter: TokenCounter = HeuristicTokenCounter()
    assert counter.count(text) == expected


def test_custom_ratio() -> None:
    assert HeuristicTokenCounter(chars_per_token=4.0).count("a" * 8) == 2
    assert HeuristicTokenCounter(chars_per_token=4.0).count("a" * 9) == 3


@pytest.mark.parametrize("ratio", [0.0, -1.0])
def test_rejects_non_positive_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        HeuristicTokenCounter(chars_per_token=ratio)


COUNTER = HeuristicTokenCounter()


def test_truncate_keeps_text_that_fits() -> None:
    assert truncate("a" * 32, 10, COUNTER) == ("a" * 32, False)  # exactly at the boundary
    assert truncate("", 1, COUNTER) == ("", False)


@pytest.mark.parametrize("length", [33, 100, 1000])
@pytest.mark.parametrize("budget", [5, 10, 50])
def test_truncate_always_fits(length: int, budget: int) -> None:
    text, cut = truncate("æb c" * length, budget, COUNTER)
    if cut:
        assert text.endswith(TRUNCATED)
    assert COUNTER.count(text) <= budget


def test_truncate_drops_trailing_space_before_the_marker() -> None:
    text, cut = truncate("word " * 50, 10, COUNTER)
    assert cut
    assert " " + TRUNCATED.strip() in text
    assert "  " not in text


@pytest.mark.parametrize("budget", [-1, 0, 4])
def test_truncate_refuses_a_budget_below_the_marker(budget: int) -> None:
    with pytest.raises(ValueError, match="marker"):
        truncate("x" * 100, budget, COUNTER)
