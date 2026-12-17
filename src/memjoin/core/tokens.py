"""Token counting for budgets.

There is no offline Claude tokenizer, so the default heuristic overcounts on purpose: budgets
are hard caps, and overcounting only makes output shorter (docs/research/phase-1.md §7).
"""

import math
from typing import Protocol


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """ceil(characters / chars_per_token); counts code points, not bytes or glyphs."""

    def __init__(self, chars_per_token: float = 3.2) -> None:
        if chars_per_token <= 0:
            raise ValueError(f"chars_per_token must be positive, got {chars_per_token}")
        self._chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self._chars_per_token)


TRUNCATED = " …(truncated)"


def truncate(text: str, max_tokens: int, counter: TokenCounter) -> tuple[str, bool]:
    """`text` if it fits, else its longest prefix that fits together with a marker.

    Assumes the count never shrinks as a prefix grows (true for the heuristic). A budget too
    small for the marker itself is a caller error.
    """
    if counter.count(text) <= max_tokens:
        return text, False
    if counter.count(TRUNCATED) > max_tokens:
        raise ValueError(f"{max_tokens} tokens can't even hold the truncation marker")
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if counter.count(text[:mid] + TRUNCATED) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + TRUNCATED, True
