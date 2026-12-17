"""The export's text helpers: one line per field, no characters that hide or reorder text."""

import pytest

from memjoin.core.export_text import one_line


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("a\tb\nc", "a b c"),
        ("a" + chr(0x2028) + "b" + chr(0x2029) + "c", "a b c"),  # Zl/Zp: split as space
        ("a" + chr(0x85) + "b", "a b"),  # NEL is whitespace to `str.split`
    ],
)
def test_breaks_and_spaces_collapse_to_one_space(text: str, shown: str) -> None:
    assert one_line(text) == shown


@pytest.mark.parametrize(
    "kept",
    [
        "👩" + chr(0x200D) + "💻",  # a zero-width joiner in an emoji sequence (Cf)
        "co" + chr(0xAD) + "operate",  # a soft hyphen (Cf)
        "x" + chr(0xE000) + "y",  # private use (Co)
        "x" + chr(0x200B) + "y",  # zero-width space (Cf): kept, low risk
        "x" + chr(0x2065) + "y",  # unassigned (Cn), just below the isolates
        "x" + chr(0x206A) + "y",  # just above them (Cf, deprecated)
    ],
)
def test_format_private_and_unassigned_characters_are_kept(kept: str) -> None:
    """Wave 2, A1.15: every `C*` character was dropped, so stored text was misspelt."""
    assert one_line(kept) == kept


@pytest.mark.parametrize(
    "code", [0x07, 0x1B, 0x7F, 0x061C, 0x200E, 0x200F, 0x202A, 0x202E, 0x2066, 0x2069]
)
def test_controls_and_bidi_marks_are_dropped_without_their_neighbours(code: int) -> None:
    assert one_line("ab" + chr(code) + "cd") == "abcd"


def test_a_lone_surrogate_is_dropped() -> None:
    assert one_line("a" + chr(0xD83D) + "b") == "ab"
