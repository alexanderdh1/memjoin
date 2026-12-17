"""The marker line parser, `mode` segment only (slice 4 cycle 15; design chunk 8 "The marker
line"). Strict: anything uncertain is ignored, never guessed at."""

from datetime import date

import pytest

from memjoin.core.marker import Marker, ModeSwitch, TaskChange, line_segments, parse_marker

TODAY = date(2026, 11, 4)
NL = chr(10)
BUILD = ModeSwitch("build", everywhere=False, until=None)


def parse(text: str | None) -> Marker | None:
    return parse_marker(text, today=TODAY)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("memjoin: mode build", BUILD),
        ("memjoin: mode learn everywhere", ModeSwitch("learn", everywhere=True, until=None)),
        ("memjoin: mode build until 2026-11-05", ModeSwitch("build", False, date(2026, 11, 5))),
        (
            "memjoin: mode build everywhere until 2026-11-06",
            ModeSwitch("build", True, date(2026, 11, 6)),
        ),
        ("memjoin:mode build", BUILD),
        ("   memjoin: mode build", BUILD),
        (
            "memjoin: mode  build   until  2026-11-05",
            ModeSwitch("build", False, date(2026, 11, 5)),
        ),
        ("memjoin: mode" + chr(9) + "build", BUILD),
    ],
)
def test_a_mode_segment(line: str, expected: ModeSwitch) -> None:
    assert parse(f"Done, the export works.{NL}{line}") == Marker(expected, ())
    assert parse(line) == Marker(expected, ())  # the only line


@pytest.mark.parametrize(
    "segment",
    [
        "mode build until 2026-11-04",  # today: until is the first day back, so it must be later
        "mode build until 2026-11-03",
        "mode build until 2026-02-30",
        "mode build until friday",
        "mode build until",
        "mode build everywhere until",
        "mode build until 2026-11-06 everywhere",
        "mode Build",
        "mode build forever",
        "mode",
        "mode build·wait 20m",
        "mode build until "
        + "".join(c if c == "-" else chr(0x0660 + int(c)) for c in "2026-11-05"),
    ],
)
def test_a_malformed_mode_segment_is_ignored(segment: str) -> None:
    assert parse(f"memjoin: {segment}") == Marker(None, (segment,))


def test_the_other_segments_are_parsed_too() -> None:
    line = "memjoin: task t6 done · mode build · wait 20m · hello"
    assert parse(line) == Marker(BUILD, ("hello",), 20, (TaskChange(6, "done"),))


@pytest.mark.parametrize(
    "line",
    ["memjoin: mode build · mode learn", "memjoin: mode build · mode Build"],
)
def test_two_mode_segments_switch_nothing(line: str) -> None:
    first, second = line.removeprefix("memjoin: ").split(" · ")
    assert parse(line) == Marker(None, (first, second))


@pytest.mark.parametrize(
    "text",
    [
        f"memjoin: mode build{NL}And then I continued.",  # not the last line
        "Memjoin: mode build",
        "memjoin mode build",
        "memjoin : mode build",
        f"```{NL}memjoin: mode build",  # inside an open code block
        f"~~~ text{NL}memjoin: mode build",
        f"  ```python{NL}x = 1{NL}memjoin: mode build",
        f"```{NL}code{NL}~~~{NL}```{NL}memjoin: mode build",  # three fence lines: unsure
        f"````{NL}code{NL}```{NL}````{NL}memjoin: mode build",
        f"```{NL}```memjoin: mode build",  # the last line starts with a fence, not memjoin:
        # an indented code block (wave 2, A3.13): 4 columns, a tab to the next stop
        "    memjoin: mode build",
        "\tmemjoin: mode build",
        "  \tmemjoin: mode build",
        f"text{NL}{NL}    memjoin: mode build",
        f"text{NL}    memjoin: mode build",  # a paragraph's continuation: refused too
        # a fence a shorter or other fence can't close
        f"````{NL}```{NL}memjoin: mode build",
        f"```python{NL}code{NL}```js{NL}memjoin: mode build",
        f"~~~{NL}```{NL}memjoin: mode build",
        f"~~~~{NL}~~~{NL}memjoin: mode build",
        f"    ```{NL}memjoin: mode build",  # an indented fence still counts: the safe side
        "",
        "   ",
        None,
    ],
)
def test_no_marker(text: str | None) -> None:
    assert parse(text) is None


@pytest.mark.parametrize(
    "text",
    [
        f"```{NL}code{NL}```{NL}memjoin: mode build",
        f"~~~{NL}code{NL}~~~{NL}memjoin: mode build",
        f"text{NL}memjoin: mode build{NL}{NL}   {NL}",
        f"text\r{NL}memjoin: mode build\r{NL}",
        "   memjoin: mode build",  # up to 3 spaces is no code block
        f"````{NL}code{NL}````{NL}memjoin: mode build",
        f"```{NL}````{NL}memjoin: mode build",  # a longer fence closes
        f"```{NL}code{NL}```   {NL}memjoin: mode build",  # spaces after a closing fence
    ],
)
def test_closed_fences_and_trailing_space_still_parse(text: str) -> None:
    assert parse(text) == Marker(BUILD, ())


def test_an_indented_line_has_no_segments() -> None:
    assert line_segments('    memjoin: task+ "x" feature 5m') == []
    assert line_segments('  memjoin: task+ "x" feature 5m') != []


@pytest.mark.parametrize("line", ["memjoin:", "memjoin: ", "memjoin: ·  · "])
def test_an_empty_marker(line: str) -> None:
    assert parse(line) == Marker(None, ())


# --- only the exact word; the one before the rename (D-046) no longer reads (2026-12-12) ---


@pytest.mark.parametrize(
    "line", ["memlayer: mode build", "   memlayer: mode build", "memlayer:mode build"]
)
def test_the_old_word_no_longer_reads(line: str) -> None:
    assert parse(f"Done, the export works.{NL}{line}") is None
    assert line_segments(line) == []
    assert parse(f"Done, the export works.{NL}{line.replace('memlayer', 'memjoin')}") == Marker(
        BUILD, ()
    )


@pytest.mark.parametrize(
    "line",
    ["Memjoin: mode build", "memjoins: mode build", "mem: mode build", "Memlayer: mode build"],
)
def test_only_the_exact_word_reads(line: str) -> None:
    assert parse(line) is None
    assert line_segments(line) == []
