"""`/build` and `/learn` (slice 4 cycle 16b; design chunk 4 "Modes"): user-only skills that
have Claude confirm in one line and end the reply with the `mode` marker the Stop hook reads."""

import re
from datetime import date
from pathlib import Path

import pytest

from memjoin.core.marker import parse_marker

PLUGIN = Path(__file__).resolve().parents[2] / "plugin"
TODAY = date(2026, 11, 4)


def split(name: str) -> tuple[dict[str, str], str]:
    text = (PLUGIN / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
    match = re.fullmatch(r"---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    assert match, f"{name} has no frontmatter"
    meta = {}
    for line in match[1].splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, match[2]


@pytest.mark.parametrize("mode", ["build", "learn"])
def test_frontmatter(mode: str) -> None:
    meta, _ = split(mode)
    assert meta["name"] == mode
    assert meta["disable-model-invocation"] == "true"  # the user's command, not Claude's
    assert "everywhere" in meta["argument-hint"]
    assert "until" in meta["argument-hint"]


@pytest.mark.parametrize("mode", ["build", "learn"])
def test_every_marker_example_parses_as_that_mode(mode: str) -> None:
    _, body = split(mode)
    examples = re.findall(r"`(memjoin: [^`]+)`", body)
    assert len(examples) >= 3
    switches = []
    for example in examples:
        marker = parse_marker(f"ok\n{example}", today=TODAY)
        assert marker is not None, example
        assert marker.ignored == (), example
        assert marker.mode is not None, example
        assert marker.mode.mode == mode
        switches.append(marker.mode)
    assert any(s.everywhere for s in switches)
    assert any(s.until is not None for s in switches)
    assert any(s.everywhere and s.until is not None for s in switches)  # the combined form


@pytest.mark.parametrize("mode", ["build", "learn"])
def test_the_rules_are_stated(mode: str) -> None:
    _, body = split(mode)
    text = " ".join(body.lower().split())
    for phrase in (
        "$arguments",
        "confirm in one line",
        "the last line of the reply",
        "this project only",
        "the first day back in learn mode" if mode == "build" else "the day this switch ends",
        "yyyy-mm-dd",
        "never inside a code block",
    ):
        assert phrase in text, phrase


def test_build_says_what_build_mode_means() -> None:
    _, body = split("build")
    text = " ".join(body.lower().split())
    for phrase in ("no teaching", "no check questions", "explain on request"):
        assert phrase in text, phrase


def test_example_dates_stay_in_the_future() -> None:
    """The example dates are years ahead, so an example never reads as a past date."""
    for mode in ("build", "learn"):
        _, body = split(mode)
        for found in re.findall(r"until ([0-9]{4}-[0-9]{2}-[0-9]{2})", body):
            assert date.fromisoformat(found).year >= 2030
