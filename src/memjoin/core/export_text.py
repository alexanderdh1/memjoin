"""Text helpers shared by the export renderers (`export.py`, `export_more.py`)."""

import unicodedata
from dataclasses import dataclass, field

Section = tuple[str, list[str]]


@dataclass
class Split:
    """Sections for the committed file and for `sensitive.md`."""

    public: list[Section] = field(default_factory=list)
    private: list[Section] = field(default_factory=list)


def doc(title: str, sections: list[Section], intro: str = "") -> str:
    """A file: the title, an optional intro line, then every section that has lines."""
    parts = [title, ""]
    if intro:
        parts += [intro, ""]
    shown = [(heading, lines) for heading, lines in sections if lines]
    if not shown:
        parts += ["nothing stored yet", ""]
    for heading, lines in shown:
        parts += [heading, "", *lines, ""]
    return "\n".join(parts).rstrip("\n") + "\n"


# Bidi controls can reorder what a reader sees ("trojan source"): dropped like controls.
_BIDI = frozenset({0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)})


def one_line(text: str) -> str:
    """Collapse every kind of line break and space to one space; drop control characters
    (Cc), lone surrogates (Cs) and bidi controls. Other format characters (a zero-width joiner
    in an emoji, a soft hyphen), private-use and unassigned ones are kept: dropping every
    `C*` misspelt stored text (wave 2, A1.15)."""
    collapsed = " ".join(text.split())
    return "".join(ch for ch in collapsed if not _dropped(ch))


def _dropped(ch: str) -> bool:
    return unicodedata.category(ch) in ("Cc", "Cs") or ord(ch) in _BIDI


def quote(text: str | None) -> str:
    return f'"{one_line(text)}"' if text else ""


def join(*fields: str) -> str:
    return " · ".join(f for f in fields if f)
