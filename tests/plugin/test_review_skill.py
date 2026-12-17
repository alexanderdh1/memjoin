"""The plugin's `/memory-review` skill (slice 6 cycle 16; design chunk 10, "`/memory-review`
(a stopgap, not a pillar)"). User-only, main context: it shows the card, goes through
`memjoin review` page by page, writes answers with `fix` and exports at the end.

The tests tie the skill's text to the real code: its commands parse with the real CLI, its
`fix` table matches the tool's argument rules, and it names every section, the page header,
the sensitive line and the run hint exactly as core prints them.
"""

import io
import json
import re
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from memjoin.adapters.cli.main import main as cli
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.ids import RecordKind, new_uuid
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.migrate import migrate, packaged_migrations
from memjoin.core.requests import ARGUMENTS
from memjoin.core.revert import Origin
from memjoin.core.review import Section, pages, review
from memjoin.core.tokens import HeuristicTokenCounter

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "plugin"
SKILL = PLUGIN / "skills" / "memory-review" / "SKILL.md"
NOW = datetime(2026, 11, 7, 12, tzinfo=UTC)
CLOCK = FixedClock(NOW)
TODAY = date(2026, 11, 7)
STATED = Provenance(Source.STATED)
MAX_BODY_TOKENS = 1200


def split() -> tuple[dict[str, str], str]:
    text = SKILL.read_text(encoding="utf-8")
    match = re.fullmatch(r"---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    assert match, "no frontmatter"
    meta = {}
    for line in match[1].splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, match[2]


def body() -> str:
    return split()[1]


def flat(text: str) -> str:
    return " ".join(text.lower().split())


def paragraphs() -> list[str]:
    """Blank-line separated blocks; a rule must sit in the same block as what it governs."""
    return [p for p in re.split(r"\n\s*\n", body()) if p.strip()]


def block_with(needle: str) -> str:
    found = [p for p in paragraphs() if needle in p]
    assert found, f"no block mentions {needle!r}"
    return flat("\n".join(found))


def tool_name(tool: str) -> str:
    """Claude Code's name for a plugin's MCP tool: mcp__plugin_<plugin>_<server>__<tool>."""
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    [server] = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    return f"mcp__plugin_{plugin['name']}_{server}__{tool}"


def allowed() -> list[str]:
    return [t.strip() for t in split()[0]["allowed-tools"].split(",")]


def commands() -> list[str]:
    """Every backticked `memjoin …` command in the body."""
    return re.findall(r"`(memjoin [^`·]+?)`", body())


def run_cli(home: Path, command: str) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli(
        command.split()[1:],
        stdout=out,
        stderr=err,
        env={"MEMORY_HOME": str(home)},
        now=NOW,
        cwd=str(home),
        git=None,
    )
    return code, err.getvalue()


# --- a review that has every section (the example user) ---


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    c = connect(tmp_path / "memory.db")
    migrate(c, packaged_migrations(), backup_dir=None, clock=CLOCK)
    mem = Memory(c, CLOCK, UTC)
    past = TODAY - timedelta(days=2)
    mem.add_fact(
        "works at the cafe",
        Category.SITUATION,
        provenance=STATED,
        confidence=0.9,
        expected_end=past,
    )
    mem.add_fact(
        "sees a counsellor",
        Category.SITUATION,
        provenance=STATED,
        confidence=0.9,
        expected_end=past,
        sensitive=True,
    )
    mem.add_fact("prefers short answers", Category.PREFERENCE, provenance=STATED, confidence=0.5)
    mem.add_fact("likes rainy days", Category.OTHER, provenance=STATED, confidence=0.9)
    run = c.execute(
        "INSERT INTO consolidation_runs "
        "(uuid, started_at, finished_at, provider, status, stats, rejections) "
        "VALUES (?, ?, ?, 'cc-skill', 'reverted', '{\"facts_added\": 2}', '[]')",
        (new_uuid(), format_instant(NOW), format_instant(NOW)),
    ).lastrowid
    for status in ("failed", "skipped"):
        sid = c.execute(
            "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at, ended_at, status) "
            "VALUES (?, ?, 'claude-code', '/w', ?, ?, ?)",
            (new_uuid(), new_uuid(), format_instant(NOW), format_instant(NOW), status),
        ).lastrowid
        c.execute(
            "INSERT INTO run_sessions (run_id, session_id, from_line, to_line) VALUES (?, ?, 0, 5)",
            (run, sid),
        )
    return c


def seeded(conn: sqlite3.Connection) -> list[Section]:
    return review(conn, CLOCK, UTC)


# --- frontmatter and permissions ---


def test_frontmatter_user_only_main_context() -> None:
    meta, _ = split()
    assert meta["name"] == "memory-review"
    assert meta["disable-model-invocation"] == "true"  # the user's command, not Claude's
    assert "context" not in meta  # main context: the user answers each item
    assert "agent" not in meta
    assert "/memory-review" in meta["description"]
    assert "proactively" not in meta["description"].lower()


def test_allowed_tools_are_exactly_these() -> None:
    assert set(allowed()) == {
        tool_name("fix"),
        "Bash(memjoin profile)",
        "Bash(memjoin review:*)",
        "Bash(memjoin requeue:*)",
        "Bash(memjoin export)",
    }
    assert len(allowed()) == len(set(allowed()))


def test_bash_permissions_match_the_commands_used() -> None:
    patterns = {
        t[len("Bash(") : -1].removesuffix(":*"): t.endswith(":*)")
        for t in allowed()
        if t.startswith("Bash(")
    }
    used = {" ".join(c.split()[:2]) for c in commands()}
    assert used == set(patterns)  # no unused permission, no unapproved command
    for command in commands():
        prefix = " ".join(command.split()[:2])
        if not patterns[prefix]:  # exact-match permission: no arguments allowed
            assert command == prefix, command


def test_the_body_names_no_other_tool() -> None:
    text = body()
    assert "remember" not in text
    assert "memjoin forget" not in text
    assert not re.search(r"\bRead\b", text)
    assert "`fix`" in text


# --- the commands are real ---


def test_every_command_parses_with_the_real_cli(tmp_path: Path) -> None:
    """Parse only: an empty home stops every valid command at "not set up" before it runs."""
    found = commands()
    assert len(found) >= 5
    for command in found:
        code, err = run_cli(tmp_path / "empty", command)
        assert code == 1, command
        assert "not set up" in err, command
    assert not (tmp_path / "empty").exists()  # nothing ran


@pytest.mark.parametrize("command", ["memjoin reveiw", "memjoin review --page 0"])
def test_the_command_check_rejects_a_bad_command(tmp_path: Path, command: str) -> None:
    assert run_cli(tmp_path / "empty", command)[0] == 2


# --- the fix table matches the tool ---


def names(cell: str) -> set[str]:
    return set(re.findall(r"`(\w+)`", cell))


def fix_table() -> dict[str, tuple[set[str], set[str], str]]:
    """action -> (takes, needs, the answer it is for)."""
    lines = [line for line in body().splitlines() if line.startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header == ["answer", "action", "takes", "needs"]
    table = {}
    for line in lines[2:]:
        answer, action, takes, needs = (c.strip() for c in line.strip("|").split("|"))
        table[action.strip("`")] = (names(takes), names(needs), flat(answer))
    return table


def test_the_fix_table_matches_the_tools_argument_rules() -> None:
    table = fix_table()
    assert set(table) == {"confirm", "end", "correct", "retract", "revert"}  # not `link`
    for action, (takes, needs, _) in table.items():
        assert action in ARGUMENTS, action
        assert (takes, needs) == ARGUMENTS[action], action


def test_revert_only_on_an_explicit_request() -> None:
    assert "explicitly asks" in fix_table()["revert"][2]
    assert "explicitly asks" in block_with("runs, last")


# --- tied to what core prints ---


def test_every_section_core_prints_has_its_rule(conn: sqlite3.Connection) -> None:
    titles = [s.title for s in seeded(conn)]
    assert titles == [
        "check?",
        "unsure",
        "runs, last 7 days",
        "sessions to requeue",
        "other facts",
        "stats",
    ]  # the seed covers every section, so this can't shrink
    headings = re.findall(r"^### (.+)$", body(), re.MULTILINE)
    assert headings == titles


def test_the_sensitive_line_matches_core(conn: sqlite3.Connection) -> None:
    hidden = [ln for s in seeded(conn) for ln in s.lines if "sensitive" in ln]
    assert len(hidden) == 1
    example = re.sub(r"^f\d+", "f12", hidden[0])
    assert f"`{example}`" in body()
    rule = block_with(example)
    assert "never read" in rule
    assert "by id" in rule
    assert "keep it to the id" in rule


def test_the_page_header_matches_core() -> None:
    many = [Section("other facts", tuple(f"f{i} fact number {i} " * 6 for i in range(200)))]
    rendered = pages(many)
    assert len(rendered) >= 2
    header = rendered[0].splitlines()[0]
    template = re.sub(r"/\d+$", "/M", header)
    assert template != header
    assert f"`{template}`" in body()
    rule = block_with("--page")
    assert "i < m" in rule
    assert "last page" in rule


def test_the_run_hint_matches_core() -> None:
    hint = Origin(7, ((RecordKind.FACT, 13), (RecordKind.EPISODE, 3))).render()
    assert f"`· {hint}`" in body()
    assert "on the list" in block_with(hint)


def test_requeue_only_on_yes() -> None:
    assert "says yes" in block_with("memjoin requeue s")


# --- the review's rules ---


def test_a_skipped_item_changes_nothing() -> None:
    rule = block_with("A skipped item")
    assert "changes nothing" in rule
    assert "silence" in rule
    assert "only a clear answer counts" in rule
    assert "one item at a time" in rule
    assert "every line is its own item" in rule  # also within a section (fix 17d)
    assert "together" not in flat(body())  # nothing invites grouping lines
    assert "`stop`" in body()


def test_only_the_users_own_words() -> None:
    rule = block_with("own words")
    assert "never guess" in rule


def test_export_once_at_the_end_only_if_something_was_written() -> None:
    text = body()
    at = text.index("`memjoin export`")
    assert at > text.index("### stats")  # after the list
    rule = block_with("`memjoin export`")
    assert "once" in rule
    assert "if anything was written" in rule
    assert "after the last `fix`" in rule
    assert "summary" in rule


def test_the_card_is_shown_first() -> None:
    text = body()
    assert text.index("`memjoin profile`") < text.index("`memjoin review`")


# --- size and removability ---


def test_the_skill_stays_small() -> None:
    assert HeuristicTokenCounter().count(body()) <= MAX_BODY_TOKENS


def test_nothing_else_depends_on_the_skill() -> None:
    """Design: removing the skill leaves every other test green."""
    this = Path(__file__).resolve()
    for folder in (ROOT / "src", ROOT / "tests", PLUGIN):
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".md", ".json"}:
                continue
            if path.resolve() in (this, SKILL.resolve()):
                continue
            assert "skills/memory-review" not in path.read_text(encoding="utf-8"), path
