"""`fix … revert` for a consolidation run, and the run hint on `correct` / `retract`
(design chunk 9, "That fact is wrong")."""

import io
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from change_lists import summarised
from memjoin.adapters.cli.main import main as cli
from memjoin.adapters.mcp import server as server_module
from memjoin.adapters.mcp.server import build_server
from memjoin.core.apply import Applier
from memjoin.core.batch import BatchBuilder
from memjoin.core.clock import FixedClock, format_instant
from memjoin.core.db import connect
from memjoin.core.errors import InvalidOperation
from memjoin.core.ids import RecordKind
from memjoin.core.knowledge import Knowledge
from memjoin.core.knowledge_fix import (
    merge_concepts,
    retract_evidence,
    retract_relation,
    state_level,
)
from memjoin.core.memory import Category, Memory, Provenance, Source
from memjoin.core.requests import OUTPUT_CAP, with_hint
from memjoin.core.revert import Reverter, origin
from memjoin.core.sessions import Sessions, StartSource
from memjoin.core.tokens import HeuristicTokenCounter

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
CWD = "/home/example/plot-app"
FACT = RecordKind.FACT


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def home(tmp_path: Path) -> Path:
    h = tmp_path / "memory"
    out = io.StringIO()
    cli(["init"], stdout=out, stderr=out, env={"MEMORY_HOME": str(h)}, now=NOW, cwd="/x", git=None)
    return h


@pytest.fixture
async def client(home: Path) -> AsyncIterator[Client]:
    async with Client(build_server({"MEMORY_HOME": str(home)}, FixedClock(NOW))) as c:
        yield c


def db(home: Path) -> sqlite3.Connection:
    return connect(home / "memory.db")


def consolidate(home: Path, ext_id: str, *changes: dict[str, Any]) -> int:
    """A finished session batched and applied as the consolidator would; the run id."""
    conn = db(home)
    clock = FixedClock(NOW)
    transcripts = home / "transcripts"
    transcripts.mkdir(exist_ok=True)
    Sessions(conn, clock).start(ext_id, cwd=CWD, transcript_src=None, source=StartSource.STARTUP)
    line = {"type": "user", "origin": {"kind": "human"}, "message": {"content": "I use R"}}
    (transcripts / f"{ext_id}.jsonl").write_bytes((json.dumps(line) + "\n").encode("utf-8"))
    conn.execute(
        "UPDATE sessions SET status = 'pending', ended_at = ?, copied_at = ? WHERE ext_id = ?",
        (format_instant(NOW), format_instant(NOW), ext_id),
    )
    session = conn.execute("SELECT id FROM sessions WHERE ext_id = ?", (ext_id,)).fetchone()[0]
    batch = BatchBuilder(conn, clock, transcripts).next([])
    assert batch is not None
    items = [{"ref": f"s{session}#0"} | c for c in changes]
    text = json.dumps({"run": f"r{batch.run_id}", "changes": summarised(batch, items)})
    report = Applier(conn, clock, transcripts).apply(batch.run_id, text)
    assert report.rejected == [], report.rejected
    conn.close()
    return batch.run_id


def add_fact(text: str) -> dict[str, Any]:
    return {
        "op": "add_fact",
        "text": text,
        "category": "tooling",
        "source": "stated",
        "evidence": "said so",
    }


def fact_id(home: Path, text: str) -> int:
    with closing(db(home)) as conn:
        return int(conn.execute("SELECT id FROM facts WHERE text = ?", (text,)).fetchone()[0])


def state(home: Path) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    with closing(db(home)) as conn:
        events = [tuple(r) for r in conn.execute("SELECT * FROM record_events ORDER BY id")]
        runs = [tuple(r) for r in conn.execute("SELECT * FROM consolidation_runs ORDER BY id")]
        sessions = [tuple(r) for r in conn.execute("SELECT * FROM sessions ORDER BY id")]
    return events, runs, sessions


async def fix(client: Client, **args: Any) -> tuple[bool, str]:
    result = await client.call_tool("fix", args)
    return bool(result.is_error), "".join(getattr(p, "text", "") for p in result.content)


# --- revert ---


@pytest.mark.anyio
async def test_revert_a_done_run(client: Client, home: Path) -> None:
    run = consolidate(home, "a", add_fact("Uses R"), add_fact("Uses Git"))
    error, text = await fix(client, id=f"r{run}", action="revert")
    assert not error
    assert text == (
        f"reverted r{run} · 2 retracted, 1 summary cleared · s1 on hold"
        f" until memjoin requeue r{run}"
    )
    conn = db(home)
    assert conn.execute("SELECT status FROM consolidation_runs").fetchone()[0] == "reverted"
    statuses = {r[0] for r in conn.execute("SELECT record_status FROM facts")}
    assert statuses == {"retracted"}
    reasons = {
        r[0] for r in conn.execute("SELECT reason FROM record_events WHERE action = 'retracted'")
    }
    assert reasons == {f"run r{run} reverted"}
    assert not conn.in_transaction
    conn.close()


@pytest.mark.anyio
async def test_a_refused_revert_changes_nothing(client: Client, home: Path) -> None:
    run = consolidate(home, "a", add_fact("Uses R"))
    f = fact_id(home, "Uses R")
    assert not (await fix(client, id=f"f{f}", action="correct", text="Uses R 4", reason="version"))[
        0
    ]
    before = state(home)
    error, text = await fix(client, id=f"r{run}", action="revert")
    assert error
    assert f"f{f}" in text
    assert state(home) == before


@pytest.mark.anyio
async def test_revert_needs_a_done_run(client: Client, home: Path) -> None:
    run = consolidate(home, "a", add_fact("Uses R"))
    error, text = await fix(client, id="r999", action="revert")
    assert error
    assert "no run r999" in text
    assert not (await fix(client, id=f"r{run}", action="revert"))[0]
    before = state(home)
    error, text = await fix(client, id=f"r{run}", action="revert")
    assert error
    assert "reverted" in text
    assert state(home) == before


@pytest.mark.anyio
@pytest.mark.parametrize("extra", [{"text": "x"}, {"at": "2026-10"}, {"reason": "bad run"}])
async def test_revert_takes_no_other_arguments(
    client: Client, home: Path, extra: dict[str, str]
) -> None:
    run = consolidate(home, "a", add_fact("Uses R"))
    before = state(home)
    error, text = await fix(client, id=f"r{run}", action="revert", **extra)
    assert error
    assert "revert doesn't take" in text
    assert state(home) == before


@pytest.mark.anyio
@pytest.mark.parametrize("ref", ["f1", "e1"])
async def test_revert_needs_a_run_id(client: Client, home: Path, ref: str) -> None:
    consolidate(home, "a", add_fact("Uses R"))
    before = state(home)
    error, text = await fix(client, id=ref, action="revert")
    assert error
    assert "revert takes a run id like r7" in text
    assert state(home) == before


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "args"), [("retract", {"reason": "x"}), ("confirm", {}), ("end", {})]
)
async def test_a_run_can_only_be_reverted(
    client: Client, home: Path, action: str, args: dict[str, str]
) -> None:
    run = consolidate(home, "a", add_fact("Uses R"))
    before = state(home)
    error, text = await fix(client, id=f"r{run}", action=action, **args)
    assert error
    assert f"a run (r{run}) can only be reverted" in text
    assert state(home) == before


@pytest.mark.anyio
@pytest.mark.parametrize("ref", ["r0", "R1", "r01", "r", "r-1", " r1", "r1 ", "r1.0"])
async def test_bad_run_ids(client: Client, home: Path, ref: str) -> None:
    consolidate(home, "a", add_fact("Uses R"))
    before = state(home)
    error, text = await fix(client, id=ref, action="revert")
    assert error
    assert "Traceback" not in text
    assert state(home) == before


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("ref", "action"),
    [("r99999999999999999999", "revert"), ("f99999999999999999999", "retract")],
)
async def test_ids_above_sqlite_max_are_clean_errors(
    client: Client, home: Path, ref: str, action: str
) -> None:
    consolidate(home, "a", add_fact("Uses R"))
    before = state(home)
    extra = {} if action == "revert" else {"reason": "wrong"}
    error, text = await fix(client, id=ref, action=action, **extra)
    assert error
    assert "display id" in text
    assert "internal error" not in text
    assert state(home) == before


# --- the run hint ---


@pytest.mark.anyio
async def test_retract_names_the_run_and_what_else_it_saved(client: Client, home: Path) -> None:
    run = consolidate(home, "a", add_fact("Uses R"), add_fact("Uses Git"), add_fact("Uses Make"))
    r, git, make = (fact_id(home, t) for t in ("Uses R", "Uses Git", "Uses Make"))
    with closing(db(home)) as conn:
        expected = origin(conn, FACT, r)
    assert expected is not None
    error, text = await fix(client, id=f"f{r}", action="retract", reason="never used it")
    assert not error
    assert text == f"retracted f{r} · from r{run}, which also saved f{git}, f{make}"
    assert text.endswith(expected.render())  # computed as before the write


@pytest.mark.anyio
async def test_correct_names_the_run(client: Client, home: Path) -> None:
    run = consolidate(home, "a", add_fact("Uses R"), add_fact("Uses Git"))
    r, git = fact_id(home, "Uses R"), fact_id(home, "Uses Git")
    error, text = await fix(client, id=f"f{r}", action="correct", text="Uses R 4", reason="version")
    assert not error
    new = fact_id(home, "Uses R 4")
    assert text == f"corrected f{r} → f{new} · from r{run}, which also saved f{git}"


@pytest.mark.anyio
async def test_many_others_are_counted(client: Client, home: Path) -> None:
    names = [f"Uses tool{i}" for i in range(8)]
    consolidate(home, "a", *(add_fact(n) for n in names))
    first = fact_id(home, names[0])
    _, text = await fix(client, id=f"f{first}", action="retract", reason="no")
    assert text.endswith(" +2")
    assert text.count(", f") == 4  # five ids shown


@pytest.mark.anyio
async def test_no_hint_without_a_run(client: Client, home: Path) -> None:
    with closing(db(home)) as conn:
        f = (
            Memory(conn, FixedClock(NOW))
            .add_fact(
                "Uses R", Category.TOOLING, provenance=Provenance(Source.STATED), confidence=0.9
            )
            .fact.id
        )
    assert await fix(client, id=f"f{f}", action="retract", reason="no") == (
        False,
        f"retracted f{f}",
    )


@pytest.mark.anyio
async def test_nothing_else_left(client: Client, home: Path) -> None:
    run = consolidate(home, "a", add_fact("Uses R"), add_fact("Uses Git"))
    r, git = fact_id(home, "Uses R"), fact_id(home, "Uses Git")
    assert not (await fix(client, id=f"f{git}", action="retract", reason="no"))[0]
    assert await fix(client, id=f"f{r}", action="retract", reason="no") == (
        False,
        f"retracted f{r} · from r{run}",
    )


@pytest.mark.anyio
async def test_end_and_confirm_have_no_hint(client: Client, home: Path) -> None:
    consolidate(home, "a", add_fact("Uses R"), add_fact("Uses Git"))
    r = fact_id(home, "Uses R")
    assert await fix(client, id=f"f{r}", action="confirm") == (False, f"confirmed f{r}")
    assert await fix(client, id=f"f{r}", action="end") == (
        False,
        f"ended f{r} (no longer true from 2026-11-01)",
    )


@pytest.mark.anyio
async def test_a_failed_fix_has_no_hint(client: Client, home: Path) -> None:
    consolidate(home, "a", add_fact("Uses R"), add_fact("Uses Git"))
    r = fact_id(home, "Uses R")
    assert not (await fix(client, id=f"f{r}", action="retract", reason="no"))[0]
    before = state(home)
    error, text = await fix(client, id=f"f{r}", action="retract", reason="again")
    assert error
    assert "from r" not in text
    assert state(home) == before


def test_the_hint_is_dropped_whole_when_over_the_cap() -> None:
    counter = HeuristicTokenCounter()
    hint = "from r7, which also saved f13, f14"
    assert with_hint("retracted f12", hint) == f"retracted f12 · {hint}"
    assert with_hint("retracted f12", None) == "retracted f12"
    long = "corrected " + "x" * 300
    assert with_hint(long, hint) == long  # capped later, with the truncation flag
    assert counter.count(f"{long} · {hint}") > OUTPUT_CAP


@pytest.mark.anyio
async def test_schema_and_docs_mention_revert(client: Client) -> None:
    tool = next(t for t in (await client.list_tools()).tools if t.name == "fix")
    action = tool.input_schema["properties"]["action"]
    assert set(action.get("enum") or action["anyOf"][0]["enum"]) == {
        "link",
        "confirm",
        "end",
        "correct",
        "retract",
        "revert",
        "merge",
    }
    assert tool.description is not None
    assert "revert" in tool.description
    assert "r7" in tool.description
    assert "also saved" in tool.description
    assert "`revert`" in server_module.INSTRUCTIONS
    assert "explicitly" in server_module.INSTRUCTIONS


def test_reverter_is_atomic_on_refusal(home: Path) -> None:
    run = consolidate(home, "a", add_fact("Uses R"), add_fact("Uses Git"))
    conn = db(home)
    git = fact_id(home, "Uses Git")
    Memory(conn, FixedClock(NOW)).retract(
        FACT, git, provenance=Provenance(Source.STATED), reason="no"
    )
    before = state(home)
    with pytest.raises(InvalidOperation, match=f"f{git}"):
        Reverter(conn, FixedClock(NOW), home / "transcripts").revert(run)
    assert not conn.in_transaction
    conn.close()
    assert state(home) == before


@pytest.mark.anyio
async def test_an_episode_gets_the_hint_too(client: Client, home: Path) -> None:
    episode = {
        "op": "add_episode",
        "kind": "project",
        "title": "plot app",
        "label": "new1",
        "source": "stated",
        "evidence": "said so",
    }
    run = consolidate(home, "a", episode, add_fact("Uses R"))
    with closing(db(home)) as conn:
        e = int(conn.execute("SELECT id FROM episodes").fetchone()[0])
    r = fact_id(home, "Uses R")
    assert await fix(client, id=f"e{e}", action="retract", reason="no such project") == (
        False,
        f"retracted e{e} · from r{run}, which also saved f{r}",
    )


@pytest.mark.anyio
async def test_revert_is_logged_but_its_events_belong_to_the_run(home: Path) -> None:
    run = consolidate(home, "old", add_fact("Uses R"))
    conn = db(home)
    now = Sessions(conn, FixedClock(NOW)).start(
        "now", cwd=CWD, transcript_src=None, source=StartSource.STARTUP
    )
    conn.close()
    e = {"MEMORY_HOME": str(home), "CLAUDE_CODE_SESSION_ID": "now"}
    async with Client(build_server(e, FixedClock(NOW))) as c:
        error, text = await fix(c, id=f"r{run}", action="revert")
    assert not error
    with closing(db(home)) as conn:
        linked = {r[0] for r in conn.execute("SELECT session_id FROM record_events")}
        logged = [
            tuple(r)
            for r in conn.execute(
                "SELECT session_id, source, tokens, chars, refs FROM injection_log "
                "WHERE source = 'tool:fix'"
            )
        ]
    assert now.id not in linked
    tokens = HeuristicTokenCounter().count(text)
    assert logged == [(now.id, "tool:fix", tokens, len(text), json.dumps([f"r{run}"]))]


# --- concepts, evidence, relations (slice 4 cycle 14) ---


def knowledge(home: Path) -> dict[str, int]:
    """statistics: std dev heard_of; t-test can_apply, requiring std dev."""
    with closing(db(home)) as conn:
        kn = Knowledge(conn, FixedClock(NOW))
        d = kn.find_or_add_domain("statistics", provenance=Provenance(Source.STATED)).id
        ids: dict[str, int] = {}
        for name, level in (("sd", "heard_of"), ("t", "can_apply")):
            c = kn.find_or_add_concept(
                {"sd": "std dev", "t": "t-test"}[name], d, provenance=Provenance(Source.STATED)
            ).id
            ids[name] = c
            ids[f"v_{name}"] = kn.add_evidence(
                c,
                "shown",
                level,
                note="used it",
                writer="consolidator",
                provenance=Provenance(Source.OBSERVED),
            ).id
        ids["l"] = kn.relate(
            ids["t"], "requires", ids["sd"], source="model", provenance=Provenance(Source.STATED)
        ).id
        return ids


def logged_refs(home: Path) -> list[list[str]]:
    with closing(db(home)) as conn:
        rows = conn.execute("SELECT refs FROM injection_log WHERE source = 'tool:fix' ORDER BY id")
        return [json.loads(r[0]) for r in rows]


def open_fix_session(home: Path) -> dict[str, str]:
    with closing(db(home)) as conn:
        Sessions(conn, FixedClock(NOW)).start(
            "k", cwd=CWD, transcript_src=None, source=StartSource.STARTUP
        )
    return {"MEMORY_HOME": str(home), "CLAUDE_CODE_SESSION_ID": "k"}


@pytest.mark.anyio
async def test_fix_states_a_concept_level(home: Path) -> None:
    i = knowledge(home)
    async with Client(build_server(open_fix_session(home), FixedClock(NOW))) as c:
        error, text = await fix(
            c, id=f"c{i['t']}", action="correct", text="understands", reason="I only follow it"
        )
    assert not error, text
    assert text.startswith(f"c{i['t']} t-test: said understands (v")
    assert text.endswith("· level can_apply → understands")
    new = text.split("(v")[1].split(")")[0]
    assert logged_refs(home) == [[f"c{i['t']}", f"v{new}"]]


@pytest.mark.anyio
async def test_fix_retracts_and_corrects_evidence(home: Path) -> None:
    i = knowledge(home)
    async with Client(build_server(open_fix_session(home), FixedClock(NOW))) as c:
        error, text = await fix(
            c, id=f"v{i['v_t']}", action="correct", text="heard_of", reason="misread"
        )
        assert not error, text
        new = text.split("→ v")[1].split(" ")[0]
        error, again = await fix(c, id=f"v{new}", action="retract", reason="misread again")
    assert not error, again
    assert again.startswith(f"retracted v{new} · c{i['t']} level")
    assert logged_refs(home) == [
        [f"v{i['v_t']}", f"v{new}", f"c{i['t']}"],
        [f"v{new}", f"c{i['t']}"],
    ]


@pytest.mark.anyio
async def test_fix_retracts_a_relation(home: Path) -> None:
    i = knowledge(home)
    async with Client(build_server(open_fix_session(home), FixedClock(NOW))) as c:
        error, text = await fix(c, id=f"l{i['l']}", action="retract", reason="not needed")
    assert not error, text
    assert text == f"retracted l{i['l']} (t-test requires std dev)"
    assert logged_refs(home) == [[f"l{i['l']}"]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("target", "args", "message"),
    [
        ("c", {"action": "correct", "text": "understands"}, "needs reason"),
        ("c", {"action": "confirm"}, "can't"),
        ("c", {"action": "end", "reason": "x"}, "can't"),
        ("c", {"action": "retract", "reason": "x"}, "can't"),
        ("v", {"action": "confirm"}, "can't"),
        ("v", {"action": "end", "reason": "x"}, "can't"),
        ("l", {"action": "correct", "text": "understands", "reason": "x"}, "can't"),
        ("l", {"action": "end", "reason": "x"}, "can't"),
        ("v999", {"action": "retract", "reason": "x"}, "not found"),
        ("l999", {"action": "retract", "reason": "x"}, "not found"),
    ],
)
async def test_fix_refuses_other_knowledge_actions(
    home: Path, client: Client, target: str, args: dict[str, Any], message: str
) -> None:
    i = knowledge(home)
    ref = {"c": f"c{i['t']}", "v": f"v{i['v_t']}", "l": f"l{i['l']}"}.get(target, target)
    error, text = await fix(client, id=ref, **args)
    assert error
    assert message in text


def test_a_run_whose_evidence_was_fixed_cannot_be_reverted(home: Path) -> None:
    domain = {"op": "add_domain", "name": "statistics"}
    evidence = {
        "op": "add_evidence",
        "concept": "t-test",
        "domain": "statistics",
        "kind": "shown",
        "level": "can_apply",
        "note": "ran a t-test",
    }
    relation = {
        "op": "relate",
        "from": "t-test",
        "kind": "requires",
        "to": "std dev",
        "domain": "statistics",
        "source": "model",
    }
    run = consolidate(home, "a", domain, evidence, relation)
    with closing(db(home)) as conn:
        v = conn.execute("SELECT id FROM concept_evidence").fetchone()[0]
        rel = conn.execute("SELECT id FROM concept_relations").fetchone()[0]
        concept = conn.execute("SELECT id FROM concepts WHERE name = 't-test'").fetchone()[0]
        retract_evidence(conn, FixedClock(NOW), v, "misread", session_id=None)
        retract_relation(conn, FixedClock(NOW), rel, "not needed", session_id=None)
        reverter = Reverter(conn, FixedClock(NOW), home / "transcripts")
        with pytest.raises(InvalidOperation, match="undo those changes first") as refused:
            reverter.revert(run)
        assert f"v{v}" in str(refused.value) or "evidence" in str(refused.value)
    with closing(db(home)) as conn:
        other = consolidate(
            home,
            "b",
            domain | {"name": "geodata"},
            evidence | {"domain": "geodata", "concept": "kriging"},
        )
        kriging = conn.execute("SELECT id FROM concepts WHERE name = 'kriging'").fetchone()[0]
        state_level(conn, FixedClock(NOW), kriging, "understands", "said so", session_id=None)
        with pytest.raises(InvalidOperation):
            Reverter(conn, FixedClock(NOW), home / "transcripts").revert(other)
    assert concept


# --- merge a duplicate concept (2026-12-09) ---


@pytest.mark.anyio
async def test_fix_merges_a_concept(home: Path) -> None:
    i = knowledge(home)
    async with Client(build_server(open_fix_session(home), FixedClock(NOW))) as c:
        error, text = await fix(c, id=f"c{i['t']}", action="merge", text=f"c{i['sd']}")
    assert not error, text
    assert text == f"merged c{i['t']} t-test into c{i['sd']} std dev · level heard_of → can_apply"
    assert logged_refs(home) == [[f"c{i['t']}", f"c{i['sd']}"]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("target", "args", "message"),
    [
        ("c", {}, "merge needs text"),
        ("c", {"text": "<sd>", "reason": "same"}, "merge doesn't take reason"),
        ("c", {"text": "<sd>", "at": "2026-12"}, "merge doesn't take at"),
        ("f1", {"text": "<sd>"}, "merge is for concepts (c12)"),
        ("e1", {"text": "<sd>"}, "merge is for concepts (c12)"),
        ("v", {"text": "<sd>"}, "can't take merge"),
        ("l", {"text": "<sd>"}, "can't take merge"),
        ("t1", {"text": "<sd>"}, "can't take merge"),
        ("r1", {"text": "<sd>"}, "can only be reverted"),
        ("c999", {"text": "<sd>"}, "c999 not found"),
        ("c", {"text": "c999"}, "c999 not found"),
    ],
)
async def test_fix_refuses_a_bad_merge(
    home: Path, client: Client, target: str, args: dict[str, str], message: str
) -> None:
    i = knowledge(home)
    ref = {"c": f"c{i['t']}", "v": f"v{i['v_t']}", "l": f"l{i['l']}"}.get(target, target)
    given = {k: f"c{i['sd']}" if v == "<sd>" else v for k, v in args.items()}
    error, text = await fix(client, id=ref, action="merge", **given)
    assert error
    assert message in text


@pytest.mark.anyio
async def test_the_fix_description_names_merge_and_fits(client: Client) -> None:
    tools = {t.name: t.description or "" for t in (await client.list_tools()).tools}
    assert len(tools["fix"]) <= 2048  # the portable limit for a tool description
    assert "merge" in tools["fix"]
    assert "duplicate" in tools["fix"]


def test_a_merge_blocks_the_revert_of_either_run(home: Path) -> None:
    """No unmerge exists yet: a merged concept's run, and its head's run, can't be reverted."""
    domain = {"op": "add_domain", "name": "statistics"}
    evidence = {
        "op": "add_evidence",
        "concept": "t-test",
        "domain": "statistics",
        "kind": "shown",
        "level": "can_apply",
        "note": "ran a t-test",
    }
    old_run = consolidate(home, "a", domain, evidence)
    head_run = consolidate(home, "b", evidence | {"concept": "anova", "note": "ran an anova"})
    with closing(db(home)) as conn:
        clock = FixedClock(NOW)
        old = conn.execute("SELECT id FROM concepts WHERE name = 't-test'").fetchone()[0]
        head = conn.execute("SELECT id FROM concepts WHERE name = 'anova'").fetchone()[0]
        merge_concepts(conn, clock, old, f"c{head}", session_id=None)
        before = conn.execute("SELECT count(*) FROM record_events").fetchone()[0]
        reverter = Reverter(conn, clock, home / "transcripts")
        with pytest.raises(InvalidOperation, match=f"c{old} changed since r{old_run}"):
            reverter.revert(old_run)
        with pytest.raises(
            InvalidOperation, match=f"c{head} holds records added since r{head_run}"
        ):
            reverter.revert(head_run)
        assert conn.execute("SELECT count(*) FROM record_events").fetchone()[0] == before


# --- fix on tasks (slice 5 cycle 14a) ---

TODO = "0190f7e2-9c1a-7c3e-8f00-1a2b3c4d5e6f"


def a_task(home: Path) -> int:
    from memjoin.core.marker import TaskStart
    from memjoin.core.sessions import Sessions, StartSource
    from memjoin.core.tasks import Tasks

    conn = db(home)
    clock = FixedClock(NOW)
    session = Sessions(conn, clock).start(
        "task-s", cwd=CWD, transcript_src=None, source=StartSource.STARTUP
    )
    task = Tasks(conn, clock, None, home / "transcripts").start(
        TaskStart("CSV export", "feature", 45), session_id=session.id
    )
    conn.close()
    return task.task.id


@pytest.mark.anyio
async def test_fix_ends_retracts_and_links_tasks(client: Client, home: Path) -> None:
    t = a_task(home)
    assert await fix(client, id=f"t{t}", action="link", text=TODO) == (
        False,
        f"t{t} linked to to-do {TODO}",
    )
    assert await fix(client, id=f"t{t}", action="end") == (False, f"t{t} done")
    error, text = await fix(client, id=f"t{t}", action="end")
    assert error
    assert f"t{t} is done" in text
    assert await fix(client, id=f"t{t}", action="retract", reason="not a task") == (
        False,
        f"t{t} retracted",
    )
    row = db(home).execute("SELECT status, record_status, todo_uuid FROM tasks").fetchone()
    assert tuple(row) == ("done", "retracted", TODO)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"action": "correct", "text": "x", "reason": "y"}, "a task takes"),
        ({"action": "confirm"}, "a task takes"),
        ({"action": "end", "at": "2026-11-01"}, "doesn't take at"),
        ({"action": "retract"}, "needs reason"),
        ({"action": "link"}, "needs text"),
        ({"action": "link", "text": "nope"}, "uuid"),
    ],
)
async def test_fix_refuses_what_a_task_cant_take(
    client: Client, home: Path, args: dict[str, Any], message: str
) -> None:
    t = a_task(home)
    error, text = await fix(client, id=f"t{t}", **args)
    assert error
    assert message in text


@pytest.mark.anyio
async def test_link_is_for_tasks_only(client: Client, home: Path) -> None:
    consolidate(home, "a", add_fact("Uses R"))
    error, text = await fix(client, id="f1", action="link", text=TODO)
    assert error
    assert "link" in text
