import sqlite3
from datetime import UTC, date, datetime

import pytest

from memjoin.core.clock import FixedClock, local_zone
from memjoin.core.export import export_files
from memjoin.core.ids import new_uuid
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Category, EpisodeKind, Memory, Provenance, Source

NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
ZONE = local_zone("Europe/Copenhagen")
STATED = Provenance(Source.STATED)
FILES = [
    "profile.md",
    "facts.md",
    "knowledge.md",
    "learning.md",
    "time.md",
    "sessions.md",
    "runs.md",
    "sensitive.md",
]


@pytest.fixture
def mem(conn: sqlite3.Connection) -> Memory:
    return Memory(conn, FixedClock(NOW), ZONE)


@pytest.fixture
def kn(conn: sqlite3.Connection) -> Knowledge:
    return Knowledge(conn, FixedClock(NOW))


def export(conn: sqlite3.Connection, card: str = "") -> dict[str, str]:
    return export_files(conn, FixedClock(NOW), ZONE, card=card)


def section(text: str, heading: str) -> str:
    start = text.index(heading)
    rest = text[start + len(heading) :]
    end = rest.find("\n## ")
    return rest if end < 0 else rest[:end]


def test_every_file_in_a_fixed_order(conn: sqlite3.Connection) -> None:
    out = export(conn)
    assert list(out) == FILES
    assert out["profile.md"] == (
        "# Profile\n\nThe card Claude sees at a session start outside any project.\n\n"
        "nothing stored yet\n"
    )
    assert out == export(conn)


def test_profile_is_the_card_verbatim(conn: sqlite3.Connection) -> None:
    card = "memjoin profile · 2026-11-05\n# not a heading\n- not a list\n"
    text = export(conn, card)["profile.md"]
    assert text.endswith("## Card\n\nmemjoin profile · 2026-11-05\n# not a heading\n- not a list\n")


# --- knowledge.md ---------------------------------------------------------------------------


def evidence(kn: Knowledge, concept_id: int, kind: str, level: str | None, note: str) -> int:
    return kn.add_evidence(concept_id, kind, level, note=note, writer="main", provenance=STATED).id


def test_knowledge_domains_concepts_and_relations(conn: sqlite3.Connection, kn: Knowledge) -> None:
    stats = kn.find_or_add_domain("statistics", provenance=STATED)
    empty = kn.find_or_add_domain("biology", provenance=STATED)
    t = kn.find_or_add_concept("t-test", stats.id, provenance=STATED, aliases=["welch test"])
    h = kn.find_or_add_concept("hypothesis testing", stats.id, provenance=STATED)
    a = kn.find_or_add_concept("anova", stats.id, provenance=STATED)
    evidence(kn, t.id, "shown", "can_apply", "ran one")
    wrong = evidence(kn, t.id, "misconception", None, "mixes up paired\nand unpaired")
    fixed = evidence(kn, a.id, "misconception", None, "old mistake")
    kn.resolve_misconception(fixed, provenance=STATED)
    kn.relate(t.id, "requires", h.id, source="stated", provenance=STATED)
    kn.relate(t.id, "related_to", a.id, source="stated", provenance=STATED)
    text = export(conn)["knowledge.md"]
    assert text.index("## Domain: biology") < text.index("## Domain: statistics")
    assert f"## Domain: biology (d{empty.id})\n\n- no concepts" in text
    body = section(text, f"## Domain: statistics (d{stats.id})")
    rows = [line for line in body.split("\n") if line.startswith(("- ", "  - "))]
    assert rows[0].startswith(f"- c{a.id} anova · ")
    assert f"  - related to c{t.id} t-test" in rows
    assert not any("old mistake" in r for r in rows)
    assert f"- c{h.id} hypothesis testing · none · uuid {h.uuid}" in rows
    assert f"  - required by c{t.id} t-test" in rows
    t_line = next(r for r in rows if r.startswith(f"- c{t.id} "))
    assert t_line.startswith(f"- c{t.id} t-test · can_apply · basis shown · confidence ")
    assert "· last evidence 2026-11-05 · aliases welch test · uuid " in t_line
    assert f'  - open misconception v{wrong}: "mixes up paired and unpaired"' in rows
    assert f"  - requires c{h.id} hypothesis testing" in rows
    assert f"  - related to c{a.id} anova" in rows


def test_knowledge_history(conn: sqlite3.Connection, kn: Knowledge) -> None:
    stats = kn.find_or_add_domain("statistics", provenance=STATED)
    c5 = kn.find_or_add_concept("ttest", stats.id, provenance=STATED)
    c8 = kn.find_or_add_concept("students t", stats.id, provenance=STATED)
    c12 = kn.find_or_add_concept("t-test", stats.id, provenance=STATED)
    kn.merge(c5.id, c8.id, provenance=STATED)
    kn.merge(c8.id, c12.id, provenance=STATED)
    gone = kn.find_or_add_concept("p-hacking", stats.id, provenance=STATED)
    kn.retract_concept(gone.id, "not a concept", provenance=STATED)
    old = kn.find_or_add_domain("stats old", provenance=STATED)
    orphan = kn.find_or_add_concept("mean", old.id, provenance=STATED)
    kn.retract_domain(old.id, "duplicate", provenance=STATED)
    history = section(export(conn)["knowledge.md"], "## History")
    assert f"- c{c5.id} ttest · merged into c{c12.id} · uuid " in history
    assert f"- c{c8.id} students t · merged into c{c12.id} · uuid " in history
    assert f'- c{gone.id} p-hacking · retracted: "not a concept" · uuid ' in history
    assert f'- d{old.id} stats old · retracted: "duplicate" · uuid ' in history
    assert f"- c{orphan.id} mean · in retracted d{old.id} · uuid " in history


# --- learning.md ----------------------------------------------------------------------------


def learning_fact(mem: Memory, text: str, key: str | None, **kw: object) -> int:
    added = mem.add_fact(
        text,
        Category.LEARNING,
        provenance=STATED,
        confidence=0.9,
        key=key,
        **kw,  # type: ignore[arg-type]
    )
    return added.fact.id


def test_learning_defaults(conn: sqlite3.Connection) -> None:
    text = export(conn)["learning.md"]
    assert "- outside projects: learn (default)" in text
    assert "- check questions occasional (default)" in text


def test_learning_modes_settings_and_domains(
    conn: sqlite3.Connection, mem: Memory, kn: Knowledge
) -> None:
    stats = kn.find_or_add_domain("statistics", provenance=STATED)
    bio = kn.find_or_add_domain("biology", provenance=STATED)
    plot = mem.add_episode(EpisodeKind.PROJECT, "Plot app", provenance=STATED, path="/p")
    secret = mem.add_episode(
        EpisodeKind.PROJECT, "Walrus diary", provenance=STATED, path="/w", sensitive=True
    )
    glob = learning_fact(mem, "build", "learning.mode")
    proj = learning_fact(mem, "learn", "learning.mode", episode_id=plot.id)
    learning_fact(mem, "build", "learning.mode", episode_id=secret.id)
    order = learning_fact(mem, "example first", "learning.order")
    slow = learning_fact(mem, "slow", "learning.pace", domain_id=stats.id)
    fast = learning_fact(mem, "fast", "learning.pace", domain_id=bio.id)
    out = export(conn)
    text = out["learning.md"]
    assert f"- outside projects: build (f{glob})" in text
    assert f"- project e{plot.id} Plot app: learn (f{proj})" in text
    assert "Walrus" not in text
    assert f"- project e{secret.id} Walrus diary: build" in out["sensitive.md"]
    assert f"order example first (f{order})" in section(text, "## Settings")
    assert "pace" not in section(text, "## Settings")
    assert f"- pace slow (f{slow})" in section(text, f"## Domain: statistics (d{stats.id})")
    assert f"- pace fast (f{fast})" in section(text, f"## Domain: biology (d{bio.id})")
    assert "slow" not in section(text, f"## Domain: biology (d{bio.id})")


def test_a_mode_until_shows_its_end(conn: sqlite3.Connection, mem: Memory) -> None:
    f = learning_fact(mem, "build", "learning.mode")
    mem.correct_fact(f, provenance=STATED, reason="exam", valid_to=date(2026, 12, 1))
    assert "build (f" in export(conn)["learning.md"]
    assert ", until 2026-12-01)" in export(conn)["learning.md"]


# --- time.md --------------------------------------------------------------------------------


def task(conn: sqlite3.Connection, title: str, **kw: object) -> int:
    values: dict[str, object] = {
        "uuid": new_uuid(),
        "title": title,
        "kind": "feature",
        "mode": "build",
        "estimate_min": 45.0,
        "status": "done",
        "started_at": "2026-11-01T09:00:00Z",
        "ended_at": "2026-11-02T10:00:00Z",
        "active_s": 4320,
        "recorded_at": "2026-11-01T09:00:00Z",
    } | kw
    cols = ", ".join(values)
    cur = conn.execute(
        f"INSERT INTO tasks ({cols}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )
    assert cur.lastrowid is not None
    return cur.lastrowid


def test_time_groups_tasks_by_live_project(conn: sqlite3.Connection, mem: Memory) -> None:
    plot = mem.add_episode(EpisodeKind.PROJECT, "Plot app", provenance=STATED, path="/p")
    live = mem.correct_episode(plot.id, provenance=STATED, reason="name", title="Plot tool")
    todo = new_uuid()
    a = task(conn, "CSV export", episode_id=plot.id, todo_uuid=todo)
    b = task(conn, "Read chapter", kind="reading", mode="learn", estimate_min=None)
    c = task(conn, "Refactor", status="active", ended_at=None, active_s=29, episode_id=live.id)
    d = task(conn, "Tiny", status="dropped", active_s=30)
    text = export(conn)["time.md"]
    group = section(text, f"## Tasks: Plot tool (e{live.id})")
    assert (
        f"- t{a} CSV export · feature · build · done · estimate 45 min · measured 72 min"
        f" · 2026-11-01 → 2026-11-02 · to-do {todo} · uuid " in group
    )
    assert (
        f"- t{c} Refactor · feature · build · active · estimate 45 min"
        " · measured so far 0 min · 2026-11-01 → · uuid " in group
    )
    other = section(text, "## Tasks: no project")
    assert f"- t{b} Read chapter · reading · learn · done · no estimate · measured 72 min" in other
    assert f"- t{d} Tiny · feature · build · dropped · estimate 45 min · measured 1 min" in other
    assert text.index(f"## Tasks: Plot tool (e{live.id})") < text.index("## Tasks: no project")


def test_time_says_whose_pace_a_task_measured(conn: sqlite3.Connection) -> None:
    mine = task(conn, "Read chapter", kind="reading", pace="user")
    theirs = task(conn, "CSV export")
    other = section(export(conn)["time.md"], "## Tasks: no project")
    lines = {line.split(" ", 2)[1]: line for line in other.splitlines() if line.startswith("- t")}
    assert lines[f"t{mine}"].endswith(" · pace user")
    assert lines[f"t{theirs}"].endswith(" · pace claude")


def test_time_retracted_and_sensitive_tasks(conn: sqlite3.Connection, mem: Memory) -> None:
    secret = mem.add_episode(
        EpisodeKind.PROJECT, "Walrus diary", provenance=STATED, path="/w", sensitive=True
    )
    todo = new_uuid()
    done = task(conn, "Walrus export", episode_id=secret.id, todo_uuid=todo)
    active = task(conn, "Walrus index", episode_id=secret.id, status="active", ended_at=None)
    dropped = task(conn, "Walrus sort", episode_id=secret.id, status="dropped")
    gone = task(conn, "Walrus joke", episode_id=secret.id, record_status="retracted")
    plain = task(conn, "Not a task", record_status="retracted")
    conn.execute(
        "INSERT INTO record_events (uuid, task_id, action, source, recorded_at, reason)"
        " VALUES (?, ?, 'retracted', 'stated', '2026-11-03T09:00:00Z', 'too small')",
        (new_uuid(), plain),
    )
    out = export(conn)
    assert "alrus" not in out["time.md"]
    assert todo not in out["time.md"]
    for t in (done, active, dropped, gone):
        assert f"- t{t} Walrus" in out["sensitive.md"]
    assert f"## Tasks: Walrus diary (e{secret.id})" in out["sensitive.md"]
    assert f"- t{plain} Not a task · " in section(out["time.md"], "## Retracted tasks")
    assert 'retracted: "too small"' in out["time.md"]


def test_time_calibration(conn: sqlite3.Connection) -> None:
    assert "no factor yet (3 needed)" in export(conn)["time.md"]
    for i in range(3):
        task(conn, f"Feature {i}")
    calibration = section(export(conn)["time.md"], "## Calibration")
    assert "calibration, Claude's pace · 3 finished tasks" in calibration
    assert "feature" in calibration


def test_sensitive_headings_are_unique(conn: sqlite3.Connection, mem: Memory) -> None:
    secret = mem.add_episode(
        EpisodeKind.PROJECT, "Walrus diary", provenance=STATED, path="/w", sensitive=True
    )
    learning_fact(mem, "build", "learning.mode", episode_id=secret.id)
    task(conn, "Walrus export", episode_id=secret.id)
    mem.add_fact("walrus fact", Category.OTHER, provenance=STATED, confidence=0.9, sensitive=True)
    headings = [line for line in export(conn)["sensitive.md"].split("\n") if line.startswith("## ")]
    assert len(headings) == len(set(headings))


def test_a_task_whose_folder_became_a_sensitive_project_goes_to_sensitive(
    conn: sqlite3.Connection, mem: Memory
) -> None:
    """Wave 2, A5.R8 (owner): a task with no project goes by its first span's folder."""
    t = task(conn, "Walrus parser")
    session = conn.execute(
        "INSERT INTO sessions (uuid, ext_id, client, cwd, started_at) "
        "VALUES (?, ?, 'claude-code', '/w/diary', '2026-11-01T09:00:00Z')",
        (new_uuid(), new_uuid()),
    ).lastrowid
    conn.execute(
        "INSERT INTO task_spans (task_id, session_id, started_at, ended_at) "
        "VALUES (?, ?, '2026-11-01T09:00:00Z', '2026-11-01T10:00:00Z')",
        (t, session),
    )
    assert "Walrus parser" in export(conn)["time.md"]
    mem.add_episode(
        EpisodeKind.PROJECT, "diary", provenance=STATED, path="/w/diary", sensitive=True
    )
    out = export(conn)
    assert "alrus" not in out["time.md"]
    assert f"- t{t} Walrus parser" in out["sensitive.md"]
