"""The retrieval part of eval-0 (docs/plans/eval-0.md): questions against a seeded database,
scored on the records shown, not on text.

- **push** questions call `build_push` directly with nothing already seen (no session, so the
  injection log and the seen-set subtraction of `prompt_push` are not exercised; a test pins
  that both give the same records), production thresholds.
- **recall** questions call `recall_index` (its own, looser thresholds).
- A forbidden ref counts as shown: for push, when shown at all; for recall, when the record's
  first line lacks a `past (to …)` label (so `check?` and `upcoming` count as shown as live).
- Expected and forbidden records are named by seed name, never by display id; a query may
  hold `{name}`, replaced by the record's display id (to ask `recall` for ids).
- Push questions need distinctive words: a word most seed records share is no clear
  match, so it pushes nothing (the production threshold). A `nothing` question must not
  pass only for that reason.
"""

import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, tzinfo
from typing import Any, Literal

from memjoin.core.clock import Clock
from memjoin.core.knowledge import Knowledge
from memjoin.core.memory import Memory
from memjoin.core.push import MAX_BUDGET, build_push
from memjoin.core.query import build_query
from memjoin.core.recall import recall_index
from memjoin.core.search import make_search

Path_ = Literal["push", "recall"]

LANGUAGES = ("en", "da")
RECALL_TOKENS = 400  # recall's default max_tokens
_PAST = " past (to "
_FIELDS = {
    "id",
    "path",
    "query",
    "cwd",
    "scope",
    "at",
    "expect",
    "forbid",
    "nothing",
    "budget",
    "held_out",
}
_REQUIRED = {"id", "path", "query"}
_PLACEHOLDER = re.compile(r"[{]([^{}]+)[}]")


def placeholders(query: str) -> list[str]:
    """Seed names written `{name}` in a query; they become display ids when asked."""
    return _PLACEHOLDER.findall(query)


@dataclass(frozen=True)
class Question:
    id: str
    path: Path_
    query: str
    cwd: str | None = None
    scope: str = "all"
    at: date | None = None
    expect: tuple[str, ...] = ()
    forbid: tuple[str, ...] = ()
    nothing: bool = False
    budget: int | None = None  # push budget or recall max_tokens; None = the default
    held_out: bool = False  # never used while tuning search or the seed (owner, 2026-11-17)


@dataclass(frozen=True)
class Result:
    question: Question
    shown: tuple[str, ...]  # seed names (or raw refs not in the seed) shown, in order
    missing: tuple[str, ...]
    noise: tuple[str, ...]
    forbidden_shown: tuple[str, ...]
    tokens: int
    truncated: bool

    @property
    def hit(self) -> bool:
        return not self.missing

    @property
    def nothing_ok(self) -> bool:
        return not self.question.nothing or not self.shown

    @property
    def passed(self) -> bool:
        return self.hit and self.nothing_ok and not self.forbidden_shown


@dataclass(frozen=True)
class Summary:
    questions: int
    hit_rate: float | None  # over questions with an expectation; None when there are none
    nothing_rate: float | None  # over `nothing` questions; None when there are none
    forbidden: int
    mean_noise: float
    tokens: int
    max_tokens: int
    failed: tuple[str, ...] = field(default=())


def _date(value: object, where: str) -> date:
    """A question's `at`: a TOML date (`at = 2026-11-01`) or one as text; anything else, a
    datetime included, is refused (wave 2, A6.16: a TOML date reached `fromisoformat`)."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError(f"{where}: at {value!r} is not a date")


def parse_questions(data: Mapping[str, Any], names: Sequence[str]) -> list[Question]:
    """The `[[question]]` tables of a questions file; any mistake is a ValueError naming it."""
    unknown = set(data) - {"question", "_about"}
    if unknown:
        raise ValueError(f"unknown keys in the questions file: {', '.join(sorted(unknown))}")
    known, ids = set(names), set[str]()
    questions = []
    for raw in data.get("question", []):
        qid = raw.get("id")
        where = f"question {qid!r}"
        missing, extra = _REQUIRED - set(raw), set(raw) - _FIELDS
        if missing:
            raise ValueError(f"{where}: missing {', '.join(sorted(missing))}")
        if extra:
            raise ValueError(f"{where}: unknown {', '.join(sorted(extra))}")
        if qid in ids:
            raise ValueError(f"{where}: the id is used twice")
        ids.add(qid)
        path = raw["path"]
        if path not in ("push", "recall"):
            raise ValueError(f"{where}: path {path!r} (push or recall)")
        if path == "recall" and "cwd" in raw:
            raise ValueError(f"{where}: cwd is for push questions only")
        at = None
        if "at" in raw:
            if path != "recall":
                raise ValueError(f"{where}: at is for recall questions only")
            at = _date(raw["at"], where)
        expect, forbid = tuple(raw.get("expect", ())), tuple(raw.get("forbid", ()))
        for name in (*expect, *forbid, *placeholders(raw["query"])):
            if name not in known:
                raise ValueError(f"{where}: {name!r} is not a seed name")
        if raw.get("nothing") and expect:
            raise ValueError(f"{where}: a nothing question expects no records")
        held_out = raw.get("held_out", False)
        if type(held_out) is not bool:
            raise ValueError(f"{where}: held_out is true or false")
        if not (expect or forbid or raw.get("nothing")):
            raise ValueError(f"{where}: no expect, forbid or nothing: it would always pass")
        questions.append(
            Question(
                qid,
                path,
                raw["query"],
                cwd=raw.get("cwd"),
                scope=raw.get("scope", "all"),
                at=at,
                expect=expect,
                forbid=forbid,
                nothing=bool(raw.get("nothing", False)),
                budget=raw.get("budget"),
                held_out=held_out,
            )
        )
    return questions


def run(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    questions: Sequence[Question],
    refs: Mapping[str, str],
) -> list[Result]:
    names = {ref: name for name, ref in refs.items()}
    return [_ask(conn, clock, zone, q, names, refs) for q in questions]


def _ask(
    conn: sqlite3.Connection,
    clock: Clock,
    zone: tzinfo | None,
    q: Question,
    names: Mapping[str, str],
    refs: Mapping[str, str],
) -> Result:
    query = _PLACEHOLDER.sub(lambda m: refs[m[1]], q.query)
    if q.path == "push":
        pushed = build_push(
            Memory(conn, clock, zone),
            make_search(conn, careful=True),
            build_query(query, LANGUAGES),
            cwd=q.cwd,
            seen=(),
            budget=MAX_BUDGET if q.budget is None else q.budget,
            knowledge=Knowledge(conn, clock),
        )
        shown_refs, tokens, truncated = pushed.refs, pushed.tokens, pushed.truncated
        live = set(shown_refs)
    else:
        found = recall_index(
            conn,
            clock,
            zone,
            query=query,
            scope=q.scope,
            at=q.at,
            languages=LANGUAGES,
            max_tokens=RECALL_TOKENS if q.budget is None else q.budget,
        )
        shown_refs, tokens, truncated = found.refs, found.tokens, found.truncated
        live = {r for r in shown_refs if not _past(found.text, r)}
    shown = tuple(names.get(r, r) for r in shown_refs)
    live_names = {names.get(r, r) for r in live}
    return Result(
        q,
        shown=shown,
        missing=tuple(n for n in q.expect if n not in shown),
        noise=tuple(n for n in shown if n not in q.expect and n not in q.forbid),
        forbidden_shown=tuple(n for n in q.forbid if n in live_names),
        tokens=tokens,
        truncated=truncated,
    )


def _past(text: str, ref: str) -> bool:
    """Whether the record's first line (it starts with its ref) carries a `past (to …)` label."""
    first = next((line for line in text.splitlines() if line.startswith(f"{ref} ")), "")
    return _PAST in first


def summary(results: Sequence[Result]) -> Summary:
    expecting = [r for r in results if r.question.expect]
    quiet = [r for r in results if r.question.nothing]
    tokens = [r.tokens for r in results]
    return Summary(
        questions=len(results),
        hit_rate=sum(r.hit for r in expecting) / len(expecting) if expecting else None,
        nothing_rate=sum(r.nothing_ok for r in quiet) / len(quiet) if quiet else None,
        forbidden=sum(len(r.forbidden_shown) for r in results),
        mean_noise=sum(len(r.noise) for r in results) / len(results) if results else 0.0,
        tokens=sum(tokens),
        max_tokens=max(tokens, default=0),
        failed=tuple(r.question.id for r in results if not r.passed),
    )


def _share(results: Sequence[Result]) -> str:
    passed = sum(r.passed for r in results)
    return f"{passed} of {len(results)} ({_rate(passed / len(results) if results else None)})"


def _set_line(name: str, results: Sequence[Result]) -> str:
    passed = sum(r.passed for r in results)
    rate = _rate(passed / len(results) if results else None)
    return f"{name} ({len(results)}): passed {passed} ({rate})"


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _detail(r: Result) -> str:
    parts = []
    if r.missing:
        parts.append(f"missing: {', '.join(r.missing)}")
    if r.forbidden_shown:
        parts.append(f"forbidden shown: {', '.join(r.forbidden_shown)}")
    if not r.nothing_ok:
        parts.append(f"expected nothing, got: {', '.join(r.shown)}")
    if r.noise:
        parts.append(f"noise: {', '.join(r.noise)}")
    if r.truncated:
        parts.append("truncated")
    return "; ".join(parts)


def report(results: Sequence[Result], *, card_tokens: int, meta: Mapping[str, str]) -> str:
    """Markdown: the meta line, the scores, then one row per question, failures first."""
    s = summary(results)
    lines = [
        "# eval-0 retrieval",
        "",
        f"{meta.get('date', '?')} · sha {meta.get('sha', 'unknown')} · single deterministic run "
        f"(clock fixed at {meta.get('clock', '?')}, fixed zone; push via build_push with nothing "
        "seen, recall via recall_index)",
        "",
        f"questions: {s.questions} · passed: {_share(results)} · "
        f"hit rate: {_rate(s.hit_rate)} · nothing ok: {_rate(s.nothing_rate)} · "
        f"forbidden shown: {s.forbidden} · mean noise: {s.mean_noise:.2f}",
        f"card tokens: {card_tokens}",
        f"push/recall tokens: total {s.tokens}, max {s.max_tokens}",
    ]
    kept = [r for r in results if r.question.held_out]
    if kept:  # held-out questions never tune the search or the seed, so they score apart
        main = [r for r in results if not r.question.held_out]
        lines += [_set_line("main", main), _set_line("held out", kept)]
    lines += [
        "",
        "| question | path | set | result | tokens | detail |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: r.passed):  # stable: failures first, file order kept
        verdict = "pass" if r.passed else "FAIL"
        group = "held out" if r.question.held_out else "main"
        lines.append(
            f"| {r.question.id} | {r.question.path} | {group} | {verdict} | {r.tokens} "
            f"| {_detail(r)} |"
        )
    return "\n".join(lines) + "\n"
