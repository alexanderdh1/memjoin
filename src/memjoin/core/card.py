"""The core profile ("about the user" card) injected at every SessionStart (design chunk 6).

Generated from the database, never written by hand, and data only: facts in compact keyword
style, no commands. Every line starts with a fixed label; stored text is collapsed to one
line, so a fact can't forge a section.

Visibility (one rule for every fact, episode and notice): never `interest` or `other` facts,
never confidence below 0.6, never past, corrected or retracted records, never anything
sensitive itself or inside a sensitive episode (corrections resolved, ancestors included),
and never another project's records (only a count of the non-sensitive ones).

Budget: a hard cap (default and maximum 1,500 tokens). Items are filled in priority order;
the cut keeps the longest prefix that fits together with a final `… +N more (recall)` line.
Header, the build-mode line and queue/error notices are always kept (they could exceed a tiny
budget; the minimum budget of 100 leaves room for them).

Learning (design chunk 4): the line comes from `learning_settings` for the project here, global
values only (key order, then unkeyed notes), never the `occasional` check-question default and
never a `learning.mode` fact. In build mode there is no learning line, only `mode: build …`.

A project episode never gets a `check?` line: its folder decides whether it shows, and a
project past its expected end still counts as the project here.

Past tasks (phase 4 cycle 12b): the latest 8 calibration samples of the project here, as id,
kind and title, for Claude to name in `like:`; never a time. The rule of the open tasks decides
whose they are, and inside a sensitive project there are none at all.

Open tasks (owner, 2026-11-17): a task with an open span is `open tasks` (its time counts now),
any other active one `paused tasks` (no time in this session until `task tN continue`).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from memjoin.core.ids import RecordKind, display_id
from memjoin.core.knowledge_lines import global_learning
from memjoin.core.learning import LearningSettings, ModeSetting, learning_settings
from memjoin.core.memory import MIN_CONFIDENCE, Category, Episode, EpisodeKind, Fact, Memory
from memjoin.core.records import State
from memjoin.core.render import (
    check_text,
    clean,
    episode_text,
    fact_text,
    project_here,
    ref,
    task_text,
    upcoming_text,
)
from memjoin.core.sessions import QueueStatus
from memjoin.core.task_kinds import TASK_KINDS, Pace, default_pace
from memjoin.core.tokens import HeuristicTokenCounter, TokenCounter, truncate

MAX_BUDGET = 1500
MIN_BUDGET = 100
BUILD_NOTE = "no teaching unless asked"
PAUSED_NOTICE = "memjoin: config.toml unreadable, consolidation paused (memjoin doctor)"
NOT_SET_UP_LINE = (
    "memjoin: not set up on this machine, nothing is remembered; the user runs `memjoin init`"
)
# The same news for the user's own screen: the line above is a fact for Claude.
NOT_SET_UP_NOTICE = "memjoin: not set up on this machine, nothing is remembered; run `memjoin init`"
# A database or schema that can't be read at the start: no card ever comes to count the error,
# so the start says it at once. `{error}` is the error's type only, never its message.
MEMORY_DOWN_LINE = (
    "memjoin: memory could not be read ({error}); no card or records this session; "
    "the user runs `memjoin doctor`"
)
MEMORY_DOWN_NOTICE = "memjoin: memory could not be read ({error}); run `memjoin doctor`"
LABELS = (
    "memjoin",
    "mode",
    "check?",
    "prefs",
    "learning",
    "id",
    "now",
    "project here",
    "tools",
    "goal",
    "upcoming",
    "open tasks",
    "paused tasks",
    "past tasks",
    "…",
)
_HIDDEN_CATEGORIES = {Category.INTEREST, Category.OTHER}
_SHOWN = frozenset({State.CURRENT, State.CHECK, State.UPCOMING})


MAX_OPEN_TASKS = 3
MAX_PAST_TASKS = 8


@dataclass(frozen=True)
class OpenTask:
    """An active task for the card's row 9: the raw estimate only, never a calibrated one or
    the measured time (Claude never sees calibration; owner, 2026-11-05). `episode_id` is the
    project it was started in and wins when set; `folder` is where it started, which finds its
    project when that folder became one only later. `running`: an open span, so its time
    counts now; else it shows as paused."""

    id: int
    title: str
    estimate_min: float | None
    episode_id: int | None
    folder: str | None = None
    running: bool = False


@dataclass(frozen=True)
class PastTask:
    """A calibration sample for the card's last row, for Claude to name in `like:` (phase 4
    cycle 12b): deliberately without a time field, since Claude never sees a measured time.
    `episode_id` and `folder` find its project as an `OpenTask`'s do. `pace` is named on the
    line when it isn't the kind's default (`by:user`), since `like:` keeps only a task of the
    same pace (wave 2, A3.10)."""

    id: int
    kind: str
    title: str
    episode_id: int | None
    folder: str | None = None
    pace: Pace | None = None


@dataclass(frozen=True)
class Card:
    text: str
    tokens: int
    refs: tuple[str, ...]
    truncated: bool


@dataclass(frozen=True)
class _Item:
    label: str
    text: str
    ref: str


def missing_commands_line(missing: Sequence[str]) -> str:
    """The card's line, for Claude, when memjoin commands are missing from PATH."""
    return (
        f"memjoin: commands missing from PATH: {', '.join(missing)} (an update while a session "
        "ran?); the user reinstalls with uv tool install --force after closing every session"
    )


def missing_commands_notice(missing: Sequence[str]) -> str:
    """The same for the user, shown at every session start while it lasts."""
    return (
        f"memjoin: {', '.join(missing)} missing from PATH (an update while a session was "
        "open?). Close every Claude Code session, then run your uv tool install again with "
        "--force."
    )


def build_card(
    memory: Memory,
    *,
    cwd: str | None,
    queue: QueueStatus,
    hook_errors: int = 0,
    budget: int = MAX_BUDGET,
    counter: TokenCounter | None = None,
    consolidation: bool = False,
    consolidate_command: str | None = None,
    open_tasks: Sequence[OpenTask] = (),
    past_tasks: Sequence[PastTask] = (),
    consolidation_paused: bool = False,
    backup_notice: str | None = None,
    missing_commands: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> Card:
    """The card for a session in `cwd`. `budget` above 1,500 is silently capped at 1,500.

    `backup_notice`: the off-machine backup's stale line (`core.backup_status`), among the
    last notices; `missing_commands`: memjoin commands missing from PATH, the last line;
    `notes`: what a PC says of its copy and of the server (`core.sync_checks`), before that one.

    Queue notices (pending and failed consolidation) appear only with `consolidation=True`,
    i.e. once the consolidate skill exists; until then they would name one Claude can't run.
    `consolidation_paused`: config.toml's excluded folders are unknown, so consolidation
    refuses until it is fixed (wave 2, A6.2); a notice says so.
    """
    if budget < MIN_BUDGET:
        raise ValueError(f"a card needs a budget of at least {MIN_BUDGET} tokens")
    budget = min(budget, MAX_BUDGET)
    counter = counter or HeuristicTokenCounter()
    today = memory.today()
    header = f"memjoin · about the user · {today.isoformat()} · ids for corrections"
    items, mode = _items(memory, cwd, open_tasks, past_tasks)
    top = [header, *([mode.text] if mode else [])]
    footer = _notices(queue, hook_errors, consolidation=consolidation, command=consolidate_command)
    if consolidation_paused:
        footer.insert(0, PAUSED_NOTICE)
    if backup_notice:
        footer.append(backup_notice)
    footer.extend(notes)
    if missing_commands:
        footer.append(missing_commands_line(missing_commands))
    if not items:
        text = "\n".join([*top, "nothing stored yet", *footer])
        if counter.count(text) > budget:  # notices alone: a hard cap too (A5.14)
            text, _ = truncate(text, budget, counter)
            return Card(text, counter.count(text), (), True)
        return Card(text, counter.count(text), (mode.ref,) if mode else (), False)

    def render(keep: int) -> tuple[str, int]:
        dropped = len(items) - keep
        lines = [*top, *_lines(items[:keep])]
        if dropped:
            lines.append(f"… +{dropped} more (recall)")
        text = "\n".join([*lines, *footer])
        return text, counter.count(text)

    # The whole card first: without the `… +N more` line it can be shorter than with one item
    # less (wave 2, A5.10). With the marker, size grows with the prefix, so a binary search
    # finds the longest prefix that fits in O(log n) renders.
    if render(len(items))[1] <= budget:
        low = len(items)
    else:
        low, high = 0, len(items) - 1
        while low < high:
            mid = (low + high + 1) // 2
            if render(mid)[1] <= budget:
                low = mid
            else:
                high = mid - 1
    text, tokens = render(low)
    kept = [*([mode] if mode else []), *items[:low]]
    refs = tuple(dict.fromkeys(item.ref for item in kept if item.ref))
    if tokens > budget:  # the header and notices alone don't fit: cut, a hard cap (A5.14)
        text, _ = truncate(text, budget, counter)
        return Card(text, counter.count(text), (), True)
    return Card(text, tokens, refs, low < len(items))


# --- what goes in ---


def _items(
    memory: Memory,
    cwd: str | None,
    open_tasks: Sequence[OpenTask] = (),
    past_tasks: Sequence[PastTask] = (),
) -> tuple[list[_Item], _Item | None]:
    """The card's items in priority order, and the build-mode line (None in learn mode)."""
    episodes = {e.id: (e, s) for e, s in memory.episodes(states=frozenset(State))}
    chains: dict[int, list[Episode]] = {}

    def chain_of(episode_id: int) -> list[Episode]:
        if episode_id not in chains:
            chains[episode_id] = memory.episode_context(episode_id)
        return chains[episode_id]

    where = memory.places()
    here = project_here(episodes.values(), cwd, where)
    sensitive_here = here is not None and any(e.sensitive for e in chain_of(here.id))
    if sensitive_here:
        here = None  # a sensitive project shows nothing, not even its name

    def context_ok(episode_id: int | None) -> bool:
        """Visible context: no sensitive episode in the chain, not another project."""
        if episode_id is None:
            return True
        chain = chain_of(episode_id)
        if any(e.sensitive for e in chain):
            return False
        projects = [e for e in chain if e.kind is EpisodeKind.PROJECT]
        return all(here is not None and p.id == here.id for p in projects)

    facts = [
        (f, s)
        for f, s in memory.facts(states=_SHOWN)
        if f.category not in _HIDDEN_CATEGORIES
        and f.domain_id is None  # domain exceptions only when the topic matches (push)
        and f.confidence >= MIN_CONFIDENCE
        and not f.sensitive
        and context_ok(f.episode_id)
    ]
    touched = memory.last_touched([f.id for f, _ in facts])
    facts.sort(key=lambda fs: (-fs[0].confidence, -touched[fs[0].id].timestamp(), fs[0].id))
    shown_episodes = [
        (e, s)
        for e, s in episodes.values()
        if s in _SHOWN and context_ok(e.id) and e.kind is not EpisodeKind.PROJECT
    ]

    def resolved(fact: Fact) -> int | None:
        if fact.episode_id is None:
            return None
        return chain_of(fact.episode_id)[0].id

    items: list[_Item] = []
    # 1 check?
    for e, s in shown_episodes:
        if s is State.CHECK:
            items.append(_Item("check?", check_text(ref(e), e.title, e), ref(e)))
    for f, s in facts:
        if s is State.CHECK:
            items.append(_Item("check?", check_text(ref(f), f.text, f), ref(f)))
    current = [(f, s) for f, s in facts if s is State.CURRENT]
    by_category = {c: [f for f, _ in current if f.category is c] for c in Category}
    # 2-4
    settings = learning_settings(memory, project_id=_id(here), on=memory.today())
    checked = {f.id for f, s in facts if s is State.CHECK}
    items += [_Item("prefs", fact_text(f), ref(f)) for f in by_category[Category.PREFERENCE]]
    if settings.mode.mode == "learn":
        items += _learning_items(settings, checked)
    items += [_Item("id", fact_text(f), ref(f)) for f in by_category[Category.IDENTITY]]
    # 5 now: current non-project episodes, each with its situation facts
    situation = by_category[Category.SITUATION]
    for e, s in shown_episodes:
        if s is State.CURRENT:
            items.append(_Item("now", episode_text(e), ref(e)))
            items += [_Item("now", fact_text(f), ref(f)) for f in situation if resolved(f) == e.id]
    episode_ids = {e.id for e, s in shown_episodes if s is State.CURRENT}
    items += [
        _Item("now", fact_text(f), ref(f))
        for f in situation
        if resolved(f) is None or (resolved(f) not in episode_ids and resolved(f) != _id(here))
    ]
    if here is not None:
        items.append(_Item("project here", f"{clean(here.title)} ({ref(here)})", ref(here)))
        items += [
            _Item("project here", fact_text(f), ref(f)) for f in situation if resolved(f) == here.id
        ]
    others = sum(
        1
        for e, s in episodes.values()
        if e.kind is EpisodeKind.PROJECT
        and s in (State.CURRENT, State.CHECK)
        and (here is None or e.id != here.id)
        and not any(x.sensitive for x in chain_of(e.id))
    )
    if others:
        label = "project here" if here is not None else "now"
        items.append(_Item(label, f"+{others} other projects (recall)", ""))
    # 6-7
    items += [_Item("tools", fact_text(f), ref(f)) for f in by_category[Category.TOOLING]]
    items += [_Item("goal", fact_text(f), ref(f)) for f in by_category[Category.GOAL]]
    # 8 upcoming: current constraints, then upcoming facts and episodes
    items += [_Item("upcoming", fact_text(f), ref(f)) for f in by_category[Category.CONSTRAINT]]
    for f, s in facts:
        if s is State.UPCOMING:
            items.append(
                _Item("upcoming", upcoming_text(f.text, ref(f), f.period.valid_from, ""), ref(f))
            )
    for e, s in shown_episodes:
        if s is State.UPCOMING:
            items.append(
                _Item("upcoming", upcoming_text(e.title, ref(e), e.period.valid_from, ""), ref(e))
            )

    # 9 open tasks: those of the project here (its live version), or with no project outside one
    def task_here(episode_id: int | None, folder: str | None) -> bool:
        if episode_id is not None:
            return here is not None and chain_of(episode_id)[0].id == here.id
        # Started before its folder was a project: it belongs to that project now.
        owner = project_here(episodes.values(), folder, where)
        if owner is None:
            return here is None
        if any(e.sensitive for e in chain_of(owner.id)):
            return False
        return here is not None and owner.id == here.id

    # The newest 3, split: running (an open span) first, then paused, which get no time in this
    # session until `task tN continue` (owner, 2026-11-17); the budget cuts paused ones first.
    mine = [t for t in open_tasks if task_here(t.episode_id, t.folder)]
    shown = mine[:MAX_OPEN_TASKS]
    items += [
        _Item(_task_label(t), task_text(t.id, t.title, t.estimate_min), f"t{t.id}")
        for t in sorted(shown, key=lambda t: not t.running)  # stable: newest first in each
    ]
    if len(mine) > MAX_OPEN_TASKS:
        # under paused if any paused one exists, shown or not, so a cut paused task never
        # hides under `open tasks`
        label = "paused tasks" if any(not t.running for t in mine) else "open tasks"
        items.append(_Item(label, f"+{len(mine) - MAX_OPEN_TASKS} more (recall scope tasks)", ""))
    # 10 past tasks, last so the budget cuts them first: filtered, then capped. Nothing inside a
    # sensitive project, where a task that lost its folder would otherwise count as projectless.
    if not sensitive_here:
        past = [t for t in past_tasks if task_here(t.episode_id, t.folder)]
        items += [
            _Item("past tasks", f"t{t.id} {t.kind} {clean(t.title)}{_pace_mark(t)}", f"t{t.id}")
            for t in past[:MAX_PAST_TASKS]
        ]
    return items, _mode_item(settings.mode)


def _pace_mark(task: PastTask) -> str:
    """` by:user` for a pace other than the kind's default; nothing for an unknown kind."""
    if task.pace is None or task.kind not in TASK_KINDS:
        return ""
    return "" if task.pace == default_pace(task.kind) else f" by:{task.pace}"


def _learning_items(settings: LearningSettings, checked: set[int]) -> list[_Item]:
    """Global learning settings (key order) then unkeyed notes. The check-question default is
    left out (the instructions name it); a fact in `check?` state shows only there."""
    return [
        _Item("learning", text, r)
        for text, r in global_learning(settings, skip=checked, show_default=False)
    ]


def _mode_item(mode: ModeSetting) -> _Item | None:
    """The build-mode line (design chunk 4); never cut, like the header."""
    if mode.mode != "build":
        return None
    where = " in this project" if mode.scope == "project" else ""
    until = f" until {mode.until.isoformat()}" if mode.until is not None else ""
    fid = display_id(RecordKind.FACT, mode.fact_id) if mode.fact_id is not None else ""
    text = f"mode: build{where}{until} ({BUILD_NOTE})" + (f" ({fid})" if fid else "")
    return _Item("mode", text, fid)


def _notices(
    queue: QueueStatus, hook_errors: int, *, consolidation: bool, command: str | None
) -> list[str]:
    # The slash command comes from the caller (the plugin's hook names its own prefix, e.g.
    # `/memjoin:consolidate`): the skill is user-only, so Claude can't see it in its
    # skill list. Without one, the neutral (weaker) wording names the skill.
    lines = []
    if consolidation and queue.pending:
        oldest = f", oldest {queue.oldest_pending.isoformat()}" if queue.oldest_pending else ""
        verb = "awaits" if queue.pending == 1 else "await"
        sessions = _count(queue.pending, "session")
        how = command or "consolidate skill"
        lines.append(f"memjoin: {sessions} {verb} consolidation ({how}{oldest})")
    if consolidation and queue.failed:
        lines.append(f"memjoin: {_count(queue.failed, 'failed session')} (memjoin doctor)")
    if hook_errors:
        lines.append(f"memjoin: {_count(hook_errors, 'hook error')} (memjoin doctor)")
    return lines


def _task_label(task: OpenTask) -> str:
    return "open tasks" if task.running else "paused tasks"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


# --- rendering ---


def _lines(items: list[_Item]) -> list[str]:
    lines: list[str] = []
    label, parts = "", list[str]()
    for item in items:
        if item.label != label and parts:
            lines.append(f"{label}: {' · '.join(parts)}")
            parts = []
        label = item.label
        parts.append(item.text)
    if parts:
        lines.append(f"{label}: {' · '.join(parts)}")
    return lines


def _id(episode: Episode | None) -> int | None:
    return episode.id if episode is not None else None
