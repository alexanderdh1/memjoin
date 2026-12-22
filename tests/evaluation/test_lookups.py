"""The look-up trial's counter (docs/progress.md, "Look-up mode: the build", points 6.3 to 6.5):
what Claude looked up, how long it took, and which questions it skipped, from transcripts."""

import io
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from memjoin.adapters.mcp.server import LOOK_UP
from memjoin.evaluation.__main__ import main
from memjoin.evaluation.lookups import SENTENCE, Found, Turn, is_question, read_folder, report

T0 = datetime(2026, 12, 28, 10, tzinfo=UTC)  # a Monday
ZONE = ZoneInfo("Europe/Berlin")
OPUS, FABLE, SONNET = "claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"
RECALL = "mcp__plugin_memjoin_memjoin__recall"
CONTEXT = "mcp__plugin_memjoin_memjoin__get_learner_context"
RECORDS = "memjoin · relevant\nplot-app exports CSV with semicolons (f15)"


class Script:
    """A transcript, row by row. Times are seconds after `T0`."""

    def __init__(self, *, sentence: bool = True) -> None:
        self.rows: list[Any] = []
        self.calls = 0
        self.instructions(sentence=sentence)

    def add(self, kind: str, at: float | None, **fields: object) -> dict[str, Any]:
        row: dict[str, Any] = {"type": kind, "uuid": f"u{id(self)}-{len(self.rows)}", **fields}
        if at is not None:
            row["timestamp"] = (T0 + timedelta(seconds=at)).isoformat().replace("+00:00", "Z")
        self.rows.append(row)
        return row

    def instructions(self, *, sentence: bool) -> None:
        block = "## plugin:memjoin:memjoin\nmemjoin is …\n" + (LOOK_UP if sentence else "")
        delta = {
            "type": "mcp_instructions_delta",
            "addedNames": ["docs", "plugin:memjoin:memjoin"],
            "addedBlocks": ["## docs\nOfficial docs.", block],
        }
        self.add("attachment", 0, attachment=delta)

    def prompt(self, at: float | None, text: str, *, source: str = "typed") -> None:
        fields: dict[str, object] = {"promptSource": source}
        if source != "sdk":
            fields["origin"] = {"kind": "human"}
        self.add("user", at, message={"role": "user", "content": text}, **fields)

    def pushed(self, at: float, text: str = RECORDS) -> None:
        hook = {
            "type": "hook_additional_context",
            "hookEvent": "UserPromptSubmit",
            "content": [text],
        }
        self.add("attachment", at, attachment=hook)

    def reply(self, at: float, model: str = OPUS, text: str = "Fine.") -> None:
        content = [{"type": "text", "text": text}]
        self.add("assistant", at, message={"model": model, "content": content})

    def call(
        self, at: float | None, name: str = RECALL, model: str = OPUS, **fields: object
    ) -> str:
        self.calls += 1
        content = [{"type": "tool_use", "id": f"t{self.calls}", "name": name, "input": {}}]
        self.add("assistant", at, message={"model": model, "content": content}, **fields)
        return f"t{self.calls}"

    def result(self, at: float | None, call: str) -> None:
        content = [{"type": "tool_result", "tool_use_id": call, "content": "memjoin · recall: 1"}]
        self.add("user", at, message={"role": "user", "content": content})

    def look(self, at: float, *, wait: float = 2.0, search: float = 0.2, model: str = OPUS) -> None:
        self.result(at + wait, self.call(at + wait - search, model=model))

    def save(self, folder: Path, name: str = "s1") -> Path:
        path = folder / "project" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in self.rows]
        path.write_text("".join(r + "\n" for r in rows), encoding="utf-8", newline="\n")
        return path


def found(folder: Path, **kw: Any) -> Found:
    return read_folder(folder, zone=ZONE, **kw)


def turns(script: Script, folder: Path, **kw: Any) -> list[Turn]:
    script.save(folder)
    return found(folder, **kw).turns


# --- one session ---


def test_a_look_up_is_timed_from_the_prompt_to_its_result(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "Which separator does plot-app use?")
    s.result(2.5, s.call(2.25))
    s.reply(4)
    [turn] = turns(s, tmp_path)
    assert (turn.model, turn.way, turn.looked) == (OPUS, "look-up", True)
    assert (turn.wait, turn.search) == (2.5, 0.25)
    assert (turn.session, turn.line, turn.day) == ("s1", 1, date(2026, 12, 28))
    assert turn.question
    assert not turn.compacted


@pytest.mark.parametrize(
    ("name", "looked"),
    [
        (RECALL, True),
        (CONTEXT, True),
        ("mcp__memjoin__recall", True),
        ("mcp__plugin_memjoin_memjoin__remember", False),
        ("mcp__plugin_memjoin_memjoin__fix", False),
        ("mcp__other__recall", False),
        ("mcp__notmemjoin__recall", False),
        ("Grep", False),
    ],
)
def test_only_memjoins_two_reading_tools_count(tmp_path: Path, name: str, looked: bool) -> None:
    s = Script()
    s.prompt(0, "Which charts?")
    s.result(2, s.call(1, name))
    [turn] = turns(s, tmp_path)
    assert turn.looked is looked
    assert (turn.wait is not None) is looked


def test_a_prompt_without_a_call_is_not_looked_up(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "Which charts?")
    s.reply(1)
    [turn] = turns(s, tmp_path)
    assert (turn.looked, turn.wait, turn.search) == (False, None, None)


def test_a_subagents_call_is_not_the_main_sessions(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "Which charts?")
    s.reply(1)
    s.call(2, isSidechain=True)
    assert [t.looked for t in turns(s, tmp_path)] == [False]


@pytest.mark.parametrize("kind", ["peer", "task-notification"])
def test_a_message_from_elsewhere_ends_the_turn(tmp_path: Path, kind: str) -> None:
    s = Script()
    s.prompt(0, "Which charts?")
    s.reply(1)
    message = {"role": "user", "content": "done"}
    s.add("user", 2, message=message, origin={"kind": kind}, isMeta=True)
    s.look(3)
    assert [t.looked for t in turns(s, tmp_path)] == [False]


def test_a_message_typed_while_claude_works_is_no_turn(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "Fix the parser")
    s.reply(1)
    queued = {"type": "queued_command", "commandMode": "prompt", "prompt": "and which OCR?"}
    s.add("attachment", 2, attachment={**queued, "origin": {"kind": "human"}})
    s.look(3)
    s.prompt(9, "Which charts?")
    s.look(9)
    s.save(tmp_path)
    all_ = found(tmp_path)
    assert [(t.text, t.looked) for t in all_.turns] == [
        ("Fix the parser", False),
        ("Which charts?", True),
    ]
    assert all_.mid_turn == 1


def test_a_slash_command_is_no_turn(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "Which charts?")
    s.look(0)
    s.prompt(5, "<command-name>/compact</command-name><command-args></command-args>")
    s.look(6)
    s.prompt(10, "/c/data/plot.csv is the file, which columns?")  # a path, not a command
    s.reply(11)
    assert [t.line for t in turns(s, tmp_path)] == [1, 7]


def test_each_turn_has_its_own_model(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "Which charts?")
    s.look(0, model=OPUS)
    s.prompt(5, "Which OCR?")
    s.reply(6, model="<synthetic>", text="API error")
    s.look(6, model=FABLE)
    s.prompt(12, "Which test?")  # never answered: a limit, or stopped at once
    s.reply(13, model="<synthetic>", text="You've hit your limit")
    s.prompt(14, "And now?")
    assert [t.model for t in turns(s, tmp_path)] == [OPUS, FABLE]


def test_the_way_is_read_per_prompt(tmp_path: Path) -> None:
    look = Script()
    look.prompt(0, "one?")
    look.pushed(0.5, "task started: t7 CSV export (~30 min)")  # a notice, no records
    look.reply(1)
    look.prompt(5, "two?")  # the setting is back on the push in this window
    look.pushed(5.5, "task started: t8 x (~30 min)\n" + RECORDS)
    look.reply(6)
    look.save(tmp_path, "a")
    push = Script(sentence=False)
    push.prompt(0, "three?")
    push.pushed(0.5)
    push.reply(1)
    push.prompt(5, "four?")  # nothing matched
    push.reply(6)
    push.save(tmp_path, "b")
    assert [t.way for t in found(tmp_path).turns] == ["look-up", "both", "push", "push"]


def test_a_window_that_got_records_is_not_judged_from_there_on(tmp_path: Path) -> None:
    """Switched back to the push: a later prompt that matched no record isn't look-up mode."""
    s = Script()
    s.prompt(0, "one?")
    s.look(0)
    s.prompt(5, "two?")
    s.pushed(5.5)
    s.reply(6)
    s.prompt(10, "three?")
    s.reply(11)
    assert [t.way for t in turns(s, tmp_path)] == ["look-up", "both", "both"]


def test_a_compaction_repeats_the_instructions_and_changes_no_mode(tmp_path: Path) -> None:
    """Claude Code sends them again after each one (85 of 85 in real transcripts)."""
    s = Script()
    s.prompt(0, "one?")
    s.pushed(0.5)  # switched back to the push
    s.reply(1)
    s.add("system", 2, subtype="compact_boundary")
    s.instructions(sentence=True)
    s.prompt(5, "two?")
    s.reply(6)
    s.instructions(sentence=False)  # the server came back in push mode, then in look-up mode
    s.prompt(10, "three?")
    s.reply(11)
    s.instructions(sentence=True)
    s.prompt(15, "four?")
    s.reply(16)
    assert [t.way for t in turns(s, tmp_path)] == ["both", "both", "push", "look-up"]


def test_a_prompt_that_waited_in_the_queue_is_counted_and_not_timed(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "one?", source="queued")
    s.look(30)
    [turn] = turns(s, tmp_path)
    assert (turn.looked, turn.wait, turn.search) == (True, None, None)


def test_a_windows_first_prompt_comes_before_its_instructions(tmp_path: Path) -> None:
    """Claude Code writes the instructions row between the first prompt and its reply."""
    s = Script()
    s.rows.clear()
    s.prompt(0, "one?")
    s.instructions(sentence=True)
    s.look(0)
    s.instructions(sentence=False)  # in the middle of an answer: from the next prompt on
    s.prompt(5, "two?")
    s.reply(6)
    assert [(t.way, t.looked) for t in turns(s, tmp_path)] == [("look-up", True), ("push", False)]


def test_a_server_that_comes_back_without_the_sentence_ends_the_mode(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "one?")
    s.reply(1)
    s.instructions(sentence=False)
    s.prompt(5, "two?")
    s.reply(6)
    assert [t.way for t in turns(s, tmp_path)] == ["look-up", "push"]


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("system", {"subtype": "compact_boundary"}),
        (
            "user",
            {"isCompactSummary": True, "message": {"role": "user", "content": "Summary: which?"}},
        ),
    ],
)
def test_turns_after_a_compaction_are_marked(
    tmp_path: Path, kind: str, fields: dict[str, object]
) -> None:
    s = Script()
    s.prompt(0, "one?")
    s.reply(1)
    s.add(kind, 2, **fields)
    s.prompt(5, "two?")
    s.reply(6)
    assert [t.compacted for t in turns(s, tmp_path)] == [False, True]


def test_a_fork_repeats_no_turn_but_keeps_the_mode(tmp_path: Path) -> None:
    parent = Script()
    parent.prompt(0, "one?")
    parent.look(0)
    parent.save(tmp_path, "a")
    fork = Script()
    fork.rows = list(parent.rows)
    fork.prompt(60, "two?")
    fork.look(60)
    fork.save(tmp_path, "b")
    assert [(t.session, t.text, t.way) for t in found(tmp_path).turns] == [
        ("a", "one?", "look-up"),
        ("b", "two?", "look-up"),
    ]


def test_unreadable_rows_cost_only_themselves(tmp_path: Path) -> None:
    s = Script()
    s.rows += ["{broken", "[1, 2]", "null", json.dumps({"type": "assistant", "message": None})]
    s.add("attachment", 0, attachment={"type": "mcp_instructions_delta", "addedBlocks": None})
    s.add("attachment", 0, attachment={"type": "hook_additional_context", "content": None})
    s.prompt(None, "no time?")
    s.reply(1)
    s.prompt(5, "result before the prompt?")
    s.result(3, s.call(2))
    s.prompt(8, "call without a time?")
    s.result(9, s.call(None))
    s.prompt(12, "result without a time?")
    s.result(None, s.call(13))
    s.prompt(20, "bad time?")
    call = s.call(21)
    s.result(22, call)
    s.rows[-1]["timestamp"] = "yesterday"
    s.prompt(30, "in year one?")  # a time no local calendar holds
    s.rows[-1]["timestamp"] = "0001-01-01T00:00:00+00:00"
    s.reply(31)
    s.prompt(40, "odd ids?")
    s.call(41)
    s.result(42, "t1")
    s.rows[-1]["message"]["content"][0]["tool_use_id"] = ["t1"]
    s.rows[-2]["message"]["content"].append({"type": "tool_use", "id": {}, "name": RECALL})
    s.save(tmp_path)
    all_ = found(tmp_path)
    assert [(t.text.split()[0], t.looked, t.wait, t.search) for t in all_.turns] == [
        ("result", True, None, 1.0),
        ("call", True, 1.0, None),
        ("result", True, None, None),
        ("bad", True, None, None),
        ("odd", True, None, None),
    ]
    assert all_.undated == 2


def test_an_interrupted_look_up_is_counted_and_not_timed(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "one?")
    s.call(1)
    s.prompt(5, "two?")
    s.reply(6)
    assert [(t.looked, t.wait) for t in turns(s, tmp_path)] == [(True, None), (False, None)]


def test_several_calls_are_one_look_up_timed_by_the_first_result(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "one?")
    first, second = s.call(1), s.call(1.5, CONTEXT)
    s.result(2, second)
    s.result(3, first)
    s.look(6)
    [turn] = turns(s, tmp_path)
    assert (turn.wait, turn.search) == (2.0, 0.5)


def test_prompts_from_a_program_count_only_when_asked(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "one?", source="sdk")
    s.look(0)
    assert turns(s, tmp_path) == []
    assert [t.looked for t in found(tmp_path, sdk=True).turns] == [True]


def test_days_are_local_and_the_range_is_inclusive(tmp_path: Path) -> None:
    s = Script()
    for hours in (0, 12.5, 14, 38.5):  # 11:00 and 23:30 on the 28th, 01:00 on the 29th, the 30th
        s.prompt(hours * 3600, f"at {hours}?")
        s.reply(hours * 3600 + 1)
    s.save(tmp_path)
    days = [t.day.day for t in found(tmp_path).turns]
    assert days == [28, 28, 29, 30]
    only = found(tmp_path, since=date(2026, 12, 29), until=date(2026, 12, 29))
    assert [t.day.day for t in only.turns] == [29]


def test_the_range_holds_for_messages_typed_in_between(tmp_path: Path) -> None:
    s = Script()
    for day in (0, 1):
        s.prompt(day * 86400, "Fix it")
        s.reply(day * 86400 + 1)
        queued = {"type": "queued_command", "commandMode": "prompt", "prompt": "and that"}
        queued["origin"] = {"kind": "human"}  # type: ignore[assignment]
        s.add("attachment", day * 86400 + 2, attachment=queued)
    s.save(tmp_path)
    assert found(tmp_path).mid_turn == 2
    assert found(tmp_path, since=date(2026, 12, 29)).mid_turn == 1


def test_subagent_files_are_not_read(tmp_path: Path) -> None:
    s = Script()
    s.prompt(0, "one?")
    s.reply(1)
    s.save(tmp_path / "project" / "s1", "subagents")
    assert found(tmp_path).turns == []


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("Which separator does it use", True),
        ("how do I undo a commit", True),
        ("so is that right?", True),
        ("it fails.\nany idea? ", True),
        ('did you mean "this one?"', True),
        ("(is it done?)", True),
        ("hvornår starter det", True),
        ("Hvad er en t-test", True),
        ("next", False),
        ("fix the bug", False),
        ("whatever you like", False),
        ("yes. Is it done? Then go on", False),
        ("ok thanks", False),
        ("...", False),
        ("[pasted: 300 chars]", False),
    ],
)
def test_what_a_question_is(text: str, question: bool) -> None:
    assert is_question(text) is question


def test_the_sentence_looked_for_is_the_servers() -> None:
    assert SENTENCE in LOOK_UP
    assert len(SENTENCE) > 30


# --- the report ---


def made(
    n: int,
    *,
    looked: int | None = None,
    wait: float | None = 2.0,
    search: float | None = 0.2,
    model: str = OPUS,
    day: int = 28,
    question: bool = True,
    way: Any = "look-up",
    compacted: bool = False,
) -> list[Turn]:
    hits = n if looked is None else looked
    return [
        Turn(
            session="s1",
            line=i,
            text="private words?" if question else "private order",
            at=datetime(2026, 12, day, 10, i, tzinfo=ZONE),
            model=model,
            way=way,
            looked=i < hits,
            wait=wait if i < hits else None,
            search=search if i < hits else None,
            compacted=compacted,
        )
        for i in range(n)
    ]


def text_of(*groups: list[Turn], mid_turn: int = 0) -> str:
    return report(Found([t for g in groups for t in g], mid_turn=mid_turn, undated=0))


def row(text: str, start: str) -> list[str]:
    [line] = [ln for ln in text.splitlines() if ln.startswith(f"| {start}")]
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_the_report_counts_per_model() -> None:
    slow = made(1, wait=9.0, search=0.4)
    text = text_of(
        made(3, looked=2), slow, made(4, question=False, looked=1), made(2, model=FABLE), mid_turn=3
    )
    # questions, looked up, share, timed, median, slowest, search
    assert row(text, "opus-5-5") == ["opus-5-5", "4", "3", "75 %", "3", "2.0 s", "9.0 s", "0.20 s"]
    assert row(text, "fable-5-2")[1:4] == ["2", "2", "100 %"]
    assert "orders: opus-5-5 1 of 4 looked up" in text
    assert "typed while Claude worked, not counted: 3" in text
    assert "private" not in text


def test_turns_after_a_compaction_are_shown_beside() -> None:
    text = text_of(made(5), made(4, looked=3, compacted=True))
    assert row(text, "opus-5-5")[1:3] == ["9", "8"]
    assert "after a compaction: opus-5-5 3 of 4 questions looked up" in text


def test_prompts_with_records_are_totals_and_not_judged() -> None:
    text = text_of(made(5), made(30, looked=0, way="push"), made(2, looked=0, way="both"))
    assert row(text, "opus-5-5")[1:3] == ["5", "5"]
    assert "not judged: 30 prompts with the push, 2 with both" in text
    assert "alarm" not in text.casefold()


@pytest.mark.parametrize(
    ("n", "looked", "alarm"), [(20, 15, True), (20, 16, False), (19, 0, False)]
)
def test_under_eighty_percent_of_the_last_twenty_is_an_alarm(
    n: int, looked: int, alarm: bool
) -> None:
    text = text_of(made(n, looked=looked))
    assert ("ALARM" in text) is alarm
    if alarm:
        assert "ALARM opus-5-5: 15 of the last 20 questions looked up (since 2026-12-28)" in text


def test_the_last_twenty_may_span_days() -> None:
    """About eleven questions come on a normal day, so a day alone would never be judged."""
    text = text_of(made(12, looked=12, day=29), made(12, looked=4, day=28))  # in any order
    assert "ALARM opus-5-5: 12 of the last 20 questions looked up (since 2026-12-28)" in text


def test_older_skips_and_other_models_raise_no_alarm() -> None:
    assert "ALARM" not in text_of(made(20, day=29), made(20, looked=0, day=28))
    assert "ALARM" not in text_of(made(15, looked=0), made(15, looked=0, model=FABLE))
    assert "ALARM" not in text_of(made(19, looked=0), made(30, looked=0, question=False))


@pytest.mark.parametrize(
    ("n", "wait", "verdict"),
    [
        (19, 9.0, "seconds: too few (19 of 20 timed)"),
        (20, 4.0, "seconds: within the limit"),
        (20, 4.5, "seconds: between the pass and the stop limit"),
        (20, 5.0, "seconds: between the pass and the stop limit"),
        (20, 5.1, "seconds: STOP"),
    ],
)
def test_the_seconds_are_judged_per_model_from_twenty(n: int, wait: float, verdict: str) -> None:
    text = text_of(made(n, wait=wait), made(30, wait=1.0, model=FABLE))
    assert f"opus-5-5: {verdict}" in text
    assert "fable-5-2: seconds: within the limit" in text


@pytest.mark.parametrize(
    ("n", "search", "stop"), [(20, 1.0, False), (20, 1.1, True), (19, 9, False)]
)
def test_a_slow_search_stops_the_trial(n: int, search: float, stop: bool) -> None:
    text = text_of(made(n, wait=3.0, search=search))
    assert ("search: STOP" in text) is stop


def test_sonnet_is_counted_apart_and_stops_nothing() -> None:
    text = text_of(made(40, looked=20, wait=9.0, search=3.0, model=SONNET), made(3))
    assert row(text, "sonnet-5-5")[1:4] == ["40", "20", "50 %"]
    assert "sonnet-5-5: counted apart" in text
    assert "STOP" not in text
    assert "ALARM" not in text
    assert (
        "1 of 5 days with questions, 3 of 50 questions" in text
    )  # Sonnet's questions aren't the trial's


@pytest.mark.parametrize(
    ("n", "looked", "end"),
    [(20, 18, "few enough even if all were wrong"), (20, 17, "read them (--skipped)")],
)
def test_the_skips_are_tied_to_the_pass(n: int, looked: int, end: str) -> None:
    """Fast answers alone don't pass a model that skips: its skips are always named."""
    text = text_of(made(n, looked=looked, wait=1.0))
    share = f"{100 * (n - looked) / n:.0f} %"
    assert f"opus-5-5: skipped {n - looked} of {n} ({share}): {end}" in text


def test_progress_counts_days_with_questions() -> None:
    days = [made(11, day=d) for d in (21, 22, 23, 28)]
    orders = made(9, question=False, day=29)
    assert "4 of 5 days with questions, 44 of 50 questions" in text_of(*days, orders)


def test_nothing_in_look_up_mode() -> None:
    assert "no prompts in look-up mode" in text_of(made(3, way="push"))
    assert "no prompts in look-up mode" in text_of()


# --- the command ---


def call(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["lookups", *argv], out=out, err=err, sha=lambda: "abc1234")
    return code, out.getvalue(), err.getvalue()


def folder(tmp_path: Path) -> Path:
    s = Script()
    s.prompt(0, "Which charts?")
    s.look(0)
    s.prompt(60, "Which private\nseparator " + "x" * 200 + "?")
    s.reply(61)
    s.prompt(120, "Fix the private parser")
    s.reply(121)
    s.save(tmp_path / "projects")
    return tmp_path / "projects"


def test_the_command_prints_totals_only(tmp_path: Path) -> None:
    where, saved = folder(tmp_path), tmp_path / "out" / "report.md"
    code, out, err = call(str(where), "--out", str(saved))
    assert (code, err) == (0, "")
    assert row(out, "opus-5-5")[1:4] == ["2", "1", "50 %"]
    assert "private" not in out
    assert saved.read_text(encoding="utf-8") == out


def test_the_skipped_questions_are_listed_for_reading(tmp_path: Path) -> None:
    code, out, _ = call(str(folder(tmp_path)), "--skipped")
    assert code == 0
    [line] = [ln for ln in out.splitlines() if "private" in ln]
    assert line.startswith("2026-12-28 opus-5-5 s1#4: Which private separator xxx")
    assert line.endswith("…")
    assert len(line) < 170


def test_prompt_text_is_never_written_to_a_file(tmp_path: Path) -> None:
    saved = tmp_path / "report.md"
    code, out, err = call(str(folder(tmp_path)), "--skipped", "--out", str(saved))
    assert (code, out) == (2, "")
    assert "--skipped" in err
    assert not saved.exists()


def test_a_range_and_a_missing_folder(tmp_path: Path) -> None:
    where = str(folder(tmp_path))
    assert "no prompts in look-up mode" in call(where, "--since", "2026-12-30")[1]
    (tmp_path / "empty").mkdir()
    assert call(str(tmp_path / "empty"))[0] == 0
    assert row(call(where, "--until", "2026-12-28")[1], "opus-5-5")[1] == "2"
    assert call(where, "--since", "soon")[0] == 2
    code, _, err = call(str(tmp_path / "none"))
    assert code == 2
    assert "none" in err
