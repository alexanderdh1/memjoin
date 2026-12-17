import random
from dataclasses import replace

import pytest

from memjoin.core.levels import (
    LEVELS,
    Evidence,
    EvidenceKind,
    Independence,
    Level,
    LevelState,
    compute_level,
)


class Log:
    """An evidence list in recording order: ids 1, 2, … one minute apart.

    Immutable: each add returns a new log, so a shared base can branch.
    """

    def __init__(self, items: tuple[Evidence, ...] = ()) -> None:
        self.items = items

    def add(
        self,
        kind: EvidenceKind,
        level: Level | None = None,
        independence: Independence = "unaided",
        *,
        current: bool = True,
    ) -> Log:
        n = len(self.items) + 1
        at = f"2026-10-01T10:{n:02d}:00Z"
        return Log((*self.items, Evidence(n, kind, level, independence, at, current)))

    def shown(
        self, level: Level, independence: Independence = "unaided", *, current: bool = True
    ) -> Log:
        return self.add("shown", level, independence, current=current)

    def said(self, level: Level, independence: Independence = "unaided") -> Log:
        return self.add("said", level, independence)

    def misc(self) -> Log:
        return self.add("misconception")

    def state(self) -> LevelState:
        return compute_level(self.items)


def conf(log: Log) -> float:
    c = log.state().confidence
    assert c is not None
    return c


# --- empty and retracted ---


def test_empty_gives_no_information() -> None:
    assert compute_level([]) == LevelState(None, None, None, None, {})


def test_only_retracted_gives_no_information() -> None:
    s = Log().shown("can_apply", current=False).state()
    assert s == LevelState(None, None, None, None, {1: None})


# --- direction ---


def test_first_piece_sets_the_level() -> None:
    s = Log().shown("understands").state()
    assert (s.level, s.basis, s.level_after) == ("understands", "shown", {1: "understands"})
    assert s.last_evidence_at == "2026-10-01T10:01:00Z"


def test_first_piece_at_unknown_has_a_confidence() -> None:
    s = Log().shown("unknown").state()
    assert s.level == "unknown"
    assert s.confidence is not None
    assert s.confidence > 0


def test_evidence_above_raises() -> None:
    s = Log().shown("understands").shown("can_apply").state()
    assert s.level == "can_apply"
    assert s.level_after == {1: "understands", 2: "can_apply"}


def test_said_raises_too_and_shows_its_basis() -> None:
    s = Log().shown("understands").said("can_explain").state()
    assert (s.level, s.basis) == ("can_explain", "said")


def test_shown_at_the_level_after_a_said_raise_flips_the_basis() -> None:
    s = Log().said("can_apply").shown("can_apply").state()
    assert (s.level, s.basis) == ("can_apply", "shown")
    assert s.level_after == {1: "can_apply", 2: None}


def test_evidence_at_the_level_raises_confidence_with_diminishing_gains() -> None:
    c1, c2, c4 = (conf(_repeat("shown", "understands", n)) for n in (1, 2, 4))
    assert c1 < c2 < c4 < 1
    assert c2 - c1 > (c4 - c2) / 2


def test_said_counts_less_than_shown() -> None:
    assert conf(Log().said("understands")) < conf(Log().shown("understands"))


# --- drops ---


def test_one_slip_lowers_confidence_but_not_the_level() -> None:
    base = Log().shown("can_apply").shown("can_apply")
    before = conf(base)
    s = base.shown("understands").state()
    assert s.level == "can_apply"
    assert s.confidence is not None
    assert s.confidence < before
    assert s.level_after[3] is None


def test_second_contrary_piece_drops_to_the_higher_slip() -> None:
    s = Log().shown("can_apply").shown("understands").shown("heard_of").state()
    assert s.level == "understands"
    assert s.basis == "shown"
    assert s.level_after == {1: "can_apply", 2: None, 3: "understands"}


def test_support_in_between_resets_the_contrary_count() -> None:
    s = (
        Log()
        .shown("can_apply")
        .shown("understands")
        .shown("can_apply")
        .shown("understands")
        .state()
    )
    single_slip = Log().shown("can_apply").shown("can_apply").shown("understands")
    assert s.level == "can_apply"
    assert s.confidence == pytest.approx(conf(single_slip))


def test_the_streak_starts_over_after_a_drop() -> None:
    log = Log().shown("can_apply").shown("understands").shown("understands")
    assert log.state().level == "understands"
    assert log.shown("heard_of").state().level == "understands"


def test_confidence_right_after_a_drop_is_not_above_a_plain_raise() -> None:
    dropped = Log().shown("can_apply").shown("understands").shown("understands")
    assert conf(dropped) <= conf(Log().shown("understands"))


def test_said_drops_at_once() -> None:
    s = Log().shown("can_apply").shown("can_apply").said("heard_of").state()
    assert (s.level, s.basis) == ("heard_of", "said")
    assert s.level_after[3] == "heard_of"


def test_drops_reach_unknown() -> None:
    assert Log().shown("heard_of").shown("unknown").shown("unknown").state().level == "unknown"
    assert Log().shown("heard_of").said("unknown").state().level == "unknown"


# --- misconceptions ---


def test_misconception_is_one_contrary_piece() -> None:
    base = Log().shown("understands").shown("understands")
    before = conf(base)
    s = base.misc().state()
    assert s.level == "understands"
    assert s.confidence is not None
    assert s.confidence < before
    s = base.misc().misc().state()
    assert (s.level, s.basis) == ("heard_of", "shown")
    assert s.level_after[4] == "heard_of"


def test_a_slip_and_a_misconception_form_one_streak() -> None:
    s = Log().shown("can_apply").shown("heard_of").misc().state()
    assert s.level == "understands"


def test_misconception_alone_means_heard_of_with_low_confidence() -> None:
    s = Log().misc().state()
    assert (s.level, s.basis) == ("heard_of", "shown")
    assert s.level_after == {1: "heard_of"}
    assert conf(Log().misc()) < conf(Log().shown("heard_of"))


def test_misconception_raises_unknown_to_heard_of() -> None:
    assert Log().shown("unknown").misc().state().level == "heard_of"


def test_misconceptions_at_heard_of_lower_confidence_only() -> None:
    base = Log().shown("heard_of")
    one, two = conf(base.misc()), conf(base.misc().misc())
    assert base.misc().misc().state().level == "heard_of"
    assert two < one < conf(base)


def test_misconceptions_at_heard_of_dont_count_as_a_streak() -> None:
    s = Log().shown("heard_of").misc().misc().shown("unknown").state()
    assert s.level == "heard_of"


# --- retracted ---


def test_retracted_slip_is_ignored() -> None:
    s = Log().shown("can_apply").shown("understands", current=False).shown("understands").state()
    assert s.level == "can_apply"
    assert s.level_after[2] is None


def test_retracting_the_raiser_recomputes() -> None:
    s = Log().shown("understands").shown("can_apply", current=False).state()
    assert s.level == "understands"
    assert s.level_after == {1: "understands", 2: None}


def test_last_evidence_at_skips_retracted() -> None:
    s = Log().shown("understands").shown("understands", current=False).state()
    assert s.last_evidence_at == "2026-10-01T10:01:00Z"


# --- independence ---


def test_hinted_caps_at_can_apply() -> None:
    s = Log().shown("can_explain", "hinted").state()
    assert (s.level, s.level_after) == ("can_apply", {1: "can_apply"})


def test_only_unaided_evidence_reaches_can_explain() -> None:
    base = Log().shown("can_apply")
    assert base.shown("can_explain", "hinted").state().level == "can_apply"
    assert base.shown("can_explain").state().level == "can_explain"


def test_ai_written_caps_at_understands() -> None:
    s = Log().shown("can_apply", "ai_written").state()
    assert (s.level, s.level_after) == ("understands", {1: "understands"})


def test_help_weakens_support() -> None:
    unaided, hinted, ai = (
        conf(Log().shown("understands", i)) for i in ("unaided", "hinted", "ai_written")
    )
    assert unaided > hinted > ai > 0


def test_helped_good_work_above_the_cap_is_not_contrary() -> None:
    base = Log().shown("can_explain")
    before = conf(base)
    s = (
        base.shown("can_explain", "hinted")
        .shown("can_explain", "hinted")
        .shown("can_explain", "hinted")
        .state()
    )
    assert s.level == "can_explain"
    assert s.confidence == pytest.approx(before)


def test_helped_good_work_does_not_break_a_streak() -> None:
    s = (
        Log()
        .shown("can_explain")
        .shown("can_apply")
        .shown("can_explain", "hinted")
        .shown("can_apply")
        .state()
    )
    assert s.level == "can_apply"


def test_helped_work_below_the_level_is_contrary() -> None:
    base = Log().shown("can_explain")
    one_slip = base.shown("can_apply", "hinted")
    assert one_slip.state().level == "can_explain"
    assert conf(one_slip) < conf(base)
    assert one_slip.shown("can_apply", "hinted").state().level == "can_apply"


def test_a_helped_said_slip_drops_at_once_with_little_support() -> None:
    s = Log().shown("can_apply").said("heard_of", "hinted").state()
    assert (s.level, s.basis) == ("heard_of", "said")
    assert s.confidence is not None
    assert s.confidence < conf(Log().said("heard_of"))


def test_contrary_evidence_is_not_discounted_for_help() -> None:
    base = Log().shown("can_apply")
    hinted = conf(Log().shown("can_apply").shown("understands", "hinted"))
    unaided = conf(Log().shown("can_apply").shown("understands"))
    assert hinted == pytest.approx(unaided)
    assert (
        base.shown("understands", "hinted").shown("understands", "hinted").state().level
        == "understands"
    )


# --- formula, order, errors ---


def test_formula_matches_the_design() -> None:
    assert conf(Log().shown("understands")) == pytest.approx(0.5)
    assert conf(Log().shown("understands").shown("understands").shown("heard_of")) == pytest.approx(
        0.4
    )


def test_order_comes_from_time_then_id() -> None:
    log = Log().shown("understands").shown("can_apply").shown("heard_of").said("can_explain")
    shuffled = list(log.items)
    random.Random(7).shuffle(shuffled)
    assert compute_level(shuffled) == log.state()

    at = "2026-10-01T10:00:00Z"
    first = Evidence(1, "shown", "can_apply", "unaided", at, True)
    second = Evidence(2, "said", "heard_of", "unaided", at, True)
    assert compute_level([second, first]).level == "heard_of"
    assert compute_level([replace(first, id=3), replace(second, id=2)]).level == "can_apply"


def test_invalid_evidence_raises() -> None:
    at = "2026-10-01T10:00:00Z"
    with pytest.raises(ValueError, match="misconception"):
        compute_level([Evidence(1, "misconception", "heard_of", "unaided", at, True)])
    with pytest.raises(ValueError, match="level"):
        compute_level([Evidence(1, "shown", None, "unaided", at, False)])
    with pytest.raises(ValueError, match="duplicate"):
        compute_level([Evidence(1, "shown", "unknown", "unaided", at, True)] * 2)
    with pytest.raises(ValueError, match="recorded_at"):
        compute_level([Evidence(1, "shown", "unknown", "unaided", "2026-10-01 10:00", True)])


# --- properties over random sequences ---


def _repeat(kind: EvidenceKind, level: Level, n: int) -> Log:
    log = Log()
    for _ in range(n):
        log = log.add(kind, level)
    return log


def _random_log(rng: random.Random) -> Log:
    log = Log()
    for _ in range(rng.randint(0, 12)):
        kind: EvidenceKind = rng.choice(("said", "shown", "misconception"))
        level = None if kind == "misconception" else rng.choice(LEVELS)
        log = log.add(
            kind, level, rng.choice(("unaided", "hinted", "ai_written")), current=rng.random() > 0.2
        )
    return log


def test_properties_hold_for_random_sequences() -> None:
    rng = random.Random(2026)
    for _ in range(300):
        log = _random_log(rng)
        s = log.state()
        ids = [e.id for e in log.items]
        current = [e for e in log.items if e.current]

        assert compute_level(reversed(log.items)) == s
        assert set(s.level_after) == set(ids)
        assert (s.level is None) == (not current)
        nulls = {s.level is None, s.confidence is None, s.basis is None, s.last_evidence_at is None}
        assert len(nulls) == 1
        if s.confidence is not None:
            assert 0 <= s.confidence < 1

        no_retracted = compute_level(current)
        assert replace(no_retracted, level_after={}) == replace(s, level_after={})

        previous: Level | None = None
        for i, e in enumerate(log.items):
            if not e.current:
                assert s.level_after[e.id] is None
                continue
            now = compute_level(log.items[: i + 1]).level
            assert s.level_after[e.id] == (now if now != previous else None)
            previous = now


# --- a replacement keeps the replaced piece's place (error review 4.1, 2026-11-05) ---


def _old_piece_corrected(place: bool) -> list[Evidence]:
    """v1 shown can_apply, v2 shown can_explain; v1 then corrected to said understands (v3)."""
    v1 = Evidence(1, "shown", "can_apply", "unaided", "2026-10-01T10:01:00Z", False)
    v2 = Evidence(2, "shown", "can_explain", "unaided", "2026-10-01T10:02:00Z", True)
    at = (v1.recorded_at, v1.id) if place else None
    v3 = Evidence(3, "said", "understands", "unaided", "2026-10-01T10:03:00Z", True, at)
    return [v1, v2, v3]


def test_a_replacement_replays_at_the_old_place() -> None:
    state = compute_level(_old_piece_corrected(place=True))
    assert state.level == "can_explain"  # v2 still stands after the corrected piece
    assert state.level_after == {1: None, 2: "can_explain", 3: "understands"}
    assert (state.basis, state.confidence) == ("shown", 0.5)  # v3 replays first; v2 then raises
    assert state.last_evidence_at == "2026-10-01T10:03:00Z"  # the newest write, not replay order


def test_without_a_place_a_statement_counts_now() -> None:
    assert compute_level(_old_piece_corrected(place=False)).level == "understands"


def test_pieces_at_one_place_follow_their_own_ids() -> None:
    v1 = Evidence(1, "shown", "can_apply", "unaided", "2026-10-01T10:01:00Z", False)
    v2 = Evidence(2, "shown", "can_explain", "unaided", "2026-10-01T10:02:00Z", True)
    place = (v1.recorded_at, v1.id)
    v3 = Evidence(3, "said", "understands", "unaided", "2026-10-01T10:03:00Z", False, place)
    v4 = Evidence(4, "said", "heard_of", "unaided", "2026-10-01T10:04:00Z", True, place)
    state = compute_level([v4, v2, v3, v1])
    assert state.level == "can_explain"
    assert state.level_after == {1: None, 2: "can_explain", 3: None, 4: "heard_of"}


def test_a_place_must_be_a_fixed_form_time() -> None:
    bad = Evidence(1, "said", "understands", "unaided", "2026-10-01T10:01:00Z", True, ("x", 1))
    with pytest.raises(ValueError, match="place"):
        compute_level([bad])


# --- a lesson the user followed: a first mark and nothing else (owner, 2026-11-09) ---


def taught(log: Log) -> Log:
    n = len(log.items) + 1
    at = f"2026-10-01T10:{n:02d}:00Z"
    piece = Evidence(n, "shown", "heard_of", "hinted", at, True, taught=True)
    return Log((*log.items, piece))


def test_taught_sets_a_first_level() -> None:
    s = taught(Log()).state()
    assert (s.level, s.basis, s.level_after) == ("heard_of", "said", {1: "heard_of"})


def test_taught_is_heard_of_whatever_it_states() -> None:
    piece = Evidence(
        1, "shown", "can_explain", "unaided", "2026-10-01T10:01:00Z", True, taught=True
    )
    assert compute_level([piece]).level == "heard_of"


def test_taught_lifts_unknown() -> None:
    assert taught(Log().said("unknown")).state().level == "heard_of"


@pytest.mark.parametrize("level", ["heard_of", "understands", "can_apply", "can_explain"])
def test_taught_changes_nothing_at_a_real_level(level: Level) -> None:
    before = Log().shown(level)
    after = taught(taught(before))
    assert after.state().level == level
    assert conf(after) == conf(before)
    assert after.state().level_after[2] is None


def test_taught_doesnt_add_to_a_slip_streak() -> None:
    slipped = Log().shown("can_apply").shown("heard_of")
    after = taught(slipped)
    assert after.state().level == "can_apply"
    assert conf(after) == conf(slipped)


def test_taught_doesnt_clear_a_slip_streak() -> None:
    slipped = taught(Log().shown("can_apply").shown("heard_of"))
    assert slipped.shown("heard_of").state().level == "heard_of"


def test_real_evidence_rises_above_a_taught_mark() -> None:
    assert taught(Log()).shown("understands").state().level == "understands"


def test_an_untaught_low_piece_still_counts_as_a_slip() -> None:
    assert Log().shown("can_apply").shown("heard_of").shown("heard_of").state().level == "heard_of"
