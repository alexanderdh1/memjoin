"""Time predictions for a task (phase 4 cycle 12a; plan "Time predictions").

Four predictors within one pace, in minutes, combined by a plain median in log space, because
with little data learned weights lose to their own estimation error (docs/research/
time-estimation.md). Pure: storing them and showing them are later cycles.

- **Samples:** `calibration.samples`, oldest first. Under 3 in the pace nothing is predicted and
  the raw estimate stands. The `user` pace uses its latest 10, so getting faster shows up
  instead of being averaged away.
- **kind:** the median real time of the kind's samples, from 3 of them; else the pace's.
- **scaled:** today's multiplier (`calibration.calibrate`, with its kind blend) times the raw
  estimate. On the `claude` pace a current model with samples of its own shifts it; see
  `_model_shift`.
- **curve:** a Theil-Sen line through (ln raw estimate, ln real time), from 5 samples with 3
  different raw estimates. Outside the raw estimates seen it continues with slope 1, so it
  never bends further than the data goes.
- **like:** the real time of the past task Claude named, found by the caller (cycle 12b).

Nothing here is a hard cap. Claude never sees any of it: only the owner and other systems do.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import median

from memjoin.core.calibration import MIN_SAMPLES, Sample, calibrate, check_raw, sample_logs
from memjoin.core.task_kinds import Pace

USER_LATEST = 10  # the `user` pace's window
MODEL_PRIOR = 3  # a model's own samples at which they weigh as much as all the others
CURVE_MIN_SAMPLES = 5
CURVE_MIN_RAWS = 3


@dataclass(frozen=True, slots=True)
class Predictions:
    """Minutes. `combined` is None under 3 samples of the pace: the raw estimate stands."""

    kind: float | None
    scaled: float | None
    curve: float | None
    like: float | None
    combined: float | None


def predict(
    data: Sequence[Sample],
    kind: str,
    raw_min: float,
    *,
    pace: Pace,
    model: str | None = None,
    like_min: float | None = None,
) -> Predictions:
    """One task's predictions; `data` oldest first, `model` the one doing the task, `like_min`
    the real time of the task it was said to resemble. Only the samples used are validated."""
    check_raw(raw_min)
    if like_min is not None and not 0 < like_min < math.inf:
        raise ValueError(f"a like time is a positive number of minutes, got {like_min}")
    group = [s for s in data if s.pace == pace]
    if pace == "user":
        group = group[-USER_LATEST:]
    factor = calibrate(group, kind, pace=pace).factor  # also refuses a bad kind, pace or sample
    if factor is None:
        return Predictions(None, None, None, None, None)
    by_kind = _kind_median(group, kind)
    scaled = raw_min * factor * _model_shift(group, model, pace)
    curve = _curve(group, raw_min)
    present = [p for p in (by_kind, scaled, curve, like_min) if p is not None]
    combined = math.exp(median(math.log(p) for p in present))
    return Predictions(by_kind, scaled, curve, like_min, combined)


def _minutes(sample: Sample) -> float:
    return sample.active_s / 60


def _kind_median(group: Sequence[Sample], kind: str) -> float:
    own = [_minutes(s) for s in group if s.kind == kind]
    return median(own if len(own) >= MIN_SAMPLES else [_minutes(s) for s in group])


def _model_shift(group: Sequence[Sample], model: str | None, pace: Pace) -> float:
    """How far the current model sits from all models, as a multiplier on the kind-blended
    factor: on top of the blend, so 3 tasks of a new model move every kind halfway. Its samples
    are also in the medians it is compared with, which counts them a little twice; accepted."""
    if pace != "claude" or model is None:
        return 1.0
    own = sample_logs([s for s in group if s.model == model])
    if not own:
        return 1.0
    weight = len(own) / (len(own) + MODEL_PRIOR)
    return math.exp(weight * (median(own) - median(sample_logs(group))))


def _curve(group: Sequence[Sample], raw_min: float) -> float | None:
    if len(group) < CURVE_MIN_SAMPLES or len({s.raw_min for s in group}) < CURVE_MIN_RAWS:
        return None
    points = [(math.log(s.raw_min), math.log(_minutes(s))) for s in group]
    slope = median(
        (y2 - y1) / (x2 - x1) for (x1, y1), (x2, y2) in combinations(points, 2) if x1 != x2
    )
    intercept = median(y - slope * x for x, y in points)
    x = math.log(raw_min)
    seen = [point[0] for point in points]
    inside = min(max(x, min(seen)), max(seen))
    return math.exp(slope * inside + intercept + (x - inside))
