-- 0014: what was predicted for a task when it started (phase 4 cycle 12c; docs/decisions.md,
-- "Time predictions: combine, don't pick"; plan "Time predictions").
--
-- One row per task, written with the task and never updated, in minutes. NULL: that predictor
-- had nothing to say. No row: under 3 samples of the pace, or a task from before this version
-- (those are not replayed). The raw estimate, pace, kind and real time are on the task.
--
-- Claude never sees these. ON DELETE CASCADE: `forget` of a task takes its row. Other tasks'
-- rows stay, though a forgotten task may have been among the samples behind them.

CREATE TABLE task_predictions (
    task_id      INTEGER PRIMARY KEY REFERENCES tasks (id) ON DELETE CASCADE,
    kind_min     REAL CHECK (kind_min IS NULL OR kind_min > 0),
    scaled_min   REAL CHECK (scaled_min IS NULL OR scaled_min > 0),
    curve_min    REAL CHECK (curve_min IS NULL OR curve_min > 0),
    like_min     REAL CHECK (like_min IS NULL OR like_min > 0),
    combined_min REAL NOT NULL CHECK (combined_min > 0)
) STRICT;
