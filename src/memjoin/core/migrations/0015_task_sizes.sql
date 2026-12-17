-- 0015: how big a finished task of Claude's was (phase 4 cycle 12d; docs/decisions.md, "Phase 4
-- cycle 12d"; plan "Time predictions").
--
-- Counts only, read from the task's transcripts when it finishes, and read again if it is
-- finished again, so the size stays the partner of the real time. No row: the user's pace, a
-- task from before this version, or a transcript that couldn't be read (unknown is not zero).
-- A task reopened and then dropped keeps its row: whoever reads this applies the sample rule.
-- No predictor reads it yet. ON DELETE CASCADE: `forget` of a task takes its row.

CREATE TABLE task_sizes (
    task_id    INTEGER PRIMARY KEY REFERENCES tasks (id) ON DELETE CASCADE,
    files      INTEGER NOT NULL CHECK (files >= 0),
    lines      INTEGER NOT NULL CHECK (lines >= 0),
    tool_calls INTEGER NOT NULL CHECK (tool_calls >= 0),
    turns      INTEGER NOT NULL CHECK (turns >= 0)
) STRICT;
