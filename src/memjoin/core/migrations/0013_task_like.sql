-- 0013: the past task a new one most resembles (phase 4 cycle 12b; docs/decisions.md, "Phase 4
-- cycle 12b"; plan "Time predictions").
--
-- Claude names the task by id and sees only titles; code looks up its real time. The id is
-- stored only if the task was a calibration sample of the same pace when named. It can stop
-- being one later (retracted), so whoever reads it applies that rule again.
--
-- ON DELETE SET NULL: `forget` deletes a task everywhere, so nothing may block on it or keep
-- its number. A later migration that rebuilds `tasks` (as 0009 did) must carry this column.

ALTER TABLE tasks ADD COLUMN like_task_id INTEGER REFERENCES tasks (id) ON DELETE SET NULL;
