-- 0012: whose pace set a task's time (phase 4 cycle 11; docs/decisions.md, "Calibration by
-- pace").
--
-- `claude` or `user`: who dictated the tempo, not who typed. A lesson the user steps through,
-- or work the user does alone, is `user`. Tasks so far take it from their kind, which is right
-- for every one of them: `reading` and `exercise` are the user's, the rest Claude's. The two
-- groups calibrate apart and never blend. Kinds are checked in core, so this list is a fact
-- about the data at this version, not a rule the database keeps.

ALTER TABLE tasks ADD COLUMN pace TEXT NOT NULL DEFAULT 'claude' CHECK (pace IN ('claude', 'user'));

UPDATE tasks SET pace = 'user' WHERE kind IN ('reading', 'exercise');
