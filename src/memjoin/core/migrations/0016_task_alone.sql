-- 0016: how much of a task the user spent alone (docs/decisions.md, "Alone / with-Claude split",
-- owner 2026-11-18).
--
-- Seconds of `active_s`, for a reading or exercise task at the user's pace: a gap after a Stop
-- that declared its own wait, or any other gap over 5 min; with Claude is `active_s - alone_s`.
-- Computed with `active_s` and written in the same UPDATE. NULL: another kind or pace, or a task
-- not recomputed since this version (`memlayer recompute` fills it in). The user's own data,
-- shown only in `memlayer stats`; never on the card or through MCP.

ALTER TABLE tasks ADD COLUMN alone_s INTEGER CHECK (alone_s >= 0 AND alone_s <= active_s);
