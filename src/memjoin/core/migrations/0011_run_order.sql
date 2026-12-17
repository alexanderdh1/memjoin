-- 0011: a run's parts keep their claim order (slice 6b cycle 4, design chunk 9).
--
-- `batch show` renders a run's later pages again from `run_sessions`, and they must match
-- what `next` printed. The parts used to be ordered by the session's `ended_at`, which was
-- fixed once a session was claimed. Since 0010 a going session can be claimed, then end or
-- resume during the run, so its queue key moves. `position` is the part's index in the claim
-- order (0, 1, …), written by `start_run`. Runs from before this version have NULL and keep
-- the old order: their sessions had all ended when claimed. NULLs never collide in the index.

ALTER TABLE run_sessions ADD COLUMN position INTEGER CHECK (position >= 0);

CREATE UNIQUE INDEX run_sessions_position ON run_sessions (run_id, position);
