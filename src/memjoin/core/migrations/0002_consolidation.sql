-- 0002: consolidation runs, which session lines each run read, the run behind each change,
-- and the queue lease. Design: docs/design.md chunk 2 ("The queue", `consolidation_runs`)
-- and chunk 9. Instants as in 0001: YYYY-MM-DDTHH:MM:SSZ (UTC), hour 24 refused.

CREATE TABLE consolidation_runs (
    id          INTEGER PRIMARY KEY,
    uuid        TEXT NOT NULL UNIQUE,
    started_at  TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', started_at) IS started_at
               AND started_at NOT GLOB '*T24*'),
    finished_at TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', finished_at) IS finished_at
               AND finished_at NOT GLOB '*T24*'),
    provider    TEXT NOT NULL CHECK (provider IN ('cc-skill', 'claude-p')),
    model       TEXT CHECK (length(model) > 0),
    status      TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'done', 'failed', 'reverted')),
    -- counts per change kind and batch_tokens (JSON object)
    stats       TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(stats) AND json_type(stats) = 'object'),
    -- refused changes as [{"op": …, "rule": …}] only: a refused change may hold exactly what the
    -- never-store rules catch, so its content is never stored (for /memory-review, slice 6)
    rejections  TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(rejections) AND json_type(rejections) = 'array'),
    CHECK (finished_at IS NULL OR finished_at >= started_at),
    CHECK ((status = 'running') = (finished_at IS NULL))
) STRICT;

-- Which lines of which session a run read. Lines are counted in the transcript copy:
-- `from_line` is the first line read, `to_line` the session's new `read_upto` (exclusive).
-- A session split into parts appears once per part.
CREATE TABLE run_sessions (
    run_id     INTEGER NOT NULL REFERENCES consolidation_runs (id),
    session_id INTEGER NOT NULL REFERENCES sessions (id),
    from_line  INTEGER NOT NULL CHECK (from_line >= 0),
    to_line    INTEGER NOT NULL CHECK (to_line > from_line),
    PRIMARY KEY (run_id, session_id, from_line)
) STRICT, WITHOUT ROWID;

CREATE INDEX run_sessions_session ON run_sessions (session_id);

-- The run that made a change; NULL for in-chat and manual writes.
ALTER TABLE record_events ADD COLUMN run_id INTEGER REFERENCES consolidation_runs (id);
CREATE INDEX record_events_run ON record_events (run_id);

-- The queue lease: set when /consolidate claims a session and only while it is 'running'
-- (core clears it in the same update that releases, finishes or fails the session). A lease
-- older than 1 h counts as a crash and the session goes back to 'pending'.
ALTER TABLE sessions ADD COLUMN claimed_at TEXT
    CHECK ((strftime('%Y-%m-%dT%H:%M:%SZ', claimed_at) IS claimed_at
            AND claimed_at NOT GLOB '*T24*')
           AND (claimed_at IS NULL OR status = 'running'));
