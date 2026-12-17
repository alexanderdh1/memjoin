-- 0001: sessions, episodes, facts, people, their shared history, time events, injection log.
-- Design: docs/design.md chunks 1, 2, 5 (time_events), 8 (injection log).
-- Instants: YYYY-MM-DDTHH:MM:SSZ (UTC). World-time dates: YYYY-MM-DD (local calendar).
-- `strftime(...) IS x` / `date(x) IS x` accept only that exact form of a real calendar value
-- (NULL passes: the column's NOT NULL decides). SQLite echoes hour 24 unchanged, so it is
-- refused separately.
-- valid_to = valid_from is allowed: an empty interval, e.g. a key-slot successor that starts
-- the day the old holder started.

CREATE TABLE sessions (
    id             INTEGER PRIMARY KEY,
    uuid           TEXT NOT NULL UNIQUE,
    ext_id         TEXT NOT NULL UNIQUE,
    client         TEXT NOT NULL CHECK (client IN ('claude-code', 'sdk')),
    parent_id      INTEGER REFERENCES sessions (id),
    cwd            TEXT NOT NULL,
    started_at     TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', started_at) IS started_at AND started_at NOT GLOB '*T24*'),
    ended_at       TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', ended_at) IS ended_at AND ended_at NOT GLOB '*T24*'),
    end_reason     TEXT,
    transcript_src TEXT,
    copied_at      TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', copied_at) IS copied_at AND copied_at NOT GLOB '*T24*'),
    status         TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'pending', 'running', 'done', 'skipped', 'failed')),
    read_upto      INTEGER NOT NULL DEFAULT 0 CHECK (read_upto >= 0),
    attempts       INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    summary        TEXT CHECK (length(summary) <= 300),
    CHECK (ended_at IS NULL OR ended_at >= started_at),
    CHECK (parent_id IS NULL OR parent_id <> id)
) STRICT;

CREATE INDEX sessions_status ON sessions (status);

CREATE TABLE episodes (
    id            INTEGER PRIMARY KEY,
    uuid          TEXT NOT NULL UNIQUE,
    kind          TEXT NOT NULL
        CHECK (kind IN ('education', 'work', 'project', 'activity', 'other')),
    parent_id     INTEGER REFERENCES episodes (id),
    title         TEXT NOT NULL CHECK (length(title) > 0),
    path          TEXT CHECK (path IS NULL OR kind = 'project'),
    valid_from    TEXT CHECK (date(valid_from) IS valid_from),
    valid_to      TEXT CHECK (date(valid_to) IS valid_to),
    expected_end  TEXT CHECK (date(expected_end) IS expected_end),
    sensitive     INTEGER NOT NULL DEFAULT 0 CHECK (sensitive IN (0, 1)),
    record_status TEXT NOT NULL DEFAULT 'current'
        CHECK (record_status IN ('current', 'corrected', 'retracted')),
    corrected_by  INTEGER REFERENCES episodes (id),
    recorded_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK (valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from),
    CHECK ((record_status = 'corrected') = (corrected_by IS NOT NULL)),
    CHECK (parent_id IS NULL OR parent_id <> id),
    CHECK (corrected_by IS NULL OR corrected_by <> id)
) STRICT;

CREATE INDEX episodes_parent ON episodes (parent_id);

CREATE TABLE facts (
    id            INTEGER PRIMARY KEY,
    uuid          TEXT NOT NULL UNIQUE,
    text          TEXT NOT NULL CHECK (length(text) > 0),
    category      TEXT NOT NULL
        CHECK (category IN ('identity', 'situation', 'preference', 'tooling', 'goal',
                            'constraint', 'interest', 'learning', 'other')),
    key           TEXT  -- <scope>.<attribute>: lowercase snake_case, exactly one dot
        CHECK (key GLOB '[a-z]*.[a-z]*' AND key NOT GLOB '*.*.*'
               AND key NOT GLOB '*[^a-z0-9_.]*'),
    episode_id    INTEGER REFERENCES episodes (id),
    keywords      TEXT,
    sensitive     INTEGER NOT NULL DEFAULT 0 CHECK (sensitive IN (0, 1)),
    confidence    REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    valid_from    TEXT CHECK (date(valid_from) IS valid_from),
    valid_to      TEXT CHECK (date(valid_to) IS valid_to),
    expected_end  TEXT CHECK (date(expected_end) IS expected_end),
    record_status TEXT NOT NULL DEFAULT 'current'
        CHECK (record_status IN ('current', 'corrected', 'retracted')),
    corrected_by  INTEGER REFERENCES facts (id),
    recorded_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK (valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from),
    CHECK ((record_status = 'corrected') = (corrected_by IS NOT NULL)),
    CHECK (corrected_by IS NULL OR corrected_by <> id)
) STRICT;

CREATE INDEX facts_episode ON facts (episode_id);
CREATE INDEX facts_category ON facts (category);
-- Key slot: at most one open-ended current holder per key and episode. The key-slot rule in
-- core ends the old holder (sets valid_to) before inserting the new one.
CREATE UNIQUE INDEX facts_open_key_slot ON facts (key, ifnull(episode_id, 0))
    WHERE key IS NOT NULL AND record_status = 'current' AND valid_to IS NULL;

-- Names with a role in one of the user's episodes, nothing else (design chunk 1, `people`).
CREATE TABLE people (
    id            INTEGER PRIMARY KEY,
    uuid          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 60),
    role          TEXT NOT NULL CHECK (length(role) BETWEEN 1 AND 40),
    episode_id    INTEGER NOT NULL REFERENCES episodes (id),
    valid_from    TEXT CHECK (date(valid_from) IS valid_from),
    valid_to      TEXT CHECK (date(valid_to) IS valid_to),
    record_status TEXT NOT NULL DEFAULT 'current'
        CHECK (record_status IN ('current', 'corrected', 'retracted')),
    corrected_by  INTEGER REFERENCES people (id),
    recorded_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK (valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from),
    CHECK ((record_status = 'corrected') = (corrected_by IS NOT NULL)),
    CHECK (corrected_by IS NULL OR corrected_by <> id)
) STRICT;

CREATE INDEX people_episode ON people (episode_id);

-- Provenance and lineage for facts, episodes and people (owner decision 2026-11-01:
-- one shared table instead of `fact_events`). Each row is about exactly one record.
-- `run_id` (consolidation runs) is added by slice 2's migration.
CREATE TABLE record_events (
    id          INTEGER PRIMARY KEY,
    uuid        TEXT NOT NULL UNIQUE,
    fact_id     INTEGER REFERENCES facts (id),
    episode_id  INTEGER REFERENCES episodes (id),
    person_id   INTEGER REFERENCES people (id),
    action      TEXT NOT NULL
        CHECK (action IN ('created', 'confirmed', 'ended', 'corrected', 'retracted',
                          'reopened', 'restored')),
    session_id  INTEGER REFERENCES sessions (id),
    source      TEXT NOT NULL CHECK (source IN ('stated', 'observed', 'confirmed')),
    excerpt     TEXT CHECK (length(excerpt) <= 200),
    reason      TEXT CHECK (length(reason) > 0),
    recorded_at TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK ((fact_id IS NOT NULL) + (episode_id IS NOT NULL) + (person_id IS NOT NULL) = 1),
    CHECK (action NOT IN ('corrected', 'retracted') OR reason IS NOT NULL)
) STRICT;

CREATE INDEX record_events_fact ON record_events (fact_id);
CREATE INDEX record_events_episode ON record_events (episode_id);
CREATE INDEX record_events_person ON record_events (person_id);
CREATE INDEX record_events_session ON record_events (session_id);

-- Raw hook events, append-only (design chunk 5).
CREATE TABLE time_events (
    id         INTEGER PRIMARY KEY,
    uuid       TEXT NOT NULL UNIQUE,
    session_id INTEGER NOT NULL REFERENCES sessions (id),
    agent_id   TEXT,
    kind       TEXT NOT NULL
        CHECK (kind IN ('start', 'prompt', 'stop', 'permission', 'tool',
                        'agent_start', 'agent_stop', 'end')),
    at         TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', at) IS at AND at NOT GLOB '*T24*'),
    window_s   INTEGER CHECK (window_s IS NULL OR (kind = 'stop' AND window_s > 0))
) STRICT;

CREATE INDEX time_events_session_at ON time_events (session_id, at);

-- What memlayer put into Claude's context, with its size (design chunk 8).
CREATE TABLE injection_log (
    id         INTEGER PRIMARY KEY,
    uuid       TEXT NOT NULL UNIQUE,
    session_id INTEGER NOT NULL REFERENCES sessions (id),
    source     TEXT NOT NULL CHECK (source IN ('card', 'prompt') OR source GLOB 'tool:?*'),
    at         TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', at) IS at AND at NOT GLOB '*T24*'),
    tokens     INTEGER NOT NULL CHECK (tokens >= 0),
    chars      INTEGER NOT NULL CHECK (chars >= 0),
    refs       TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(refs) AND json_type(refs) = 'array'),
    truncated  INTEGER NOT NULL DEFAULT 0 CHECK (truncated IN (0, 1))
) STRICT;

CREATE INDEX injection_log_session ON injection_log (session_id);
