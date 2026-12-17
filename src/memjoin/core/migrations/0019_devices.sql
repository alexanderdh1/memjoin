-- 0019: the PCs that send their work to this database (plan 0015, slice 2).
--
-- - `devices`: one row per outbox, not per PC name. `uuid` is the outbox's own random id and
--   `last_seq` the highest item applied from it, so a PC whose outbox was lost starts again
--   at 1 under a new row and nothing new is taken for old. The old row is retired, which frees
--   its name.
-- - `applied`: one row per item, written in the same transaction as the item's changes, so a
--   repeated item changes nothing and gets the same answer. `result` holds ids and error
--   types, never a record's text. Rows may be pruned: `last_seq` still knows the item.
-- - `sessions.device_id`: the PC a session ran on. NULL: this machine itself, as every session
--   before this migration.

CREATE TABLE devices (
    id         INTEGER PRIMARY KEY,
    uuid       TEXT NOT NULL UNIQUE CHECK (length(uuid) > 0),
    name       TEXT NOT NULL
        CHECK (length(name) BETWEEN 1 AND 32 AND name NOT GLOB '*[^abcdefghijklmnopqrstuvwxyz0123456789-]*'),
    added_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', added_at) IS added_at AND added_at NOT GLOB '*T24*'),
    last_seq   INTEGER NOT NULL DEFAULT 0 CHECK (last_seq >= 0),
    heard_at   TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', heard_at) IS heard_at AND heard_at NOT GLOB '*T24*'),
    retired_at TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', retired_at) IS retired_at
               AND retired_at NOT GLOB '*T24*')
) STRICT;

CREATE UNIQUE INDEX devices_name ON devices (name) WHERE retired_at IS NULL;

CREATE TABLE applied (
    device_id INTEGER NOT NULL REFERENCES devices (id),
    seq       INTEGER NOT NULL CHECK (seq > 0),
    status    TEXT NOT NULL CHECK (status IN ('applied', 'failed')),
    at        TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', at) IS at AND at NOT GLOB '*T24*'),
    result    TEXT NOT NULL CHECK (json_valid(result) AND json_type(result) = 'object'),
    PRIMARY KEY (device_id, seq)
) STRICT, WITHOUT ROWID;

ALTER TABLE sessions ADD COLUMN device_id INTEGER REFERENCES devices (id);
