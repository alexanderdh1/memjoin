-- 0022: `memjoin forget` on every PC (plan 0015, slice 7a).
--
-- - `forgotten`: the uuid of each record (and its events) and each session that `forget` took
--   away, never its text.
--   It reaches the PCs with their copy, so each knows that it still has something to clean, and
--   can tell a server that was restored from an older backup what to forget again.
-- - `devices.forgot`: the fingerprint of the list (`core.forgotten`) that this PC has cleaned up
--   to, by its own word. Not a number: after a restore, numbers would start again below it.

CREATE TABLE forgotten (
    uuid TEXT PRIMARY KEY CHECK (length(uuid) BETWEEN 1 AND 100),
    at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', at) IS at AND at NOT GLOB '*T24*')
) STRICT, WITHOUT ROWID;

ALTER TABLE devices ADD COLUMN forgot TEXT;
