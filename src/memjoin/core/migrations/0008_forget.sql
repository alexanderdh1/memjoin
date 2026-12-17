-- 0008: what `memlayer forget` leaves behind so forgotten text never comes back (slice 6;
-- docs/design.md chunk 2 "Forgotten lines stay blank", chunk 10 "forget"). No content at all.
--
-- - `forgotten_lines`: transcript-copy lines (0-based, as in `s41#12`) that forget blanked;
--   every later copy of that session blanks them again, because each copy replaces the
--   previous one from Claude Code's own file.
-- - `forgotten_entries`: Claude Code's own per-entry `uuid` of every blanked line. A resume or
--   fork under a new session id, or `memlayer import`, brings the same entries back at other
--   line numbers; they are blanked by this identifier wherever they appear.
-- - `sessions.forgotten_at`: a session forgotten as a whole is a tombstone (its row stays,
--   time events point at it): never copied, reopened, queued or imported again.

CREATE TABLE forgotten_lines (
    session_id INTEGER NOT NULL REFERENCES sessions (id),
    line       INTEGER NOT NULL CHECK (line >= 0),
    PRIMARY KEY (session_id, line)
) STRICT, WITHOUT ROWID;

CREATE TABLE forgotten_entries (
    entry_uuid TEXT PRIMARY KEY CHECK (length(entry_uuid) BETWEEN 1 AND 100)
) STRICT, WITHOUT ROWID;

ALTER TABLE sessions ADD COLUMN forgotten_at TEXT
    CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', forgotten_at) IS forgotten_at
           AND forgotten_at NOT GLOB '*T24*');
