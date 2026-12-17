-- 0010: a session is going or ended (`ended_at`), and `status` is only its queue state
-- (slice 6b, owner decision 1, docs/plans/0007-slice-6b-checkpoint.md; design chunk 2).
--
-- - `status`: `open` becomes `idle` (nothing queued yet). Until v9, `open` held exactly when
--   `ended_at` was empty, so the mapping loses nothing. An `open` row with `ended_at` set
--   (v9's CHECKs allow it; core never wrote one) becomes `idle` too.
-- - `checkpoint_at`: the last checkpoint of a going session (PreCompact, the daily check).
-- - A new table CHECK: a going session is `pending` or `running` only with `checkpoint_at`
--   set, so the queue order and the copy retry always have a time. No such row exists before
--   this version; one written by hand gets `checkpoint_at = started_at`, so the copy-back
--   can't fail on it.
-- - Rebuilt like 0009: copy to a temp table, drop, recreate with the same columns and CHECKs,
--   copy back with the same ids, then the index, then the search triggers (after the copy, so
--   the insert trigger doesn't add search docs twice; DROP's implicit delete fires none, so
--   the existing search docs stay). `id` keeps INTEGER PRIMARY KEY without AUTOINCREMENT, as
--   0009 decided for sessions. No `ALTER TABLE … RENAME`: other tables' references name
--   `sessions` and stay valid. `defer_foreign_keys` holds the checks until COMMIT; a
--   reference that was already broken fails the COMMIT and the database stays at v9.

PRAGMA defer_foreign_keys = ON;

CREATE TEMP TABLE sessions_old AS SELECT * FROM sessions;
DROP TABLE sessions;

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
    status         TEXT NOT NULL DEFAULT 'idle'
        CHECK (status IN ('idle', 'pending', 'running', 'done', 'skipped', 'failed')),
    read_upto      INTEGER NOT NULL DEFAULT 0 CHECK (read_upto >= 0),
    attempts       INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    summary        TEXT CHECK (length(summary) <= 300),
    claimed_at     TEXT
        CHECK ((strftime('%Y-%m-%dT%H:%M:%SZ', claimed_at) IS claimed_at
                AND claimed_at NOT GLOB '*T24*')
               AND (claimed_at IS NULL OR status = 'running')),
    model          TEXT CHECK (length(model) BETWEEN 1 AND 100),
    forgotten_at   TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', forgotten_at) IS forgotten_at
               AND forgotten_at NOT GLOB '*T24*'),
    checkpoint_at  TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', checkpoint_at) IS checkpoint_at
               AND checkpoint_at NOT GLOB '*T24*'),
    CHECK (ended_at IS NULL OR ended_at >= started_at),
    CHECK (parent_id IS NULL OR parent_id <> id),
    CHECK (ended_at IS NOT NULL OR status NOT IN ('pending', 'running')
           OR checkpoint_at IS NOT NULL)
) STRICT;

INSERT INTO sessions (
    id, uuid, ext_id, client, parent_id, cwd, started_at, ended_at, end_reason,
    transcript_src, copied_at, status, read_upto, attempts, summary, claimed_at, model,
    forgotten_at, checkpoint_at
)
SELECT
    id, uuid, ext_id, client, parent_id, cwd, started_at, ended_at, end_reason,
    transcript_src, copied_at,
    CASE status WHEN 'open' THEN 'idle' ELSE status END,
    read_upto, attempts, summary, claimed_at, model, forgotten_at,
    CASE WHEN ended_at IS NULL AND status IN ('pending', 'running') THEN started_at END
FROM sessions_old ORDER BY id;

DROP TABLE sessions_old;

CREATE INDEX sessions_status ON sessions (status);

CREATE TRIGGER sessions_search_ai AFTER INSERT ON sessions WHEN new.summary IS NOT NULL BEGIN
    INSERT INTO search_docs (kind, ref_id, body) VALUES ('session', new.id, new.summary);
END;

CREATE TRIGGER sessions_search_au_set AFTER UPDATE OF summary ON sessions
    WHEN old.summary IS NOT NULL AND new.summary IS NOT NULL BEGIN
    UPDATE search_docs SET body = new.summary WHERE kind = 'session' AND ref_id = new.id;
END;

CREATE TRIGGER sessions_search_au_add AFTER UPDATE OF summary ON sessions
    WHEN old.summary IS NULL AND new.summary IS NOT NULL BEGIN
    INSERT INTO search_docs (kind, ref_id, body) VALUES ('session', new.id, new.summary);
END;

CREATE TRIGGER sessions_search_au_clear AFTER UPDATE OF summary ON sessions
    WHEN new.summary IS NULL BEGIN
    DELETE FROM search_docs WHERE kind = 'session' AND ref_id = new.id;
END;

CREATE TRIGGER sessions_search_ad AFTER DELETE ON sessions BEGIN
    DELETE FROM search_docs WHERE kind = 'session' AND ref_id = old.id;
END;
