-- 0018: a consolidation run may be a study import (provider `study-import`; study import
-- cycle 3, docs/decisions.md "Study import cycle 3"). One run per imported course file, writer
-- `importer`, so `memlayer revert` can undo a file as it undoes a consolidation run.
--
-- - SQLite can't alter a CHECK, so `consolidation_runs` is rebuilt with 0002's DDL, only the
--   provider list widened. The pattern is 0004's and 0009's: copy into a temp table, drop,
--   recreate, copy back with the same ids (named columns, never `*`), then drop the temp table.
--   No `ALTER TABLE … RENAME` (see 0004). The UNIQUE on uuid recreates its index; the table
--   has no other indexes or triggers.
-- - run_sessions, record_events, concept_evidence and concept_relations refer to it, with no
--   ON DELETE action. This file never toggles `PRAGMA foreign_keys` and never begins or
--   commits: the runner applies it in one transaction with foreign keys off and checks them
--   before COMMIT (wave 2, A1.12), so a broken reference rolls it back and leaves v17.
-- - Session runs (`queue.start_run`) still take only cc-skill and claude-p.

CREATE TEMP TABLE consolidation_runs_old AS
    SELECT id, uuid, started_at, finished_at, provider, model, status, stats, rejections FROM consolidation_runs;

DROP TABLE consolidation_runs;

CREATE TABLE consolidation_runs (
    id          INTEGER PRIMARY KEY,
    uuid        TEXT NOT NULL UNIQUE,
    started_at  TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', started_at) IS started_at
               AND started_at NOT GLOB '*T24*'),
    finished_at TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', finished_at) IS finished_at
               AND finished_at NOT GLOB '*T24*'),
    provider    TEXT NOT NULL CHECK (provider IN ('cc-skill', 'claude-p', 'study-import')),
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

INSERT INTO consolidation_runs (id, uuid, started_at, finished_at, provider, model, status, stats, rejections)
    SELECT id, uuid, started_at, finished_at, provider, model, status, stats, rejections FROM consolidation_runs_old ORDER BY id;

DROP TABLE temp.consolidation_runs_old;
