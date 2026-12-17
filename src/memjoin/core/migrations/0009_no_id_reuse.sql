-- 0009: record ids are never handed out again after `memlayer forget` (slice 6 cycle 10b;
-- owner decision 6, docs/plans/0006-slice-6-owner-tools.md). Supersedes 0004's note "rows are
-- never deleted, so no id is reused": forget deletes rows.
--
-- - Without AUTOINCREMENT SQLite gives a new row max(id) + 1, so deleting the newest record
--   would let the next insert take its id (`forget f50`, then the next `remember` is f50
--   again), and a session still holding the old f50 could `fix` the wrong record. With
--   AUTOINCREMENT, `sqlite_sequence` remembers the largest id ever used.
-- - Rebuilt: the forgettable tables whose ids are shown (f, e, p, t, c, v, l, d) or stored in
--   other rows: facts, episodes, people, tasks, concepts, concept_evidence, concept_relations,
--   domains. Not rebuilt: sessions (a forgotten session stays as a tombstone row);
--   record_events and task_spans (forget deletes them, but their ids are never shown or
--   referenced); search_docs (its ids are FTS rowids only); runs, time events and the
--   injection log (never deleted).
-- - Each table: copy to a temp table, drop, recreate with the same DDL plus AUTOINCREMENT,
--   copy back with the same ids, then its indexes, then its search triggers (after the copy,
--   so the insert trigger doesn't add search docs twice). Inserting explicit ids seeds
--   `sqlite_sequence` with each table's largest id. No `ALTER TABLE … RENAME` (see 0004).
-- - Other tables reference these, and `foreign_keys` stays on (the runner forbids toggling
--   it), so `defer_foreign_keys` holds the checks until COMMIT (it resets there). DROP's
--   implicit delete fires no triggers and no table has ON DELETE actions, so nothing else
--   changes. A reference that was already broken (written with foreign keys off) makes the
--   COMMIT fail: the runner rolls back and the database stays at v8.
-- - Known limit: the counter starts at the largest id still present. An id deleted while it
--   was the largest, before this migration, left no trace and can be handed out once more.

PRAGMA defer_foreign_keys = ON;

-- facts
CREATE TEMP TABLE facts_old AS SELECT * FROM facts;
DROP TABLE facts;

CREATE TABLE facts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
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
    domain_id     INTEGER REFERENCES domains (id)
        CHECK (domain_id IS NULL OR category = 'learning'),
    corrects      INTEGER REFERENCES facts (id),
    CHECK (valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from),
    CHECK ((record_status = 'corrected') = (corrected_by IS NOT NULL)),
    CHECK (corrected_by IS NULL OR corrected_by <> id)
) STRICT;
INSERT INTO facts (id, uuid, text, category, key, episode_id, keywords, sensitive, confidence, valid_from, valid_to, expected_end, record_status, corrected_by, recorded_at, domain_id, corrects)
    SELECT id, uuid, text, category, key, episode_id, keywords, sensitive, confidence, valid_from, valid_to, expected_end, record_status, corrected_by, recorded_at, domain_id, corrects FROM facts_old;
DROP TABLE facts_old;
CREATE INDEX facts_episode ON facts (episode_id);
CREATE INDEX facts_category ON facts (category);
CREATE INDEX facts_domain ON facts (domain_id);
CREATE UNIQUE INDEX facts_open_key_slot ON facts (key, ifnull(episode_id, 0), ifnull(domain_id, 0))
    WHERE key IS NOT NULL AND record_status = 'current' AND valid_to IS NULL;

CREATE TRIGGER facts_search_ai AFTER INSERT ON facts BEGIN
    INSERT INTO search_docs (kind, ref_id, body, keywords)
        VALUES ('fact', new.id, new.text || coalesce(' ' || new.key, ''), new.keywords);
END;

CREATE TRIGGER facts_search_au AFTER UPDATE OF text, key, keywords ON facts BEGIN
    UPDATE search_docs
        SET body = new.text || coalesce(' ' || new.key, ''), keywords = new.keywords
        WHERE kind = 'fact' AND ref_id = new.id;
END;

CREATE TRIGGER facts_search_ad AFTER DELETE ON facts BEGIN
    DELETE FROM search_docs WHERE kind = 'fact' AND ref_id = old.id;
END;

-- concept_relations
CREATE TEMP TABLE concept_relations_old AS SELECT * FROM concept_relations;
DROP TABLE concept_relations;

CREATE TABLE concept_relations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid          TEXT NOT NULL UNIQUE,
    from_id       INTEGER NOT NULL REFERENCES concepts (id),
    to_id         INTEGER NOT NULL REFERENCES concepts (id),
    kind          TEXT NOT NULL CHECK (kind IN ('requires', 'related_to')),
    source        TEXT NOT NULL CHECK (source IN ('model', 'stated')),
    session_id    INTEGER REFERENCES sessions (id),
    run_id        INTEGER REFERENCES consolidation_runs (id),
    record_status TEXT NOT NULL DEFAULT 'current'
        CHECK (record_status IN ('current', 'retracted')),
    recorded_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK (from_id <> to_id)
) STRICT;
INSERT INTO concept_relations (id, uuid, from_id, to_id, kind, source, session_id, run_id, record_status, recorded_at)
    SELECT id, uuid, from_id, to_id, kind, source, session_id, run_id, record_status, recorded_at FROM concept_relations_old;
DROP TABLE concept_relations_old;
CREATE INDEX concept_relations_from ON concept_relations (from_id);
CREATE INDEX concept_relations_to ON concept_relations (to_id);
CREATE INDEX concept_relations_run ON concept_relations (run_id);
CREATE UNIQUE INDEX concept_relations_current ON concept_relations (from_id, to_id, kind)
    WHERE record_status = 'current';

-- episodes
CREATE TEMP TABLE episodes_old AS SELECT * FROM episodes;
DROP TABLE episodes;

CREATE TABLE episodes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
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
    keywords      TEXT,
    corrects      INTEGER REFERENCES episodes (id),
    CHECK (valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from),
    CHECK ((record_status = 'corrected') = (corrected_by IS NOT NULL)),
    CHECK (parent_id IS NULL OR parent_id <> id),
    CHECK (corrected_by IS NULL OR corrected_by <> id)
) STRICT;
INSERT INTO episodes (id, uuid, kind, parent_id, title, path, valid_from, valid_to, expected_end, sensitive, record_status, corrected_by, recorded_at, keywords, corrects)
    SELECT id, uuid, kind, parent_id, title, path, valid_from, valid_to, expected_end, sensitive, record_status, corrected_by, recorded_at, keywords, corrects FROM episodes_old;
DROP TABLE episodes_old;
CREATE INDEX episodes_parent ON episodes (parent_id);

CREATE TRIGGER episodes_search_ai AFTER INSERT ON episodes BEGIN
    INSERT INTO search_docs (kind, ref_id, body, keywords)
        VALUES ('episode', new.id, new.title, new.keywords);
END;

CREATE TRIGGER episodes_search_au AFTER UPDATE OF title, keywords ON episodes BEGIN
    UPDATE search_docs SET body = new.title, keywords = new.keywords
        WHERE kind = 'episode' AND ref_id = new.id;
END;

CREATE TRIGGER episodes_search_ad AFTER DELETE ON episodes BEGIN
    DELETE FROM search_docs WHERE kind = 'episode' AND ref_id = old.id;
END;

-- tasks
CREATE TEMP TABLE tasks_old AS SELECT * FROM tasks;
DROP TABLE tasks;

CREATE TABLE tasks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid          TEXT NOT NULL UNIQUE,
    title         TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 80),
    kind          TEXT NOT NULL CHECK (length(kind) BETWEEN 1 AND 20),
    domain_id     INTEGER REFERENCES domains (id),
    mode          TEXT NOT NULL CHECK (mode IN ('learn', 'build')),
    model         TEXT CHECK (length(model) > 0),
    episode_id    INTEGER REFERENCES episodes (id),
    estimate_min  REAL CHECK (estimate_min BETWEEN 1 AND 1440),
    declared_s    INTEGER NOT NULL DEFAULT 0 CHECK (declared_s >= 0),
    status        TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'done', 'dropped')),
    started_at    TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', started_at) IS started_at AND started_at NOT GLOB '*T24*'),
    ended_at      TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', ended_at) IS ended_at AND ended_at NOT GLOB '*T24*'),
    active_s      INTEGER NOT NULL DEFAULT 0 CHECK (active_s >= 0),
    todo_uuid     TEXT CHECK (length(todo_uuid) = 36),
    record_status TEXT NOT NULL DEFAULT 'current' CHECK (record_status IN ('current', 'retracted')),
    recorded_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK ((status = 'active') = (ended_at IS NULL)),
    CHECK (ended_at IS NULL OR ended_at >= started_at)
) STRICT;
INSERT INTO tasks (id, uuid, title, kind, domain_id, mode, model, episode_id, estimate_min, declared_s, status, started_at, ended_at, active_s, todo_uuid, record_status, recorded_at)
    SELECT id, uuid, title, kind, domain_id, mode, model, episode_id, estimate_min, declared_s, status, started_at, ended_at, active_s, todo_uuid, record_status, recorded_at FROM tasks_old;
DROP TABLE tasks_old;
CREATE INDEX tasks_episode ON tasks (episode_id);
CREATE INDEX tasks_domain ON tasks (domain_id);

CREATE TRIGGER tasks_search_ai AFTER INSERT ON tasks BEGIN
    INSERT INTO search_docs (kind, ref_id, body, keywords)
        VALUES ('task', new.id, new.title, new.kind);
END;

CREATE TRIGGER tasks_search_au AFTER UPDATE OF title, kind ON tasks BEGIN
    UPDATE search_docs SET body = new.title, keywords = new.kind
        WHERE kind = 'task' AND ref_id = new.id;
END;

CREATE TRIGGER tasks_search_ad AFTER DELETE ON tasks BEGIN
    DELETE FROM search_docs WHERE kind = 'task' AND ref_id = old.id;
END;

-- concept_evidence
CREATE TEMP TABLE concept_evidence_old AS SELECT * FROM concept_evidence;
DROP TABLE concept_evidence;

CREATE TABLE concept_evidence (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid          TEXT NOT NULL UNIQUE,
    concept_id    INTEGER NOT NULL REFERENCES concepts (id),
    kind          TEXT NOT NULL CHECK (kind IN ('said', 'shown', 'misconception')),
    level         TEXT
        CHECK (level IN ('unknown', 'heard_of', 'understands', 'can_apply', 'can_explain')),
    independence  TEXT NOT NULL DEFAULT 'unaided'
        CHECK (independence IN ('unaided', 'hinted', 'ai_written')),
    writer        TEXT NOT NULL CHECK (length(writer) BETWEEN 1 AND 40),
    note          TEXT NOT NULL CHECK (length(note) BETWEEN 1 AND 200),
    resolved_at   TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', resolved_at) IS resolved_at),
    -- any kind: a misconception can tip a level down
    level_after   TEXT
        CHECK (level_after IN ('unknown', 'heard_of', 'understands', 'can_apply', 'can_explain')),
    session_id    INTEGER REFERENCES sessions (id),
    run_id        INTEGER REFERENCES consolidation_runs (id),
    record_status TEXT NOT NULL DEFAULT 'current'
        CHECK (record_status IN ('current', 'retracted')),
    recorded_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    takes_place_of INTEGER REFERENCES concept_evidence (id),
    CHECK ((kind = 'misconception') = (level IS NULL)),
    CHECK (resolved_at IS NULL OR kind = 'misconception')
) STRICT;
INSERT INTO concept_evidence (id, uuid, concept_id, kind, level, independence, writer, note, resolved_at, level_after, session_id, run_id, record_status, recorded_at, takes_place_of)
    SELECT id, uuid, concept_id, kind, level, independence, writer, note, resolved_at, level_after, session_id, run_id, record_status, recorded_at, takes_place_of FROM concept_evidence_old;
DROP TABLE concept_evidence_old;
CREATE INDEX concept_evidence_concept ON concept_evidence (concept_id);
CREATE INDEX concept_evidence_session ON concept_evidence (session_id);
CREATE INDEX concept_evidence_run ON concept_evidence (run_id);

-- people
CREATE TEMP TABLE people_old AS SELECT * FROM people;
DROP TABLE people;

CREATE TABLE people (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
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
INSERT INTO people (id, uuid, name, role, episode_id, valid_from, valid_to, record_status, corrected_by, recorded_at)
    SELECT id, uuid, name, role, episode_id, valid_from, valid_to, record_status, corrected_by, recorded_at FROM people_old;
DROP TABLE people_old;
CREATE INDEX people_episode ON people (episode_id);

CREATE TRIGGER people_search_ai AFTER INSERT ON people BEGIN
    INSERT INTO search_docs (kind, ref_id, body) VALUES ('person', new.id, new.name || ' ' || new.role);
END;

CREATE TRIGGER people_search_au AFTER UPDATE OF name, role ON people BEGIN
    UPDATE search_docs SET body = new.name || ' ' || new.role
        WHERE kind = 'person' AND ref_id = new.id;
END;

CREATE TRIGGER people_search_ad AFTER DELETE ON people BEGIN
    DELETE FROM search_docs WHERE kind = 'person' AND ref_id = old.id;
END;

-- domains
CREATE TEMP TABLE domains_old AS SELECT * FROM domains;
DROP TABLE domains;

CREATE TABLE domains (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL
        CHECK (length(name) BETWEEN 1 AND 60 AND name = lower(trim(name))),
    keywords      TEXT,
    record_status TEXT NOT NULL DEFAULT 'current'
        CHECK (record_status IN ('current', 'corrected', 'retracted')),
    corrected_by  INTEGER REFERENCES domains (id),
    recorded_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK ((record_status = 'corrected') = (corrected_by IS NOT NULL)),
    CHECK (corrected_by IS NULL OR corrected_by <> id)
) STRICT;
INSERT INTO domains (id, uuid, name, keywords, record_status, corrected_by, recorded_at)
    SELECT id, uuid, name, keywords, record_status, corrected_by, recorded_at FROM domains_old;
DROP TABLE domains_old;
CREATE UNIQUE INDEX domains_current_name ON domains (name) WHERE record_status = 'current';

CREATE TRIGGER domains_search_ai AFTER INSERT ON domains BEGIN
    INSERT INTO search_docs (kind, ref_id, body, keywords)
        VALUES ('domain', new.id, new.name, new.keywords);
END;

CREATE TRIGGER domains_search_au AFTER UPDATE OF name, keywords ON domains BEGIN
    UPDATE search_docs SET body = new.name, keywords = new.keywords
        WHERE kind = 'domain' AND ref_id = new.id;
END;

CREATE TRIGGER domains_search_ad AFTER DELETE ON domains BEGIN
    DELETE FROM search_docs WHERE kind = 'domain' AND ref_id = old.id;
END;

-- concepts
CREATE TEMP TABLE concepts_old AS SELECT * FROM concepts;
DROP TABLE concepts;

CREATE TABLE concepts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid             TEXT NOT NULL UNIQUE,
    name             TEXT NOT NULL
        CHECK (length(name) BETWEEN 1 AND 80 AND name = lower(trim(name))),
    aliases          TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(aliases) AND json_type(aliases) = 'array'),
    domain_id        INTEGER NOT NULL REFERENCES domains (id),
    keywords         TEXT,
    level            TEXT
        CHECK (level IN ('unknown', 'heard_of', 'understands', 'can_apply', 'can_explain')),
    confidence       REAL CHECK (confidence BETWEEN 0.0 AND 1.0),
    last_evidence_at TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', last_evidence_at) IS last_evidence_at),
    record_status    TEXT NOT NULL DEFAULT 'current'
        CHECK (record_status IN ('current', 'corrected', 'retracted')),
    corrected_by     INTEGER REFERENCES concepts (id),
    recorded_at      TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', recorded_at) IS recorded_at AND recorded_at NOT GLOB '*T24*'),
    CHECK ((level IS NULL) = (confidence IS NULL)),
    CHECK ((record_status = 'corrected') = (corrected_by IS NOT NULL)),
    CHECK (corrected_by IS NULL OR corrected_by <> id)
) STRICT;
INSERT INTO concepts (id, uuid, name, aliases, domain_id, keywords, level, confidence, last_evidence_at, record_status, corrected_by, recorded_at)
    SELECT id, uuid, name, aliases, domain_id, keywords, level, confidence, last_evidence_at, record_status, corrected_by, recorded_at FROM concepts_old;
DROP TABLE concepts_old;
CREATE INDEX concepts_domain ON concepts (domain_id);
CREATE UNIQUE INDEX concepts_current_name ON concepts (domain_id, name)
    WHERE record_status = 'current';

CREATE TRIGGER concepts_search_ai AFTER INSERT ON concepts BEGIN
    INSERT INTO search_docs (kind, ref_id, body, keywords)
        VALUES ('concept', new.id,
                new.name || coalesce(' ' || (SELECT group_concat(value, ' ')
                                             FROM json_each(new.aliases)), ''),
                new.keywords);
END;

CREATE TRIGGER concepts_search_au AFTER UPDATE OF name, aliases, keywords ON concepts BEGIN
    UPDATE search_docs
        SET body = new.name || coalesce(' ' || (SELECT group_concat(value, ' ')
                                                FROM json_each(new.aliases)), ''),
            keywords = new.keywords
        WHERE kind = 'concept' AND ref_id = new.id;
END;

CREATE TRIGGER concepts_search_ad AFTER DELETE ON concepts BEGIN
    DELETE FROM search_docs WHERE kind = 'concept' AND ref_id = old.id;
END;
