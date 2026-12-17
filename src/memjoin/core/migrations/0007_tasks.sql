-- 0007: tasks and their time (slice 5 v1; docs/design.md chunk 5 "v1 as built",
-- docs/plans/0005-slice-5-tasks-time.md).
--
-- - `tasks`: a piece of work Claude declared with `task+` (kind from a fixed list checked in
--   core, so adding a kind needs no migration). `estimate_min` is Claude's raw estimate; null
--   only for tasks a later consolidation adds (they never calibrate). `declared_s` is the
--   declaring turn's active seconds (the hindsight guard). `active_s` is a cache. Tasks are
--   never corrected in v1 (no `corrected_by`); later columns (offline, reported time, the
--   user's estimate, parent) are added when they are built.
-- - `task_spans`: when a task was worked on in which session; one open span per task and
--   session.
-- - `record_events`: rebuilt as in 0004 (temp copy, same ids, every index) to add `task_id` to
--   the one-of CHECK, plus `caller` (who asked: `main` or another system; its characters are
--   checked in core, the database only checks the length). Task changes reuse the existing
--   actions: `created`, `ended` (reason `done` or `dropped`), `reopened` (continue),
--   `retracted` (not a task).
-- - `search_docs`: rebuilt for the wider kind CHECK, same ids, so both FTS tables stay valid;
--   its three triggers are recreated. A task's doc: title, with its kind as a hidden keyword.
-- - `sessions.model`: the model from SessionStart, when Claude Code sends one.

CREATE TABLE tasks (
    id            INTEGER PRIMARY KEY,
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

CREATE INDEX tasks_episode ON tasks (episode_id);
CREATE INDEX tasks_domain ON tasks (domain_id);

CREATE TABLE task_spans (
    id         INTEGER PRIMARY KEY,
    task_id    INTEGER NOT NULL REFERENCES tasks (id),
    session_id INTEGER NOT NULL REFERENCES sessions (id),
    started_at TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', started_at) IS started_at AND started_at NOT GLOB '*T24*'),
    ended_at   TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', ended_at) IS ended_at AND ended_at NOT GLOB '*T24*'),
    CHECK (ended_at IS NULL OR ended_at >= started_at)
) STRICT;

CREATE INDEX task_spans_task ON task_spans (task_id);
CREATE INDEX task_spans_session ON task_spans (session_id);
CREATE UNIQUE INDEX task_spans_open ON task_spans (task_id, session_id) WHERE ended_at IS NULL;

ALTER TABLE sessions ADD COLUMN model TEXT CHECK (length(model) BETWEEN 1 AND 100);

-- record_events: rebuilt for the wider one-of CHECK

CREATE TEMP TABLE record_events_old AS SELECT * FROM record_events;
DROP TABLE record_events;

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
    run_id      INTEGER REFERENCES consolidation_runs (id),
    domain_id   INTEGER REFERENCES domains (id),
    concept_id  INTEGER REFERENCES concepts (id),
    evidence_id INTEGER REFERENCES concept_evidence (id),
    relation_id INTEGER REFERENCES concept_relations (id),
    task_id     INTEGER REFERENCES tasks (id),
    caller      TEXT CHECK (length(caller) BETWEEN 1 AND 40),
    CHECK ((fact_id IS NOT NULL) + (episode_id IS NOT NULL) + (person_id IS NOT NULL)
           + (domain_id IS NOT NULL) + (concept_id IS NOT NULL) + (evidence_id IS NOT NULL)
           + (relation_id IS NOT NULL) + (task_id IS NOT NULL) = 1),
    CHECK (action NOT IN ('corrected', 'retracted') OR reason IS NOT NULL)
) STRICT;

INSERT INTO record_events (id, uuid, fact_id, episode_id, person_id, action, session_id, source,
                           excerpt, reason, recorded_at, run_id, domain_id, concept_id,
                           evidence_id, relation_id)
    SELECT id, uuid, fact_id, episode_id, person_id, action, session_id, source,
           excerpt, reason, recorded_at, run_id, domain_id, concept_id, evidence_id, relation_id
    FROM record_events_old;
DROP TABLE record_events_old;

CREATE INDEX record_events_fact ON record_events (fact_id);
CREATE INDEX record_events_episode ON record_events (episode_id);
CREATE INDEX record_events_person ON record_events (person_id);
CREATE INDEX record_events_session ON record_events (session_id);
CREATE INDEX record_events_run ON record_events (run_id);
CREATE INDEX record_events_domain ON record_events (domain_id);
CREATE INDEX record_events_concept ON record_events (concept_id);
CREATE INDEX record_events_evidence ON record_events (evidence_id);
CREATE INDEX record_events_relation ON record_events (relation_id);
CREATE INDEX record_events_task ON record_events (task_id);

-- search_docs: rebuilt for the wider kind CHECK. Same ids, so both FTS tables stay valid.

CREATE TEMP TABLE search_docs_old AS SELECT * FROM search_docs;
DROP TABLE search_docs;

CREATE TABLE search_docs (
    id       INTEGER PRIMARY KEY,
    kind     TEXT NOT NULL
        CHECK (kind IN ('fact', 'episode', 'person', 'session', 'domain', 'concept', 'task')),
    ref_id   INTEGER NOT NULL,
    body     TEXT NOT NULL,
    keywords TEXT,
    UNIQUE (kind, ref_id)
) STRICT;

INSERT INTO search_docs (id, kind, ref_id, body, keywords)
    SELECT id, kind, ref_id, body, keywords FROM search_docs_old;
DROP TABLE search_docs_old;

CREATE TRIGGER search_docs_ai AFTER INSERT ON search_docs BEGIN
    INSERT INTO search_words (rowid, body, keywords) VALUES (new.id, new.body, new.keywords);
    INSERT INTO search_trigrams (rowid, body, keywords) VALUES (new.id, new.body, new.keywords);
END;

CREATE TRIGGER search_docs_ad AFTER DELETE ON search_docs BEGIN
    INSERT INTO search_words (search_words, rowid, body, keywords)
        VALUES ('delete', old.id, old.body, old.keywords);
    INSERT INTO search_trigrams (search_trigrams, rowid, body, keywords)
        VALUES ('delete', old.id, old.body, old.keywords);
END;

CREATE TRIGGER search_docs_au AFTER UPDATE OF body, keywords ON search_docs BEGIN
    INSERT INTO search_words (search_words, rowid, body, keywords)
        VALUES ('delete', old.id, old.body, old.keywords);
    INSERT INTO search_trigrams (search_trigrams, rowid, body, keywords)
        VALUES ('delete', old.id, old.body, old.keywords);
    INSERT INTO search_words (rowid, body, keywords) VALUES (new.id, new.body, new.keywords);
    INSERT INTO search_trigrams (rowid, body, keywords) VALUES (new.id, new.body, new.keywords);
END;

-- tasks: title, with the kind as a hidden keyword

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
