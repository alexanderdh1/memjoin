-- 0004: the knowledge model and learner profile. Design: docs/design.md chunks 3 (knowledge
-- model), 4 (learner profile) and 7 (`domains`); research: docs/research/slice-4.md.
--
-- - Concept levels are a cache computed in core from `concept_evidence`; SQL only checks shape.
-- - Rules that need counting ("at most 3 `requires` per concept") live in core.
-- - `record_events` and `search_docs` are rebuilt to widen their CHECKs (SQLite can't alter a
--   CHECK). The rebuild copies into a temp table, drops, recreates and copies back with the same
--   ids. No `ALTER TABLE … RENAME`: its schema check fails on triggers of other tables that name
--   the dropped table. `foreign_keys` is not toggled (the runner forbids it, and no table has a
--   foreign key to either table). Ids are plain INTEGER PRIMARY KEY and rows are never deleted,
--   so no id is reused.
-- - Search docs stay for corrected and retracted records, as in 0003; core filters by state.

-- domains: shared by concepts and learning facts

CREATE TABLE domains (
    id            INTEGER PRIMARY KEY,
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

CREATE UNIQUE INDEX domains_current_name ON domains (name) WHERE record_status = 'current';

-- concepts: level, confidence and last_evidence_at are caches (null = no current evidence)

CREATE TABLE concepts (
    id               INTEGER PRIMARY KEY,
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

CREATE INDEX concepts_domain ON concepts (domain_id);
CREATE UNIQUE INDEX concepts_current_name ON concepts (domain_id, name)
    WHERE record_status = 'current';

-- concept_evidence: the source of truth for levels. Only the user's own words and work.

CREATE TABLE concept_evidence (
    id            INTEGER PRIMARY KEY,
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
    CHECK ((kind = 'misconception') = (level IS NULL)),
    CHECK (resolved_at IS NULL OR kind = 'misconception')
) STRICT;

CREATE INDEX concept_evidence_concept ON concept_evidence (concept_id);
CREATE INDEX concept_evidence_session ON concept_evidence (session_id);
CREATE INDEX concept_evidence_run ON concept_evidence (run_id);

-- concept_relations: general knowledge, not facts about the user

CREATE TABLE concept_relations (
    id            INTEGER PRIMARY KEY,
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

CREATE INDEX concept_relations_from ON concept_relations (from_id);
CREATE INDEX concept_relations_to ON concept_relations (to_id);
CREATE INDEX concept_relations_run ON concept_relations (run_id);
CREATE UNIQUE INDEX concept_relations_current ON concept_relations (from_id, to_id, kind)
    WHERE record_status = 'current';

-- facts: a domain for learning exceptions; the key slot becomes per (key, episode, domain)

ALTER TABLE facts ADD COLUMN domain_id INTEGER REFERENCES domains (id)
    CHECK (domain_id IS NULL OR category = 'learning');
CREATE INDEX facts_domain ON facts (domain_id);

DROP INDEX facts_open_key_slot;
CREATE UNIQUE INDEX facts_open_key_slot ON facts (key, ifnull(episode_id, 0), ifnull(domain_id, 0))
    WHERE key IS NOT NULL AND record_status = 'current' AND valid_to IS NULL;

-- record_events: one provenance table for every record kind (rebuilt for the wider CHECK)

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
    CHECK ((fact_id IS NOT NULL) + (episode_id IS NOT NULL) + (person_id IS NOT NULL)
           + (domain_id IS NOT NULL) + (concept_id IS NOT NULL) + (evidence_id IS NOT NULL)
           + (relation_id IS NOT NULL) = 1),
    CHECK (action NOT IN ('corrected', 'retracted') OR reason IS NOT NULL)
) STRICT;

INSERT INTO record_events (id, uuid, fact_id, episode_id, person_id, action, session_id, source,
                           excerpt, reason, recorded_at, run_id)
    SELECT id, uuid, fact_id, episode_id, person_id, action, session_id, source,
           excerpt, reason, recorded_at, run_id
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

-- search_docs: rebuilt for the wider kind CHECK. Same ids, so both FTS tables stay valid.

CREATE TEMP TABLE search_docs_old AS SELECT * FROM search_docs;
DROP TABLE search_docs;

CREATE TABLE search_docs (
    id       INTEGER PRIMARY KEY,
    kind     TEXT NOT NULL
        CHECK (kind IN ('fact', 'episode', 'person', 'session', 'domain', 'concept')),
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

-- domains: name, keywords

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

-- concepts: name and aliases, keywords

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
