-- 0003: the search index. Design: docs/design.md chunk 7 ("Search index"); research:
-- docs/research/slice-3.md.
--
-- `search_docs` holds one row per searchable record, filled by triggers on each record table,
-- so no write path can forget it. Two external-content FTS5 tables index it: `search_words`
-- (whole words, prefix queries) and `search_trigrams` (word forms, compounds). Their own
-- triggers keep them in sync with `search_docs`.
--
-- - Every record is indexed, whatever its state (ended, corrected, retracted): push and recall
--   filter by state when they read, and `recall(at=…)` needs past records. Only indexed columns
--   fire the update triggers, so a status or period change leaves the doc alone.
-- - The delete triggers exist for `memlayer forget`, the only path that deletes rows.
-- - Derived data: no provenance of its own; it can be rebuilt from the record tables.
-- - FTS5 'delete' takes the old values explicitly, and docs are updated in place, so a doc's
--   id (the FTS rowid) stays stable for the life of its record.
-- - Concepts, domains and tasks are added by the migrations of the slices that add them.

ALTER TABLE episodes ADD COLUMN keywords TEXT;  -- hidden search words, never injected

CREATE TABLE search_docs (
    id       INTEGER PRIMARY KEY,
    kind     TEXT NOT NULL CHECK (kind IN ('fact', 'episode', 'person', 'session')),
    ref_id   INTEGER NOT NULL,
    body     TEXT NOT NULL,
    keywords TEXT,
    UNIQUE (kind, ref_id)
) STRICT;

CREATE VIRTUAL TABLE search_words USING fts5(
    body, keywords, content = 'search_docs', content_rowid = 'id',
    tokenize = 'unicode61 remove_diacritics 0'
);

CREATE VIRTUAL TABLE search_trigrams USING fts5(
    body, keywords, content = 'search_docs', content_rowid = 'id', tokenize = 'trigram'
);

-- search_docs → FTS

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

-- facts: text and key (a key's parts are words: `education.semester`), keywords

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

-- episodes: title, keywords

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

-- people: name and role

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

-- sessions: the summary, only while there is one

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

-- Backfill existing records; the search_docs insert trigger feeds both FTS tables.

INSERT INTO search_docs (kind, ref_id, body, keywords)
    SELECT 'fact', id, text || coalesce(' ' || key, ''), keywords FROM facts;
INSERT INTO search_docs (kind, ref_id, body, keywords)
    SELECT 'episode', id, title, keywords FROM episodes;
INSERT INTO search_docs (kind, ref_id, body)
    SELECT 'person', id, name || ' ' || role FROM people;
INSERT INTO search_docs (kind, ref_id, body)
    SELECT 'session', id, summary FROM sessions WHERE summary IS NOT NULL;
