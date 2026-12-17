-- 0017: the day or month a piece of evidence happened (docs/decisions.md, "Study-history notice,
-- point 2: a real date on evidence", owner 2026-12-02).
--
-- `YYYY-MM-DD` or `YYYY-MM`, set only by a writer that knows a date other than the session's
-- (the study-history import). NULL: the piece dates from its session's start, else its write
-- time, as before; no existing row is filled in. Core turns it into the piece's `said_at`
-- (12:00:00Z of the day, a month's first day) and refuses dates after tomorrow; the CHECK holds
-- the form (a real calendar day; `date()` gives a normalised or NULL result for anything else).

ALTER TABLE concept_evidence ADD COLUMN happened_on TEXT
    CHECK (happened_on IS NULL
        OR (length(happened_on) = 10 AND date(happened_on) IS happened_on)
        OR (length(happened_on) = 7 AND date(happened_on || '-01') IS happened_on || '-01'));
