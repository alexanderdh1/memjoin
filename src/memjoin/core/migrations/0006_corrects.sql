-- 0006: a correction names the record it replaced (error review 8.1, owner 2026-11-05).
--
-- `corrected_by` points forward (A -> B) and is cleared when A is restored, so after "restore A"
-- nothing told `restore(B)` that A had come back, and both could end up current. `corrects`
-- points back (B -> A) and is never cleared; `Memory.restore` refuses B while A is live or was
-- corrected to something else since. Only `Memory._correct` sets it.
--
-- Facts and episodes only: people are never corrected (they end with their episode).
-- No index (read by primary key only) and not unique (A -> B, B retracted, A restored, A -> C:
-- B and C both name A).
-- Backfill: every surviving forward link. A link already cleared by a restore can't be
-- recovered; such a pair stays unprotected.

ALTER TABLE facts ADD COLUMN corrects INTEGER REFERENCES facts (id);
ALTER TABLE episodes ADD COLUMN corrects INTEGER REFERENCES episodes (id);

UPDATE facts SET corrects = (SELECT o.id FROM facts o WHERE o.corrected_by = facts.id);
UPDATE episodes SET corrects = (SELECT o.id FROM episodes o WHERE o.corrected_by = episodes.id);
