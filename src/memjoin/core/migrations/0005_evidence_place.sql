-- 0005: a corrected evidence piece keeps its place (error review 4.1, owner 2026-11-05).
--
-- `takes_place_of` names the piece a replacement corrects: the user's `fix v… correct` says
-- "that piece was wrong", so the replacement replays at the old piece's position in the level
-- engine and later evidence still stands. `recorded_at` stays the true write time.
-- Only `Knowledge.replace_evidence` sets it; the consolidator's ops can't.
-- A future delete (`memlayer forget`) must clear or re-root `takes_place_of` before deleting a
-- piece it names.

ALTER TABLE concept_evidence
    ADD COLUMN takes_place_of INTEGER REFERENCES concept_evidence (id);
