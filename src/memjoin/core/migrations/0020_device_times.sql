-- 0020: until when a PC's work is known here (plan 0015, slice 3).
--
-- - `last_at`: the PC's own time of its newest applied item. What happened on that PC after it
--   is unknown, so an idle session or task of that PC counts from here, never from now.
-- - `swept_at`: the item time of the PC's last sweep (its stamp file on one machine).
-- - `held`: how many items the PC still had at its last contact.

ALTER TABLE devices ADD COLUMN last_at TEXT
    CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', last_at) IS last_at AND last_at NOT GLOB '*T24*');
ALTER TABLE devices ADD COLUMN swept_at TEXT
    CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', swept_at) IS swept_at AND swept_at NOT GLOB '*T24*');
ALTER TABLE devices ADD COLUMN held INTEGER CHECK (held >= 0);
