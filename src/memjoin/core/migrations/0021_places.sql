-- 0021: one project in several folders (plan 0015, slice 6).
--
-- - `checkouts`: the git repos of each PC that sends here. `remote` is the repo's address
--   without user name, password or port (`github.com/x/y`). A folder in one checkout is the
--   same folder as the one with the same place in another checkout of that address, so nothing
--   is stored per project. One machine alone has no rows.
-- - `project_folders`: a project's further folders, given by the user (`memjoin add-folder`).
--   A row belongs to the version of the episode it was added to and counts for the whole
--   correction chain. Removed is ended, not deleted: a sensitive project's old folder still
--   names it.

CREATE TABLE checkouts (
    device_id INTEGER NOT NULL REFERENCES devices (id),
    root      TEXT NOT NULL CHECK (length(root) > 0),
    remote    TEXT NOT NULL CHECK (remote GLOB '?*/?*' AND remote NOT GLOB '*[@: ]*'),
    PRIMARY KEY (device_id, root)
) STRICT, WITHOUT ROWID;

CREATE TABLE project_folders (
    id         INTEGER PRIMARY KEY,
    episode_id INTEGER NOT NULL REFERENCES episodes (id),
    path       TEXT NOT NULL CHECK (length(path) > 0),
    added_at   TEXT NOT NULL
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', added_at) IS added_at AND added_at NOT GLOB '*T24*'),
    ended_at   TEXT
        CHECK (strftime('%Y-%m-%dT%H:%M:%SZ', ended_at) IS ended_at AND ended_at NOT GLOB '*T24*')
) STRICT;

CREATE INDEX project_folders_episode ON project_folders (episode_id);
