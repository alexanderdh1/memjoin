# sysbackup

One encrypted off-machine backup for every data folder of the system: memjoin's `~/.personal-memory`, `~/.personal-tasks`, `~/.personal-assistant`, or whatever `~/.sysbackup/config.toml` lists. It is a part of its own: standard-library Python, it imports nothing from memjoin, and it drives two external programs, [restic](https://restic.net) (BSD-2-Clause) for the encrypted, deduplicated history and [rclone](https://rclone.org) (MIT) to reach Backblaze B2. Every folder is its own set (a restic tag), restorable alone, and **restoring never needs sysbackup**: restic, the password and a B2 key are enough.

Tested with restic 0.20.0 and rclone 1.76.0.

## What it does

- `sysbackup run [SET…]` makes a consistent copy of each folder in `~/.sysbackup/staging/` (a SQLite database through SQLite's own backup, so a database in use is copied whole; every other file as a file), backs it up, keeps 7 daily, 4 weekly and 6 monthly snapshots per set, and once a week prunes and checks a twelfth of the data. A folder that doesn't exist is skipped, never a failure.
- `sysbackup status` shows each set's last backup; it exits 1 when one is over 3 days old or never ran. memjoin's session card says the same in one line.
- `sysbackup timer install [--at HH:MM]` runs it daily at 04:30 (after memjoin's 03:30 consolidation), and catches up after sleep. `timer status` and `timer remove` do what they say. A machine has one daily run: `install` and `remove` refuse when it belongs to another `SYSBACKUP_HOME`.
- `sysbackup restore SET --target DIR` restores one set into a new or empty folder.
- `sysbackup forget-history SET` takes a fresh backup of the set, then deletes all its older snapshots for good. `memjoin forget` names this command when it is done: a forgotten record is still in the backup's history until you run it.

What Backblaze sees: a few dozen files with random names, their sizes and upload times. Everything is encrypted on this machine first, and the key file names a neutral host (`sysbackup`), not your machine.

## Set up (once)

### 1. Install restic and rclone

Windows: `winget install restic.restic` and `winget install Rclone.Rclone`, then open a new terminal and check `restic version` and `rclone version`. If `restic` isn't found, winget put it in `%LOCALAPPDATA%\Microsoft\WinGet\Packages\restic.restic_…\` under a longer name: copy that file to a folder on PATH (for example `%USERPROFILE%\.local\bin`) as `restic.exe`.

Linux or a Raspberry Pi: take the release binaries for your platform (`linux_arm64` on a Pi 5) from [restic's releases](https://github.com/restic/restic/releases) and [rclone's downloads](https://rclone.org/downloads/), and put them on PATH as `restic` and `rclone`. Distribution packages may be too old.

### 2. A Backblaze B2 bucket

[Backblaze B2](https://www.backblaze.com/cloud-storage): the first 10 GB are free, with no card. No OAuth app and no review: one bucket and one key.

1. Sign up at backblaze.com for **B2 Cloud Storage**. The region is chosen at sign-up and can't be changed: pick **EU Central** in Europe. Put the account login in your password manager (it can make a new key if this machine is lost).
2. **Buckets → Create a Bucket**: a unique name (for example `sysbackup-` and a few random letters), **Private**, object lock off. Backblaze's own encryption (SSE-B2) may be on by default: leave it, restic encrypts before upload anyway. Note the bucket's **Endpoint** (like `s3.eu-central-003.backblazeb2.com`): the restore without rclone needs it.
3. The bucket's **Lifecycle Settings**: **Keep only the last version of the file**. With `hard_delete` (step 3) this is the second safety net: a file that is only hidden still goes after a day, so a forgotten record really leaves. Keep both.
4. **Application Keys → Add a New Application Key**: a name (`sysbackup`), access to **this bucket only**, **Read and Write**. Copy the **keyID** and the **applicationKey** at once: the key is shown only this one time.

### 3. rclone's B2 remote

Run `rclone config`: **n** (new remote), name `b2`, storage `b2`, `account` = the keyID, `key` = the applicationKey, `hard_delete` = **true**, no advanced config. `hard_delete` matters: without it, B2 only hides a deleted file and keeps it, so `prune` and `forget-history` would free nothing.

```bash
rclone lsd b2:                 # lists the bucket
```

rclone keeps the key in its own `rclone.conf` (`%APPDATA%\rclone\` or `~/.config/rclone/`). That file is a secret: it never goes into a data folder or a repository. Losing it loses nothing: make a new key on backblaze.com.

### 4. sysbackup itself

```bash
sysbackup init --repository rclone:b2:BUCKET/sysbackup
```

This creates `~/.sysbackup/` with `config.toml` (the list of folders: edit it to add or drop one), a random password in `~/.sysbackup/password`, and the repository in a `sysbackup` folder in the bucket (`BUCKET` is your bucket's name). The password is never printed. **Copy it now into your password manager and onto paper**: without it, no backup can be restored, by anyone. A failed step can be run again; `init` picks up where it stopped.

```bash
sysbackup run                 # the first backup; the first upload takes the longest
sysbackup status
sysbackup timer install
```

On Windows the daily task runs while you are logged on (a console window may flash at 04:30); a run missed while the machine slept happens at the next chance. On Linux, a timer that should run while you are logged out needs `sudo loginctl enable-linger $USER`.

### A second device (the Pi)

Each device runs its own sysbackup, with its own list, into the same repository. Before its first `init`, copy `~/.sysbackup/password` from the first device (or type it from the password manager into that file), set `host = "pi"` (any name of a-z, 0-9 and -) in its `config.toml` so its snapshots are told apart, and give it its own application key for the same bucket and its own rclone remote (steps 2.4 and 3), so one device's key can be revoked alone. **Each device needs its own daily run too:** after its first `sysbackup run`, `sysbackup timer install` there.

## Restore

Choose the set (`memjoin`, `tasks`, …) and restore it into a new folder, then put it in place yourself.

**With sysbackup**, on this machine or a new one:

```bash
sysbackup restore tasks --target ~/restored-tasks
# a new machine without ~/.sysbackup:
sysbackup restore tasks --target ~/restored-tasks --repository rclone:b2:BUCKET/sysbackup --password-file pw.txt
```

The files land straight in the target. `--host pi` takes only that device's snapshots, `--snapshot ID` an older one (`restic snapshots` lists them).

**With restic alone** (no sysbackup, any machine with restic and rclone): restic asks for the password.

```bash
restic -r rclone:b2:BUCKET/sysbackup snapshots --tag tasks
restic -r rclone:b2:BUCKET/sysbackup restore latest --tag tasks --target ~/restored-tasks
# the files land in ~/restored-tasks/tasks/
```

**Without rclone**, with restic alone and B2's S3 interface: you need the restic password, a B2 key for the bucket (a new one from backblaze.com if this machine is lost), and the bucket's endpoint (step 2.2).

```bash
export AWS_ACCESS_KEY_ID=<keyID>
export AWS_SECRET_ACCESS_KEY=<applicationKey>
restic -r s3:https://<endpoint>/BUCKET/sysbackup snapshots --tag tasks
restic -r s3:https://<endpoint>/BUCKET/sysbackup restore latest --tag tasks --target ~/restored-tasks
```

In PowerShell, set the two with `$env:AWS_ACCESS_KEY_ID = "<keyID>"` and so on, and remove them after (`Remove-Item Env:AWS_*`). With a **read-only** key, add `--no-lock` to each command (restic can't write its lock) and point `RESTIC_CACHE_DIR` at a fresh folder. This path isn't covered by the automated tests (they have no S3); it is tried by hand in phase 6's restore drill.

**Then:** close the program that uses the folder (for memjoin, every Claude Code session), move the old folder aside, move the restored one into its place, and run the project's own check: `memjoin doctor` for memjoin (with `MEMORY_HOME` pointing at the restored folder to check it before moving it), or `sqlite3 <db> "PRAGMA integrity_check"` for another project's database. A restored database needs no `-wal` file: it was copied whole. memjoin's backup leaves out `transcripts/` and `backups/`, so a restored memjoin has its records but no transcript copies: sessions not yet consolidated are lost.

## Files

```
~/.sysbackup/          (SYSBACKUP_HOME overrides; a set's folder may not be inside it)
├── config.toml        the repository, the host name, the keep rule, the sets
├── password           restic's password (also in your password manager and on paper)
├── status.json        the last run per set; memjoin's card reads it
├── staging/<set>/     a set's copy while it is backed up, removed after
├── run.lock           one run at a time
└── logs/sysbackup.log one line per run and set: instant, set, result, restic's exit code
```

Logs and `status.json` hold set names, times and fixed result words, never file names or contents.
