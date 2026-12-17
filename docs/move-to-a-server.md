# Moving the memory to the server

**For:** moving memjoin's memory from your PC to a Linux server you control, so that several PCs share one memory. Do it once, with Claude if you like.
**Status (2026-12-16): not yet tried on a real server.** It was rehearsed with made-up data from a Windows PC against a Debian container over real `ssh`: the key's command, the copy, the switch, a second PC, `forget` and the way back. Lines marked ◯ were **not** tried. The commands on the PC side are PowerShell.

**What happens:** this PC's memory is marked as moved and copied. From then on it stores nothing, so nothing can land in the wrong place. The server takes the copy, and this PC sends to it. The old memory stays until you delete it.

Names used below: `admin` is your own login on the server, and `memjoin` a separate user that memjoin runs as. In this PC's `~/.ssh/config`, `srv` reaches `admin` with your usual key, and `srv-memjoin` reaches `memjoin` with the key from A2:

```
Host srv
  HostName your-server
  User admin
Host srv-memjoin
  HostName your-server
  User memjoin
  IdentityFile ~/.ssh/srv-memjoin
  IdentitiesOnly yes
```

## A. The server gets ready

| # | Step | Check |
|---|---|---|
| A1 | ◯ As `memjoin` (`sudo -iu memjoin`): `uv tool install --python 3.14 ~/memjoin` (a clone of this repository, the same version as on the PC) | `ls ~/.local/bin` shows `memjoin` |
| A2 | On this PC, a key for memjoin alone: `ssh-keygen -t ed25519 -f $HOME\.ssh\srv-memjoin`. Enter twice at the passphrase: hooks can't type one | – |
| A3 | On the server, as `memjoin`, in `~/.ssh/authorized_keys` (`chmod 600`), **one line**: the text below, a space, then the public half of the key | `ssh srv-memjoin ls /` shows no files (Ctrl+C ends it) |
| A4 | ◯ `mkdir -p -m 700 ~/.config/environment.d`, and the file below. You add the token in part B | – |

```
restrict,command="set -a; . ~/.config/environment.d/memjoin.conf; exec /home/memjoin/.local/bin/memjoin serve --device desktop"
```

`desktop` is this PC's name in `memjoin device list`. `~/.config/environment.d/memjoin.conf`:

```
PATH=/home/memjoin/.local/bin:/usr/local/bin:/usr/bin:/bin
```

**Why this file:** a command that comes in through a key, and a daily run, both start without your usual search path. The key's line reads this file itself, and systemd reads the folder for the daily run ◯.

## B. Secrets and settings on the server (you)

1. **Claude's token,** as `memjoin` ◯. Paste it at the empty prompt:
   ```
   read -rs TOKEN
   printf 'CLAUDE_CODE_OAUTH_TOKEN=%s\n' "$TOKEN" >> ~/.config/environment.d/memjoin.conf
   unset TOKEN
   chmod 600 ~/.config/environment.d/memjoin.conf
   ```
2. **The backup** ◯, as `src/sysbackup/README.md` says under "A second device": the same password in `~/.sysbackup/password`, the server's **own** storage key in rclone (both `chmod 600`). In `~/.sysbackup/config.toml`: `host = "sysbackup"` and one set, `memjoin`, with the same `exclude` as here. Don't run it yet.
3. **memjoin's settings:** as `memjoin`, run `memjoin init`. Then send this PC's `~/.personal-memory/config.toml` and put it in place of the new one. In it, under `[time]`: your time zone, like `zone = "Europe/Berlin"`. Without that the server refuses a PC's commands.

## C. The switch (you, with Claude's lines)

**Close every Claude session first, in all projects,** this one too: run part C in a plain PowerShell. A session that was used within the last 30 minutes stops step 2.

1. `sysbackup run`, then `memjoin doctor`. Every line says `ok`.
2. Copy the memory and mark this one as moved:
   ```
   memjoin retire --to srv-memjoin --copy $HOME\memjoin-move
   (Get-FileHash $HOME\memjoin-move\memory.db).Hash.ToLower()
   ```
   Write down the number of transcripts it names.
   **If it was cut off** (power, a closed window): `memjoin retire --undo --yes`, delete the folder whose name ends in `.part`, and start this step again. Nothing is lost.
3. Send it ◯ (through your own login):
   ```
   ssh srv "mkdir -m 700 memjoin-in"
   scp -r $HOME\memjoin-move srv:memjoin-in/
   ssh srv
   sudo cp -r memjoin-in/memjoin-move /home/memjoin/
   sudo chown -R memjoin:memjoin /home/memjoin/memjoin-move
   rm -r memjoin-in
   sudo -iu memjoin
   ```
4. As `memjoin`, compare, then put it in place. **Only now, never again later:** this replaces the server's memory.
   ```
   sha256sum memjoin-move/memory.db
   ls memjoin-move/transcripts | wc -l
   (cd memjoin-move/transcripts && sha256sum *) | cut -d' ' -f1 | LC_ALL=C sort | sha256sum
   ```
   The last line is one fingerprint of all of them. This PC's, for comparison (Git Bash): `cd ~/memjoin-move/transcripts && sha256sum * | cut -d' ' -f1 | LC_ALL=C sort | sha256sum`. Are the fingerprint of `memory.db`, the number and this one the same on both sides? Then:
   ```
   rm -f .personal-memory/memory.db*
   mv memjoin-move/memory.db .personal-memory/
   mv memjoin-move/transcripts .personal-memory/
   chmod -R go-rwx .personal-memory
   rm -r memjoin-move
   memjoin doctor
   memjoin export
   sysbackup run
   ```
   If `mv` says that `transcripts` exists, remove the empty one with `rmdir` first. `doctor` may say `no backup yet`. **Go on only when `sysbackup run` has worked** ◯.
5. **The daily runs on the server** ◯. As `admin`: `sudo loginctl enable-linger memjoin`. Then as `memjoin`:
   ```
   export XDG_RUNTIME_DIR=/run/user/$(id -u)
   memjoin timer install
   sysbackup timer install
   ```
   They run at 03:30 and 04:30. **Without the second one the server's memory is backed up only once.** The next day, `sysbackup status` shows a new backup.
6. On this PC:
   ```
   memjoin init --server srv-memjoin
   memjoin doctor
   ```
   `init` also removes this PC's daily run. The lines that start with `server ·` come from the server: there must be no `!!` line `server · programs: not on PATH …`. If there is one, `PATH` in A4's file is wrong.
7. In this PC's `~/.sysbackup/config.toml`: take the set `memjoin` out, and set `host = "pc"`.
8. Start Claude Code in a project. The card is the one you know. Say something, end the session, then: `memjoin outbox` says `nothing waits`.
9. Delete the copy: `Remove-Item -Recurse $HOME\memjoin-move`. It holds your whole memory.

## D. The way back

**Before step 6:** `memjoin retire --undo --yes` on this PC, and delete `memory.db*` and `transcripts` on the server. **Only then:** after step 6 the server may have something new, and an undo would leave two memories that both go on.

**After step 6,** also when nothing seems new:
1. Close every session, on every PC. On each PC: `memjoin outbox` says `nothing waits`.
2. On the server, as `memjoin`: `memjoin retire --to desktop --copy ~/memjoin-back`, and `memjoin timer remove`.
3. Fetch it ◯: as `admin`, `sudo cp -r /home/memjoin/memjoin-back ~/`, then `sudo chown -R admin:admin ~/memjoin-back`. On this PC: `scp -r srv:memjoin-back $HOME\memjoin-back`.
4. On this PC: `memjoin bring-home $HOME\memjoin-back`, `memjoin timer install`, `memjoin doctor`. What lay here before is kept under another name.
5. Put the set `memjoin` back in this PC's `sysbackup` list, and take it off the server's. Then delete the three copies: `memjoin-back` here, at `admin` and at `memjoin`.

**Every other PC then has no memory:** the server refuses it, and what its hooks store waits there. Take the plugin off with `claude plugin disable memjoin@memjoin` until there is a server again.

**If `bring-home` says that items still wait:** on the server `memjoin retire --undo --yes`, let this PC send them (`memjoin outbox`), then again from step 2 with a new folder name.

## E. A second PC, after a week

1. **First, on the first PC:** start one session in each project, and for a sensitive or excluded project without git run `memjoin add-folder`. Otherwise the server can't tell that the second PC's folder is the same project, and would treat it as an ordinary one.
2. On the second PC: install memjoin and its plugin, from the same version of the repo.
3. Its own key, as in A2 and A3, with `--device laptop` (its name) in the server's line. Never a copy of the first PC's key.
4. `memjoin init --server srv-memjoin`, then `memjoin doctor`.

## F. Afterwards

- **The old memory on this PC:** after a week, and once a restore from the server's backup has worked, delete **only** `memory.db*`, `transcripts`, `backups`, `export`, `.git` (the export's history) and `moved-to.txt` in `~/.personal-memory`. The folder itself is in use. `memjoin forget` doesn't reach them, and `doctor` names them until they are gone.
- **Never two memories.** Don't restore this PC's `memory.db` from a backup made before the move: such a copy doesn't know that it has moved, and it would go on beside the server's.
- **The server was restored from a backup:** the PCs send again what it lacks. If you used `forget` since that backup, look at your open tasks.
- **A lost PC:** on another one, `memjoin device remove laptop --yes`; then remove its line from `authorized_keys`. What it hadn't sent is lost.
- **Updates: the server first, then each PC,** then restart Claude Code. On the server: `uv tool install --reinstall --python 3.14 ~/memjoin`.
- **No connection:** sessions go on. What they store waits on the PC and is sent later.
- **To another server later:** part A there, then `memjoin retire --to new --copy …` on the old server **before** the new one gets the copy. In each PC's `ssh` settings, `srv-memjoin` then names the new server; nothing else changes. Never both at once.
- **The token lasts a year.** Make a new one before it runs out.
