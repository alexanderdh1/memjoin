# memjoin

A long-term memory for [Claude Code](https://claude.com/claude-code) about one person: you. It remembers facts with their history, what you know and how you learn, and how long your tasks really take. It is a set of Claude Code hooks and an MCP server over one SQLite file on your machine.

- **The AI proposes, code decides.** Claude reports what it saw; fixed rules in Python turn that into levels, states and estimates.
- **Nothing is overwritten.** A record is ended, corrected or retracted, and it keeps where it came from. Only you can delete, with one command.
- **Small by design.** A session starts with a card (at most 1,500 tokens) and memjoin's four tools (about 2,600). The rest comes when Claude looks it up; a search returns at most 400 tokens unless Claude asks for more.

Why it exists, what it does and how well it works: **[docs/writeup.md](docs/writeup.md)**.

**Who it's for:** someone who uses Claude Code every day, across several projects, and wants it to remember them: how they like answers, what they already know, and how long their work really takes. If you have one project and a handful of preferences, a `CLAUDE.md` file is simpler.

**Status:** 0.3.2, a personal project in daily use by one person, its author, on Windows 11. It is published as it is, with no support promised. What hasn't been tried is listed under [What is untested](#what-is-untested). MIT licence.

## What it looks like

The card Claude gets at session start, here for the fictional example user that the tests and evals use:

```
memjoin · about the user · 2026-11-05 · ids for corrections
prefs: bullet lists over prose (f4)
learning: order example first, then theory (f5) · learns well from diagrams (f6)
id: timezone Europe/Berlin (f3)
now: BSc Biology, Example University (e1, →2028-06) · 3rd semester (f2) · Genetics course (e2) · Part-time job, lab assistant (e3)
project here: plot-app (e5) · +1 other projects (recall)
tools: uses R in RStudio (f8) · uses git for coursework (f9) · plot-app uses ggplot facets for the species charts (f14)
goal: aims for a lab research career (f10)
upcoming: lab job about 10 hours a week (f11) · internship at a marine station from 2027-08 (f13, from 2027-08)
```

Every record shows its id, so you can say "f11 is wrong, it's 12 hours now" and Claude corrects that record.

## What stays local, and what doesn't

The database, the transcript copies and the search are on your machine. memjoin has no server and no account. Two things do leave it:

- **What memjoin puts into a session becomes part of your conversation with Claude,** so it goes to Anthropic like everything else you type there. That includes consolidation, where Claude reads your finished sessions.
- **The off-machine backup,** if you set it up. It is encrypted before upload (see below).

Text inside `<private>…</private>` in a prompt is never stored. ID numbers, account numbers and passwords are refused. Health, religion, politics and similar are stored only when you ask for it, and never injected on their own.

## Install

You need [uv](https://docs.astral.sh/uv/) (it fetches Python 3.14 if needed), Git and Claude Code. Clone this repository; `<folder>` below is your clone.

```bash
uv tool install --editable <folder>        # the memjoin commands, running the clone
memjoin init                               # the data folder, ~/.personal-memory
claude plugin marketplace add <folder>     # a local marketplace
claude plugin install memjoin@memjoin
```

Then:

1. Run `memjoin doctor`: it checks the data folder, the commands on PATH and the versions.
2. Start a new Claude Code session and run `/memjoin:memory-setup`, a short interview to start with. Every question can be skipped.
3. Optional: `memjoin import` queues the sessions Claude Code still keeps.

If you skip `memjoin init`, nothing is remembered, and each new conversation says so in one line.

### Show corrected estimates on screen

When Claude starts a task, it writes its own raw estimate on a marker line. A display hook swaps in the corrected one, on your screen only. The plugin doesn't register this hook: Claude Code runs all `MessageDisplay` hooks at once, and if two rewrite the same text, one is lost. Add it to `~/.claude/settings.json` yourself:

```json
{
  "hooks": {
    "MessageDisplay": [
      { "hooks": [{ "type": "command", "command": "memjoin-display" }] }
    ]
  }
}
```

Without it everything else works, but you see Claude's raw line. If another tool already uses `MessageDisplay`, run both from one script.

### Switch the correction off

The correction learns from your measured times, so it needs some finished tasks of a kind before it helps. To see Claude's own numbers instead, put this in `~/.personal-memory/config.toml`:

```toml
[estimates]
correct = false
```

Time is still measured, so you can switch it back on later and lose nothing. The screen then shows Claude's number marked `uncorrected` (`Task: Fix login · 30 min, uncorrected`), and `memjoin doctor` says `not corrected`.

### Choose how Claude gets your records

By default Claude looks them up: it searches your memory (with the tool `recall`) before it answers a question or starts on a new topic. Two things come without a search, because Claude often doesn't search for a topic that comes up in the middle of a conversation:

- **What you know of a concept your prompt names,** like "what is recursion?". Initials work too, in capitals, for names of three words or more.
- **What you know of a concept that another plugin's tool names,** like a to-do called "Recursion exercises".

The other way is to send the records that match each prompt along with it, at most 400 tokens. To switch, put this in `~/.personal-memory/config.toml`:

```toml
[memory]
delivery = "push"  # the default is "lookup"
```

I tested both on a copy of my own memory, with Opus 5.6, Haiku 5.5 and Sonnet 5.5. Two study conversations asked about 9 topics in all, twice per model. Was the right record there when Claude answered?

| Way | Right record there | Other records sent along |
|---|---|---|
| look-up (default) | 54 of 54 | 12 |
| push | 36 of 54 | 196 |

**Which one to choose:** keep the default on Opus and Haiku. On Sonnet 5.5 it's close: it found 8 of 12 personal facts by looking them up, and got 9 of 12 with the push. A look-up is one more step, so those answers take a little longer.

Restart your open Claude Code windows after switching to look-ups; a switch to the push counts from your next prompt. `memjoin doctor` shows which one is set.

### Update

Close every Claude Code session, pull the clone, then:

```bash
claude plugin marketplace update memjoin
claude plugin update memjoin@memjoin
```

**Coming from 0.2.0:** Claude now looks your records up instead of getting them with each prompt. To keep the old way, set `delivery = "push"` ([above](#choose-how-claude-gets-your-records)).

On Windows an open session locks `memjoin-mcp.exe`, so a reinstall can fail and leave `memjoin` missing from PATH. With every session closed, `uv tool install --force --editable <folder>` puts it back.

## Daily use

Mostly you just work. Hooks log each session, and consolidation turns finished sessions into memory.

| In Claude Code | What it does |
|---|---|
| "remember that …", "that's wrong, …" | stores or corrects a fact at once |
| `/memjoin:consolidate` | reads the waiting sessions, then shows what changed and how to undo it |
| `/memjoin:memory-review` | goes through doubtful records with you |
| `/memjoin:build`, `/memjoin:learn` | build mode: just the work, no teaching; learn mode: the default |

| In your terminal | What it does |
|---|---|
| `memjoin profile` | prints the card Claude sees |
| `memjoin stats` | tokens, sessions, tasks and estimates |
| `memjoin estimate feature 45m` | the corrected estimate for a raw one |
| `memjoin revert r7` | undoes one consolidation run |
| `memjoin forget f13` | deletes a record for good: database, local backups, export and transcript copies |
| `memjoin export` | writes the memory as Markdown |
| `memjoin doctor` | checks the setup |

### Consolidate every night

`memjoin timer install [--at HH:MM]` runs `memjoin consolidate --auto` once a day (default 03:30) on your normal Claude login, and catches up after a missed run. It needs `claude` on PATH. It uses a scheduled task on Windows and a systemd user timer on Linux; there, a timer that should run while you are logged out also needs `sudo loginctl enable-linger $USER`. A failed run shows on the card and in `memjoin doctor`. `memjoin timer remove` takes it away.

### Back up off the machine

The install also gives you `sysbackup`: encrypted backups of this and any other folder you list, with restic to Backblaze B2. Restoring needs only restic, the password and a B2 key. See [`src/sysbackup/README.md`](src/sysbackup/README.md). A record you forget stays in the backup's history until you run the command that `memjoin forget` names at the end.

## What is untested

- **macOS.** It runs on Windows 11 every day, and a clean install has been checked on Linux in a container.
- **Several machines sharing one memory.** The code for it is here (`[server]` in `config.toml`, `memjoin serve`), but it hasn't been tried on a real server yet. Leave `[server]` out, and memjoin stays on one machine.
- **Claude Desktop,** below.
- **Other people.** The evals use a fictional example user, and the only real user so far is the author.

## Claude Desktop

Untested. The installed Desktop app can use the four MCP tools (`recall`, `remember`, `fix`, `get_learner_context`), but it has no hooks: no card, no automatic context, no task times, and its chats aren't consolidated. In **Settings → Developer → Edit Config**, add the server with its full path (`where.exe memjoin-mcp` on Windows, `which memjoin-mcp` elsewhere), then quit and restart Desktop:

```json
{
  "mcpServers": {
    "memjoin": { "command": "C:/Users/you/.local/bin/memjoin-mcp.exe" }
  }
}
```

Another data folder goes in `"env": {"MEMORY_HOME": "..."}` next to `command`.

## How it is put together

```mermaid
flowchart LR
  CC[Claude Code] -->|hook events| H[adapters/cli]
  CC -->|tool calls| M[adapters/mcp]
  H --> C[memjoin.core]
  M --> C
  C --> D[(memory.db<br/>SQLite + FTS5)]
```

| Path | What |
|---|---|
| `src/memjoin/core/` | all the logic; imports neither MCP nor an adapter (a test enforces it) |
| `src/memjoin/adapters/` | thin layers: the hook commands and the MCP server |
| `src/memjoin/evaluation/`, `eval/` | the evals, their example-user data and the results |
| `src/sysbackup/` | the backup, a part of its own that imports nothing from memjoin |
| `plugin/` | the Claude Code plugin: hooks, skills and the consolidator agent |
| `tests/` | the test suite, mirroring `src/` |
| `docs/` | the [write-up](docs/writeup.md) and the guide to [moving the memory to a server](docs/move-to-a-server.md) |

## Develop

```bash
uv sync                                  # .venv with the dev tools
scripts/check.sh                         # lock file, format, lint, types, tests
claude --plugin-dir plugin               # a session with the plugin from this checkout
```

On Windows, run the script in Git Bash. The retrieval eval needs no model: `uv run python -m memjoin.evaluation retrieval`.

## Licence

MIT, see [LICENSE](LICENSE). Borrowed code is credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
