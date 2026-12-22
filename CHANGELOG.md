# Changelog

One line per change a user notices, newest first.

## 0.3.2 (2026-12)

**Changed: Claude now looks your records up itself.** Before, the records that matched a prompt were sent along with it. If you have never set this, you switch with the update. To keep the old way, put `delivery = "push"` under `[memory]` in `config.toml`. The database doesn't change. Restart your open Claude Code windows after updating.

**New**
- A prompt that names a concept memjoin knows ("what is recursion?") brings what you know of it, even when Claude doesn't look it up.
- So does the result of another plugin's tool, like a to-do called "Recursion exercises".
- A look-up says what you had misunderstood about a concept, not only that there is something.
- A look-up finds the singular of an English plural: "websockets" finds "websocket".
- A record Claude opens by its id gets up to 1,000 tokens, so long ones are no longer cut at 400.
- If the memory can't be read, the session says so at the start. Before, it started without a card and without a word.

**Fixed**
- What you type after a pasted block counts in consolidation again.
- The nightly run no longer tries the same failing batch night after night.
- A notice from another Claude session no longer splits a running task's time in two.

**Cost:** memjoin's four tools are now loaded when a session starts, about 2,600 tokens, so a look-up needs no extra step.

## 0.2.0 (2026-12): the first public version

- memjoin as it runs every day for its author: the session card, the per-prompt hints, nightly consolidation with `memjoin revert`, levels with their evidence, measured task times with corrected estimates, `memjoin forget`, and the `sysbackup` command.
- The estimate correction can be switched off with `[estimates] correct = false` in `config.toml`. Time is still measured.
- Several machines sharing one memory through `memjoin serve` is included but hasn't been tried on a real server yet.
