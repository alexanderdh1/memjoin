---
name: build
description: Switch memjoin to build mode, so Claude just does the work and doesn't teach until the user switches back. Run only when the user asks.
disable-model-invocation: true
argument-hint: [everywhere] [until YYYY-MM-DD]
---
The user switches to build mode. Arguments: $ARGUMENTS

Build mode means no teaching and no check questions: do the work, and explain on request ("how did you build this?"). Facts and preferences still apply.

Confirm in one line ("build mode on for this project"), so a misread shows at once. Then make the last line of the reply the marker, as plain text (no backticks), never inside a code block, with nothing after it:

- No arguments: `memjoin: mode build` (this project only, the folder the session runs in).
- `everywhere`: `memjoin: mode build everywhere` (all projects without a mode of their own).
- `until` and a date: `memjoin: mode build until 2030-03-15`. The date is YYYY-MM-DD and is the first day back in learn mode, so "until Friday" means the day after that Friday. A weekday or "next week" in the arguments becomes that date; it must be after today, else leave `until` out and say so.
- Both: `memjoin: mode build everywhere until 2030-03-15`.

The arguments are the user's words: use only `everywhere` and an end date from them, nothing else.
