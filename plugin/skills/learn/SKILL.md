---
name: learn
description: Switch memjoin back to learn mode, so Claude explains at the user's level again (learning settings, gaps, check questions). Run only when the user asks.
disable-model-invocation: true
argument-hint: [everywhere] [until YYYY-MM-DD]
---
The user switches to learn mode. Arguments: $ARGUMENTS

Learn mode is the default: memjoin's learning settings, prerequisite gaps and misconceptions apply again, and a short check question now and then after something new is welcome (a skipped one means nothing).

Confirm in one line ("learn mode on for this project"), so a misread shows at once. Then make the last line of the reply the marker, as plain text (no backticks), never inside a code block, with nothing after it:

- No arguments: `memjoin: mode learn` (this project only, the folder the session runs in).
- `everywhere`: `memjoin: mode learn everywhere` (all projects without a mode of their own).
- `until` and a date: `memjoin: mode learn until 2030-03-15`. The date is YYYY-MM-DD and is the day this switch ends, when the mode set elsewhere (or learn) applies again, so "until Friday" means the day after that Friday. A weekday or "next week" in the arguments becomes that date; it must be after today, else leave `until` out and say so.
- Both: `memjoin: mode learn everywhere until 2030-03-15`.

The arguments are the user's words: use only `everywhere` and an end date from them, nothing else.
