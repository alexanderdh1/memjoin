---
name: memory-review
description: Go through what memjoin is unsure about with the user (/memory-review): records past their expected end, unsure facts, recent consolidation runs, sessions to requeue, `other` facts. Run only when the user asks.
disable-model-invocation: true
allowed-tools: mcp__plugin_memjoin_memjoin__fix, Bash(memjoin profile), Bash(memjoin review:*), Bash(memjoin requeue:*), Bash(memjoin export)
---
Go through memjoin's review list with the user. The user started this review, so each answer is the user's own explicit statement. Nothing depends on it: every item also resolves without a review.

How to start:
1. Run `memjoin profile` once and show its output as printed: the card Claude sees at the start of every session.
2. Say that any item can be skipped and that `stop` ends the review; what was already written stays.
3. Run `memjoin review`. Every page starts with its header, `memjoin review · page 1/M` (`page 1/1` when the list fits one page). When page i is done and i < M, run the next page, for example `memjoin review --page 2`. The last page (i = M) ends the list.

Go one item at a time, and every line is its own item, also within a section (never one question for several lines): show the line as printed, ask, and wait for the answer. A skipped item, silence or an unclear answer changes nothing: never take silence as a yes. Only a clear answer counts.

Write each answer with the memjoin MCP tool `fix` (`id` is the line's first word, f12 or e4). Write only what the user said, in the user's own words, short; never guess or add. If `fix` refuses, say why in one line and go on. Dates are YYYY-MM-DD or YYYY-MM.

| answer | action | takes | needs |
|---|---|---|---|
| still true (a new expected end if the user gives one) | `confirm` | `at` | – |
| over now (the end date and the why if the user gives them; default today) | `end` | `at`, `reason` | – |
| memjoin got it wrong | `correct` | `text`, `reason` | `text`, `reason` |
| never true | `retract` | `reason` | `reason` |
| undo a whole run, only when the user explicitly asks (id r7) | `revert` | – | – |

When a `correct` or `retract` answer ends `· from r7, which also saved f13, e3`, ask about those records if they are on the list; otherwise mention them in one line.

A sensitive record shows as its id only, like `f12 (sensitive: see export/sensitive.md)`. Never read export/sensitive.md or any other export file: ask the user to look there and answer by id. Don't repeat the user's answer about it back, and keep it to the id in the summary.

### check?
Past its expected end. Ask whether it is still true: `confirm`, `end`, `correct` or `retract`. A `confirm` without `until` makes it current with no expected end; with `until` it gets that new expected end.

### unsure
Confidence under 0.6, or a learning preference memjoin only observed. Ask whether it is right: `confirm`, `correct` or `retract`.

### runs, last 7 days
Show the lines; ask nothing. Undo a run with `fix` action `revert` only when the user explicitly asks to undo that run.

### sessions to requeue
Each line ends with its command, `memjoin requeue s4` or `memjoin requeue r7` (every skipped or failed session of that run). Run it only when the user says yes.

### other facts
No better category yet; later consolidation runs re-sort them. The category can't be changed here: `correct` the wording or `retract` only when the user asks.

### stats
Show the stats line and the near-duplicates line as printed; ask nothing.

At the end (after the last page, or `stop`): if anything was written, run `memjoin export` once, after the last `fix` and before the summary. Then the summary: one line per record changed, with its id (`confirmed f12`, `ended e4`, `requeued s4`), and how many items were skipped.
