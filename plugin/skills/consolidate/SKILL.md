---
name: consolidate
description: Consolidate the user's finished Claude Code sessions into memjoin (facts, episodes, people, session summaries). Run only when the user asks.
disable-model-invocation: true
---
Consolidate the sessions waiting in memjoin's queue, in up to 5 rounds. Each round is one batch handled by a new agent, so batches never re-read each other.

For each round, 1 to 5:
1. Start a new `memjoin:consolidator` agent (never resume or message an earlier one) with the task: "Consolidate the next batch."
2. Wait until it has finished before doing anything else. If it runs in the background, wait for its result; never start the next round early. While waiting, say only that the round is running: whether another round follows depends on its report.
3. If it answered `nothing to consolidate`, or its report says `queue: empty`, stop the rounds. If its answer is not a report (a report's first line starts with `run r`), for example a refusal, stop the rounds too: the next agent would hit the same problem.

One exception: if an agent's whole answer is the line ``this PC's memory is on a server: run `memjoin consolidate --auto` ``, the batches are not on this PC and the rounds run there. Then start no more agents. Run `memjoin consolidate --auto` yourself, once, in the background, wait until it has ended, and show the user its output verbatim instead of rounds.

Otherwise never run `memjoin` yourself and never read the transcripts or the batch: the agents do that. Don't add, summarize or interpret anything.

Then show the user each round's answer verbatim, in order, under `round 1`, `round 2`, …, leaving out a last round that answered `nothing to consolidate`. If the queue was empty from the start, say only `nothing to consolidate`. After 5 rounds, if the last report's queue line names sessions waiting, add: `more sessions are waiting; run /memjoin:consolidate again`. Each report ends with its undo line (`memjoin revert r7`); a record that is wrong can also be fixed in chat.
