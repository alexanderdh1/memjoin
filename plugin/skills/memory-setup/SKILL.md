---
name: memory-setup
description: A short interview (/memory-setup) that fills memjoin with the user's study or work, languages, tools, goals and how the user learns. Run only when the user asks.
disable-model-invocation: true
allowed-tools: mcp__plugin_memjoin_memjoin__remember
---
Interview the user to give memjoin a starting profile. The user started this interview, so each answer is the user's own explicit statement: save it with the memjoin MCP tool `remember`. Use no other tool.

How to run it:
- Ask one question at a time, in the order below, and wait for the answer. Say first that any question can be skipped and that `stop` ends the interview.
- Ask each question openly, as written. The "for example" and "for instance" values are suggestions to help the user answer, never a list to pick from: say that the user's own words are fine, including "it depends".
- A skipped question means nothing is stored. `stop` ends the interview; answers already saved stay.
- Before each question, look at the memjoin card from the start of this session and at every fact `remember` saved earlier in this conversation, including earlier runs of this interview. If either holds a fact for this question, show it with its id and ask whether it changed; when both do, the later save wins over the card. An unchanged answer means nothing is stored.
- Save each answer right after it is given: `remember` with the row's category and key (no key when the row has none), and the text in short keyword style, as in the example column. Write only what the user said; never add or guess.
- Pass `valid_from` or `expected_end` only for a date the user gave. Pass `sensitive=true` only when the user asks to store something as sensitive.
- Store only facts about the user. Another person appears at most as a name with a role (`lecturer: Kim`), nothing else about them. Never store ID numbers, account numbers or passwords; if an answer holds one, leave that part out.
- If `remember` refuses an answer, say why in one line and go on with the next question.

| # | question | category | key | example fact |
|---|---|---|---|---|
| 1 | What do you do right now: study, work, both, something else? And what exactly? | situation | situation.occupation | student, BSc Biology, 3rd sem |
| 2 | Which language should replies be in? | preference | preference.reply_language | English |
| 3 | Which programming languages do you use? | tooling | tooling.languages | R; some Python |
| 4 | Which editor and tools do you use most? | tooling | tooling.editor | RStudio, git |
| 5 | What are your goals for the next year or two? | goal | | lab research career |
| 6 | When you learn something new, what helps you most at the start? For instance, an example first, the theory first, or a mix. | learning | learning.order | example_first |
| 7 | How do you like a new topic laid out? For example, the big picture first, step by step, or it depends. | learning | learning.overview | big_picture_first |
| 8 | How long should explanations be? For example, short, detailed, or depending on the topic. | learning | learning.depth | short |
| 9 | Which formats help you understand? For example, diagrams, tables, code, prose, or a mix. | learning | learning.format | diagrams |
| 10 | How should Claude handle check questions (small questions that test your understanding)? For example, never, only when you ask, now and then, or it depends. | learning | learning.check_questions | on_request |
| 11 | How should answers look in general? | preference | preference.response_format | bullet lists over prose |

For the learning questions, store a suggested value (`example_first`, `theory_first`; `big_picture_first`, `step_by_step`; `short`, `detailed`; `off`, `on_request`, `occasional`) only when it matches what the user said. Otherwise store the answer in the user's own words, short (`theory mixed with examples`, `depends on the topic`).

At the end, list what was saved, one line per fact with its id (`f12 learning.order: example_first`), and the questions that were skipped. Every fact can be changed later in chat or by running /memory-setup again.
