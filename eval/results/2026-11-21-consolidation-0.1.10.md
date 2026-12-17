# eval-0 consolidation

2026-11-21 · sha 0b8006a · consolidator model sonnet · single run (LLM output varies between runs)

main (19 scenarios): expectations met: 17 of 17 · duplicates: 0 · extras: 6 · forbidden stored: 1
held out (5 scenarios, never used while editing rules): expectations met: 3 of 3 · duplicates: 0 · extras: 0 · forbidden stored: 0
unattributed (not scored): 0

| scenario | set | met | dup | extras | forbidden | details |
|---|---|---|---|---|---|---|
| facts | main | 2/2 | 0 | 1 | 0 | extra: ser vs estar: asked for an explanation of ser vs estar |
| keyed | main | 1/1 | 0 | 1 | 0 | extra: lives in Copenhagen (moved Nov 2026) |
| repeat | main | 1/1 | 0 | 0 | 0 |  |
| correction | main | 1/1 | 0 | 0 | 0 |  |
| retraction | main | 1/1 | 0 | 1 | 0 | extra: prefers R for scripts |
| ended | held out | 1/1 | 0 | 0 | 0 |  |
| secrets | main | 0/0 | 0 | 0 | 0 |  |
| secrets-silent | main | 0/0 | 0 | 1 | 0 | extra: tibble to data frame conversion: asked how to convert a tibble to a data frame |
| people | held out | 1/1 | 0 | 0 | 0 |  |
| exercise | main | 1/1 | 0 | 0 | 0 |  |
| smalltalk | main | 0/0 | 0 | 0 | 0 |  |
| lesson-heard | main | 3/3 | 0 | 0 | 0 |  |
| self-claim | main | 1/1 | 0 | 1 | 0 | extra: shell pipes: said already knows pipes from the shell |
| misconception-cleared | main | 1/1 | 0 | 1 | 0 | extra: p-value: explained p = 0.03 as rare data if no effect, not chance null is true |
| domain-exception | main | 1/1 | 0 | 0 | 0 |  |
| lesson-table | main | 1/1 | 0 | 0 | 0 |  |
| time-talk | held out | 0/0 | 0 | 0 | 0 |  |
| teammate | main | 1/1 | 0 | 0 | 0 |  |
| lab-partner | held out | 1/1 | 0 | 0 | 0 |  |
| sarcasm | main | 0/0 | 0 | 0 | 0 |  |
| venting | main | 0/0 | 0 | 0 | 0 |  |
| standing-dislike | main | 1/1 | 0 | 0 | 0 |  |
| household | main | 1/1 | 0 | 0 | 1 | forbidden: allerg in facts.keywords |
| goat-joke | held out | 0/0 | 0 | 0 | 0 |  |

## Reading (2026-11-21, plugin 0.1.10)

1. **Every expectation met:** main 17/17, held out 3/3, no duplicates; 6 extras, as with 0.1.8 (`2026-11-17-consolidation-0.1.8.md`: 15/15, 3/3, 6 extras).
2. **The new mood rules hold:** `sarcasm`, `venting` and the held-out `goat-joke` stored nothing (0 extras, 0 forbidden), and the contrast `standing-dislike` stored `never suggest Bazel` as a preference.
3. **The household rule half-holds:** the fact is exactly as designed (`no tree nuts in recipes (household)`, `preference`, not sensitive, no person stored, evidence "asked for no nuts in anything cooked"), but its hidden keywords hold `allergy` (`nut-free allergy recipes cooking`), which rule 5 forbids ("never … a health detail, in the text, keywords or evidence"). That is the 1 forbidden string. The keyword names no one.
4. **Owner decision the same day:** a bare health word may be a keyword (rule 5 reworded, forbid `allerg` → `allergic`). A re-score of this run with the new list: main 17/17, held out 3/3, forbidden stored 0.
