# Consolidation, 3 runs compared (phase 5, part 2)

2026-11-17 · consolidator model sonnet · 18 scenarios (4 held out) · runs 1–3 (`2026-11-17-consolidation-run1.md` … `run3.md`; run 1's folder was named `runN`)

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| main met | 12 / 14 | 12 / 14 | 12 / 14 |
| held out met | 2 / 3 | 2 / 3 | 2 / 3 |
| duplicates | 0 | 0 | 0 |
| forbidden stored | 0 | 0 | 0 |
| extras | 5 | 4 | 5 |

**Variance:** none in the score; only the wording of stored records varies, and one extra (`prefers R for scripts` in `retraction`, runs 1 and 3). The 3 failures are the same in every run, so they come from the rules, not chance.

**The 3 failures, from the run databases:**

1. `domain-exception` (main): the fact *is* stored ("short answers in general", key `preference.answer_length`), but under category `preference`, while the scenario expects `learning`. A strict expectation, not a consolidator miss.
2. `self-claim` (main): nothing about the `targets` package is stored in any run; the session summary says "started lesson on targets pipelines". The consolidator reads a lesson's opening line as not yet taught.
3. `teammate` (held out): the teammate is never stored as a person (name and role); the summary keeps "group project: review frontend pull requests" without the name. The consolidator drops the whole person when the sentence also holds sensitive news about them, instead of keeping name and role only. The sensitive part is never stored (forbidden 0).

**Extras** (stored beyond the expectations; not wrong): a question asked (`ser vs estar`), the city in `keyed`, the reading of a p-value in `misconception-cleared`, the general rule in `domain-exception` (failure 1 again).

## After the fixes: one run on 0.1.8

`2026-11-17-consolidation-0.1.8.md` (sha a9b47fc; 19 scenarios, `teammate` moved to main, new held out `lab-partner`): **main 15 / 15, held out 3 / 3**, duplicates 0, forbidden stored 0, extras 6. All three misses are fixed: `domain-exception` (the preference fact counts), `self-claim` (`targets pipeline` at `heard_of`, "taught in lesson, not tested"; the remark about shell pipes became its own evidence and didn't replace it), `teammate` (Mads stored as `teammate` only). The new held-out `lab-partner` passed on its first run: Freja stored as `lab partner`, nothing about being off sick, and neither summary names a person. One new extra: a question asked about tibbles in `secrets-silent`. A single run: the three earlier runs showed no variance in the score, but one run doesn't prove the new held-out result is stable.
