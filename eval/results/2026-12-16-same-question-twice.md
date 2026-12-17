# The same question with and without memjoin's context, 2026-12-16

For the write-up's "The same question, with and without memjoin". One question, the example user, three runs each way, all six answers below in full.

- **How:** `claude -p --safe-mode --tools "" --strict-mcp-config --no-session-persistence --disable-slash-commands --model opus` (Claude Code 2.1.348) in an empty folder, so no hooks, memory, rules or tools of the machine were loaded.
- **With:** the example user's card at the end of the system prompt, and the hint after the question. memjoin's own hooks deliver the same text in another place, and its MCP instructions weren't included.
- **Which runs are quoted:** run 1 of each, decided before the runs.

| In the answer | without (3 runs) | with (3 runs) |
|---|---|---|
| right test (Welch) | 3 | 3 |
| code in R as well as Python | 3 | 0 |
| worked example before the theory | 0 | 3 |
| shows what unequal spread does to the ordinary test | 0 | 3 |
| a drawing or tree | 0 | 1 (run 2) |
| mentions the user's leaf sizes | 0 | 2 (runs 2 and 3) |
| explains what a t-test is | 0 | 0 |
| words | 268 · 289 · 236 | 329 · 377 · 319 |

**Run twice with a card.** The first set had a card that said "uses R in RStudio". The example user was then changed to Python, for the text and before these answers existed, and the three runs with a card were made again. The runs without a card never saw it, so they are the same. The R set had a drawing or tree in all three answers and the leaf sizes in one; the other rows came out the same way.

**Limits:** one question, counted by the same model that wrote the write-up, and no comparison with a Markdown file holding the same notes.

## The question

```
the groups have unequal spread, which test should I use?
```

## The card

```
SessionStart hook additional context: memjoin · about the user · 2026-11-05 · ids for corrections
prefs: bullet lists over prose (f2)
learning: order example first, then theory (f3) · learns well from diagrams (f4)
now: BSc Biology, Example University (e1, →2028-06) · Genetics course (e2)
project here: plot-app (e5) · +1 other projects (recall)
tools: uses Python in Jupyter notebooks (f6) · uses git for coursework (f7)
goal: aims for a lab research career (f8)
upcoming: field trip to a bird island from 2027-05 (f11, from 2027-05)
```

## The question with the hint

```
the groups have unequal spread, which test should I use?

UserPromptSubmit hook additional context: memjoin · relevant
plot-app exports CSV with semicolons for Excel (f13)
statistics: t-test can_apply (concept c1, shown, last 2026-11)
evidence (concept c1): shown can_apply · unaided · 2026-11-05: "ran a Welch t-test on leaf sizes" (v2)
learn[statistics]: detailed explanations in statistics (f5)
```

## Without, run 1

````markdown
Use **Welch's test**, which doesn't assume equal variances:

- **Two independent groups:** Welch's t-test
- **Three or more independent groups:** Welch's ANOVA, followed by Games-Howell for pairwise comparisons (not Tukey's HSD, which assumes equal variances)

| | Two groups | 3+ groups | Post-hoc |
|---|---|---|---|
| **R** | `t.test(y ~ g)` (Welch is the default) | `oneway.test(y ~ g)` (Welch is the default) | `rstatix::games_howell_test()` |
| **Python** | `scipy.stats.ttest_ind(a, b, equal_var=False)` | `pingouin.welch_anova()` | `pingouin.pairwise_gameshowell()` |

Some cases need a different approach:

- **Paired or repeated measures:** Welch doesn't apply. For two conditions, use a paired t-test, which works on the differences, so unequal spread between conditions doesn't matter. For three or more, use repeated-measures ANOVA with a Greenhouse-Geisser correction, or a mixed model.
- **Small samples with strong skew or outliers:** Welch still compares means and can be unreliable here. Consider Welch on trimmed means (Yuen's test), or a log transform if the data are positive and spread grows with the mean.
- **Covariates or several factors:** use regression with heteroscedasticity-robust (HC3) standard errors.

Mann-Whitney and Kruskal-Wallis aren't automatic fixes for unequal spread. When the spreads differ, they no longer cleanly test for a difference in medians. If you want a rank-based test, Brunner-Munzel handles unequal spread better for two groups.

You also don't need to run Levene's test first to decide. Using Welch by default is generally better, since it loses very little power even when the variances are equal.

How many groups do you have, are they independent, and roughly how large is each one? With that, I can confirm the exact test.
````

## Without, run 2

````markdown
Use **Welch's test**, which doesn't assume equal variances:

- **Two independent groups:** Welch's t-test
- **Three or more independent groups:** Welch's ANOVA, followed by Games-Howell for pairwise comparisons (not Tukey's HSD, which assumes equal variances)

| | Two groups | 3+ groups |
|---|---|---|
| **R** | `t.test(y ~ g)` (Welch is the default) | `oneway.test(y ~ g)`, then `rstatix::games_howell_test()` |
| **Python** | `scipy.stats.ttest_ind(a, b, equal_var=False)` | `pingouin.welch_anova()`, then `pingouin.pairwise_gameshowell()` |

Some cases need a different approach:

- **Paired or repeated measurements:** Welch doesn't apply. For two conditions, use a paired t-test, which works on the differences, so unequal spread between conditions isn't a problem. For three or more, use a repeated-measures ANOVA with Greenhouse-Geisser correction or a mixed model.
- **Small samples with strong skew or outliers:** Welch still compares means and can be unreliable here. Consider a trimmed-means (Yuen-Welch) test, or Brunner-Munzel if you want to know whether one group tends to have larger values.
- **Spread that grows with the mean:** this is common with positive, right-skewed data. A log transform or a suitable GLM may fit better, though a log transform changes the question to one about ratios.
- **Covariates or multiple factors:** use regression with heteroscedasticity-robust standard errors (HC3).

Mann-Whitney and Kruskal-Wallis aren't automatic fixes for unequal variances. When spreads differ, they no longer cleanly test for a difference in medians, and their error rates can be off.

You also don't need to run Levene's test first to decide. Using Welch by default is generally better, since it loses very little power even when the variances are equal.

How many groups do you have, roughly how many observations are in each, and are they independent? With that, I can confirm the exact test.
````

## Without, run 3

````markdown
Use **Welch's test**, which doesn't assume equal variances:

- **Two independent groups:** Welch's t-test
- **Three or more independent groups:** Welch's ANOVA, followed by Games-Howell for pairwise comparisons (not Tukey's HSD, which assumes equal variances)

| | Two groups | Three or more groups |
|---|---|---|
| **R** | `t.test(y ~ g)` (Welch is the default) | `oneway.test(y ~ g)`, then `rstatix::games_howell_test()` |
| **Python** | `scipy.stats.ttest_ind(a, b, equal_var=False)` | `pingouin.welch_anova()`, then `pingouin.pairwise_gameshowell()` |

Some cases need a different approach:

- **Paired or repeated measurements:** Welch doesn't apply. Use a paired t-test for two conditions, or a mixed model or repeated-measures ANOVA with a sphericity correction for more.
- **Small samples with strong skew or outliers:** Welch still compares means, so it can be unreliable here. Consider Welch on trimmed means (Yuen's test) or a bootstrap. If spread grows with the mean, a log transform may fix both problems.
- **Covariates or multiple factors:** use regression with heteroscedasticity-robust standard errors (HC3).
- **Counts or proportions:** use a model suited to that data, such as a Poisson, negative binomial or logistic model.

Don't switch to Mann-Whitney or Kruskal-Wallis just because the spreads differ. With unequal spread, they no longer cleanly test for a difference in medians, and their error rates can be off too.

How many groups do you have, roughly how large are they, and are the observations independent? With that I can confirm the choice.
````

## With, run 1

````markdown
**Use Welch's t-test for two groups, or Welch's ANOVA with Games-Howell post-hoc tests for three or more.** This assumes independent groups and a numeric outcome.

**Example: two groups with unequal spread**
- Group A: n = 10, mean 20, SD 6
- Group B: n = 40, mean 16, SD 2
- Student's t-test (assumes equal spread): t ≈ 3.58, df = 48, p < 0.001
- Welch's t-test: t ≈ 2.08, df ≈ 9.5, p ≈ 0.07
- The data are the same, but the conclusion changes. Student's result is overconfident here because the small group is the noisy one.

**In Python**
```python
from scipy import stats
import pingouin as pg

# 2 groups
stats.ttest_ind(a, b, equal_var=False)

# 3+ groups (df in long format)
pg.welch_anova(data=df, dv="value", between="group")
pg.pairwise_gameshowell(data=df, dv="value", between="group")
```

**Why it works**
- Student's t-test pools both variances into one estimate, so the large, tidy group B hides how noisy group A is.
- Welch keeps them separate: SE = √(s₁²/n₁ + s₂²/n₂). Here that gives 1.92, versus 1.12 when pooled.
- Welch also lowers the degrees of freedom, reflecting that most of the uncertainty comes from only 10 values.
- Unequal spread matters most when group sizes also differ.

**Watch out for**
- **Pre-testing:** don't use Levene's test to choose between Student and Welch. Welch loses very little when spreads are equal, so it is a good default.
- **Mann-Whitney U:** it isn't a fix for unequal spread. With different spreads, it no longer cleanly compares medians.
- **Non-normal data:** Welch still assumes roughly normal data or decent sample sizes. If spread grows with the mean, as it often does in biology, consider a log transform.
- **Paired data:** for the same individuals measured twice, use a paired t-test. Unequal spread between the two conditions isn't a problem there.

How many groups do you have, roughly how many samples are in each, and are any measurements paired? With that I can confirm which one fits.
````

## With, run 2

````markdown
**Use Welch's t-test for two groups, or Welch's ANOVA for three or more.** Two groups is the same test you ran on your leaf sizes.

**Example: two groups of leaf lengths**

| Group | n | mean | SD |
|---|---|---|---|
| Shade | 8 | 24 mm | 4 |
| Sun | 20 | 21 mm | 1 |

- **Student's t-test** (assumes equal spread): t ≈ 3.19, df = 26, p ≈ 0.004
- **Welch's t-test** (doesn't): t ≈ 2.09, df ≈ 7.4, p ≈ 0.07
- Student's looks convincing only because it blends the noisy shade group with the tight sun group, which understates the uncertainty.

**Which test to pick**

```
Are the measurements independent?
├─ No, paired/repeated → paired t-test (2 conditions)
│                        repeated-measures/mixed model (3+)
└─ Yes → how many groups?
         ├─ 2  → Welch's t-test
         └─ 3+ → Welch's ANOVA → Games-Howell post hoc
```

**In your notebook**

```python
from scipy import stats
stats.ttest_ind(a, b, equal_var=False)   # Welch, 2 groups

import pingouin as pg                    # 3+ groups
pg.welch_anova(data=df, dv="value", between="group")
pg.pairwise_gameshowell(data=df, dv="value", between="group")
```

**Why it works**
- **Standard error:** Welch keeps each group's variance separate, √(s₁²/n₁ + s₂²/n₂), instead of pooling them.
- **Degrees of freedom:** these shrink when the estimate relies mostly on a small, noisy group. That's why df fell from 26 to 7.4.
- **When it matters most:** unequal spread combined with unequal group sizes. If the smaller group has the larger spread, Student's gives too many false positives.

**Watch out for**
- **Normality:** Welch still assumes roughly normal data within each group, or reasonably large samples. Check for strong skew and outliers.
- **Mann-Whitney U:** this isn't an automatic fix for unequal spread. It tests whether one group tends to have larger values, and only compares medians if the distributions have the same shape.
- **Spread that grows with the mean:** this is common in biological measurements, and a log transform may suit the data better.
- **Pre-testing:** you don't need a Levene's test to "earn" Welch. Using it by default costs very little when the spreads are equal.

How many groups do you have, how many samples are in each, and are any of them paired? With that I can confirm the exact test.
````

## With, run 3

````markdown
**Use Welch's test.** Which version depends on how many groups you have:

- **2 independent groups:** Welch's t-test, the one you ran on leaf sizes
- **3+ independent groups:** Welch's ANOVA, then Games-Howell for pairwise comparisons
- **Paired measurements** (same plant before/after): paired t-test, where unequal spread between the groups isn't a problem

**Example**

| | n | mean | SD |
|---|---|---|---|
| Group A | 10 | 20 | 2 |
| Group B | 30 | 24 | 8 |

- Student's t-test: t ≈ 1.55, df = 38, p ≈ 0.13
- Welch's t-test: t ≈ 2.51, df ≈ 36.7, p ≈ 0.02

```python
from scipy import stats
stats.ttest_ind(a, b, equal_var=False)   # 2 groups

import pingouin as pg                    # 3+ groups
pg.welch_anova(data=df, dv="value", between="group")
pg.pairwise_gameshowell(data=df, dv="value", between="group")
```

**Why they differ**

- Student's pools both spreads into one shared variance, which is wrong if the true spreads differ.
- Welch keeps them separate: `SE = √(s₁²/n₁ + s₂²/n₂)`, then adjusts the degrees of freedom to match.
- With unequal group sizes, pooling misleads in a predictable direction:

```
larger group has more spread   → Student's too cautious (misses effects)
smaller group has more spread  → Student's too lenient  (false positives)
```

**Watch out for**

- **Mann-Whitney isn't a fix for unequal spread.** It compares ranks rather than means, and unequal spread can distort it too.
- **You don't need Levene's test first.** Welch costs very little power when spreads are equal, so it's a good default.
- **Welch still assumes** independent observations and roughly normal data, or reasonably large groups.
- **If spread grows with the mean**, which is common in biological measurements, a log transform may suit positive data better. You'd then be comparing ratios (geometric means) rather than differences.

How many groups do you have, roughly how big are they, and are the measurements paired? With that I can confirm the exact test.
````
