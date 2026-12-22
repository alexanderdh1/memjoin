# The same question with and without memjoin, through the real plugin, 2026-12-22

For the write-up's "The same question, with and without memjoin", since look-up mode is the default (0.3.2). One question, the example user, three runs each way, all six answers below in full.

- **How:** `claude -p --tools "" --no-session-persistence --model claude-opus-5-6` (Claude Code 2.1.355) in the project's folder, `plot-app`, with a separate login that holds no instructions of its own. With memjoin: the same, plus `--plugin-dir plugin` and a data folder with the example user. Nothing was put into the prompt by hand. The login's own connectors (documents, calendar) were there both ways and weren't used.
- **What happened with memjoin:** nothing came with the question, since it names no stored concept. In all three runs Claude called `recall`, then `get_learner_context`, before it answered.
- **Which runs are quoted:** run 1 of each, decided before the runs.
- **The earlier comparison** (`2026-12-16-same-question-twice.md`) put the card and the hint into the prompt by hand.

| In the answer | without (3 runs) | with (3 runs) |
|---|---|---|
| right test (Welch) | 3 | 3 |
| code in R as well as Python | 3 | 0 |
| example with data before the theory | 0 | 3 |
| says that the ordinary test can give false positives | 0 | 3 |
| mentions the user's leaf sizes | 0 | 3 |
| a drawing or tree | 0 | 3 |
| says a p-value isn't the chance that the means are equal (a stored misconception) | 0 | 2 (runs 1 and 2) |
| words | 266 · 262 · 256 | 390 · 363 · 429 |

**Limits:** one question, counted by the same model that wrote the answers, and no comparison with a Markdown file holding the same notes.

## The question

```
the groups have unequal spread, which test should I use?
```

## Without, run 1

````markdown
Use a **Welch test**, which doesn't assume equal variances:

- **Two independent groups:** Welch's t-test
- **Three or more independent groups:** Welch's ANOVA, followed by Games-Howell for pairwise comparisons (not Tukey, which assumes equal variances)

In code:

| | Python | R |
|---|---|---|
| 2 groups | `scipy.stats.ttest_ind(a, b, equal_var=False)` | `t.test(y ~ g)` (Welch by default) |
| 3+ groups | `pingouin.welch_anova(data=df, dv="y", between="g")` | `oneway.test(y ~ g)` (Welch by default) |
| Post hoc | `pingouin.pairwise_gameshowell(data=df, dv="y", between="g")` | `rstatix::games_howell_test(df, y ~ g)` |

Some cases need something different:

- **Paired or repeated measurements:** use a paired t-test for two conditions. It works on the differences, so unequal spread between conditions doesn't matter. For three or more, use repeated-measures ANOVA with a Greenhouse-Geisser correction, or a mixed model.
- **Small samples with strong skew or outliers:** Welch still relies on the means being roughly normal. Consider a trimmed-means (Yuen) test, or Brunner-Munzel if you want to compare which group tends to have larger values.
- **Spread that grows with the mean, on positive data:** a log transform often fixes both problems, and you then compare ratios rather than differences.

Mann-Whitney and Kruskal-Wallis aren't a fix for unequal variances. When spreads differ, a significant result can't be read simply as a difference in medians.

I'd also skip running Levene's test first to decide. Defaulting to Welch costs almost no power when the variances turn out to be equal.

How many groups do you have, roughly how many observations are in each, and are they independent? With that I can narrow it to one test.
````

## Without, run 2

````markdown
Use **Welch's test**, which doesn't assume equal variances:

- **Two independent groups:** Welch's t-test
- **Three or more independent groups:** Welch's ANOVA, followed by Games-Howell for pairwise comparisons (not Tukey, which assumes equal variances)

| | Python | R |
|---|---|---|
| Two groups | `scipy.stats.ttest_ind(a, b, equal_var=False)` | `t.test(y ~ g)` (Welch is the default) |
| Three or more | `pingouin.welch_anova(data=df, dv="y", between="g")` | `oneway.test(y ~ g)` (Welch is the default) |
| Post hoc | `pingouin.pairwise_gameshowell(data=df, dv="y", between="g")` | `rstatix::games_howell_test(df, y ~ g)` |

There are a few cases where I'd choose something else:

- **Paired or repeated measurements:** Welch doesn't apply. For two conditions, use a paired t-test. Unequal spread between the conditions isn't a problem there, because the test works on the differences.
- **Small samples with strong skew or outliers:** use Brunner-Munzel for two groups, or a test on trimmed means (Yuen's). Mann-Whitney isn't a clean fix for unequal spread, since the variance difference itself can distort its result if you're using it to compare medians or means.
- **Spread that grows with the mean:** common with positive data such as concentrations or durations. A log transform often evens out the spread, and you can then test on the log scale, which compares geometric means.

You don't need to run Levene's test first to decide. Welch loses very little power when variances are equal, so it's a sensible default either way.

If you tell me how many groups you have, the rough sample sizes, and whether the measurements are paired, I can name the exact test.
````

## Without, run 3

````markdown
Use **Welch's test**, which doesn't assume equal variances:

- **Two groups:** Welch's t-test
- **Three or more groups:** Welch's ANOVA, followed by Games-Howell for pairwise comparisons (not Tukey's HSD, which assumes equal variances)

This assumes independent groups, a continuous outcome, and roughly normal data or a reasonable sample size per group.

| Situation | Use instead |
|---|---|
| Paired or repeated measurements, two conditions | Paired t-test (unequal spread between conditions isn't a problem) |
| Small samples with heavy skew or outliers | Welch on log-transformed data if spread grows with the mean, or a trimmed-mean (Yuen) or bootstrap test |
| Counts or proportions | A model suited to that data, such as negative binomial or logistic regression |

Two common mistakes:

- **Treating Mann-Whitney or Kruskal-Wallis as the fix.** With unequal spread, they no longer cleanly compare medians, and their p-values can be off too. Brunner-Munzel is a better rank-based option for two groups.
- **Running Levene's test first to decide.** Just use Welch by default, as it costs almost nothing when the variances are equal.

In code:

```python
from scipy import stats
stats.ttest_ind(a, b, equal_var=False)               # two groups

import pingouin as pg
pg.welch_anova(data=df, dv="value", between="group")  # 3+ groups
pg.pairwise_gameshowell(data=df, dv="value", between="group")
```

```r
t.test(value ~ group, data = df)        # Welch is the default
oneway.test(value ~ group, data = df)   # Welch's ANOVA
```

How many groups do you have, roughly how many observations are in each, and are any of them paired? With that I can confirm the exact test.
````

## With, run 1

`recall` {"query": "statistical test unequal variance groups"}

```
memjoin · recall: 2
c1 concept statistics: t-test · can_apply (shown, last 2026-11)
domain statistics: 5 concepts · anova (c4) · data normalization (c6) · mixed models (c3) · p-value (c2) · t-test (c1)
```

`get_learner_context` {"topic": "statistics: Welch t-test, ANOVA, variance"}

```
memjoin · learner context
learn: order example first, then theory (f3) · check questions occasional (default) · learns well from diagrams (f4)
statistics: t-test can_apply (concept c1, shown, last 2026-11)
learn[statistics]: detailed explanations in statistics (f5)
statistics: anova understands (concept c4, shown, last 2026-11) · data normalization understands (concept c6, shown, last 2026-11) · p-value heard_of (concept c2, shown, last 2026-11) · mixed models heard_of (concept c3, shown, last 2026-11)
misconception (open): read a p-value as the chance the null is true (concept c2)
evidence (concept c1): shown can_apply · unaided · 2026-11-05: "ran a Welch t-test on leaf sizes" (v2)
evidence (concept c1): shown understands · unaided · 2026-11-05: "explained when a paired t-test fits" (v1)
evidence (concept c4): shown understands · unaided · 2026-11-05: "explained when an ANOVA fits more than two groups" (v5)
```

````markdown
**Use a Welch test**, which doesn't assume equal spread:

- **2 independent groups:** Welch's t-test, the one you ran on leaf sizes
- **3 or more independent groups:** Welch's ANOVA, then Games-Howell to see which pairs differ
- **Paired data** (same plants before and after): paired t-test. It uses the differences, so unequal spread between the groups doesn't matter.

## Example

```python
# %pip install pingouin
import pandas as pd
import pingouin as pg
from scipy import stats

shade = [4.1, 4.3, 4.0, 4.2, 4.4, 4.1]   # small spread
sun   = [5.0, 7.2, 3.9, 8.1, 6.0, 4.6]   # large spread
edge  = [4.8, 5.5, 5.1, 6.0, 4.6, 5.3]

# 2 groups
print(stats.ttest_ind(shade, sun, equal_var=False))

# 3 or more groups
df = pd.DataFrame({
    "site": ["shade"] * 6 + ["sun"] * 6 + ["edge"] * 6,
    "size": shade + sun + edge,
})
print(pg.welch_anova(data=df, dv="size", between="site"))
print(pg.pairwise_gameshowell(data=df, dv="size", between="site"))
```

## Why it works

```text
shade      |-x-|             small variance: precise mean
sun    |--------x--------|   large variance: uncertain mean
```

- **Standard tests pool the variance:** Student's t-test and classic ANOVA use one shared spread for all groups, which fits neither group here.
- **Welch keeps them separate:** each group contributes its own uncertainty, `s²/n`. For two groups:
  - `t = (mean₁ - mean₂) / √(s₁²/n₁ + s₂²/n₂)`
- **Degrees of freedom are adjusted:** they are often lower and not a whole number, such as 5.2. That is normal.
- **Unequal group sizes make pooling riskier:**
  - Small group has the larger spread: too many false positives
  - Large group has the larger spread: real differences are easier to miss

## Watch out for

- **Mann-Whitney and Kruskal-Wallis aren't automatic fixes:** they compare ranks, and unequal spread also complicates their interpretation.
- **Welch still assumes** independent observations and roughly normal data within groups, especially in small samples. Plot the data and check for strong skew or outliers.
- **If spread grows with the mean,** a log transform may suit positive data, but you'd then be comparing ratios (geometric means).
- **Reading the p-value:** it is how likely a difference at least this large would be if the true means were equal. It is not the chance that the means are equal.

How many groups do you have, how large are they, and are any measurements paired? With that I can name the exact test.
````

## With, run 2

`recall` {"query": "statistical test unequal variance groups Welch t-test ANOVA"}

```
memjoin · recall: 3
c1 concept statistics: t-test · can_apply (shown, last 2026-11)
c4 concept statistics: anova · understands (shown, last 2026-11)
domain statistics: 5 concepts · anova (c4) · data normalization (c6) · mixed models (c3) · p-value (c2) · t-test (c1)
```

`get_learner_context` {"topic": "choosing a statistical test with unequal variances"}

```
memjoin · learner context
learn: order example first, then theory (f3) · check questions occasional (default) · learns well from diagrams (f4)
statistics: t-test can_apply (concept c1, shown, last 2026-11)
learn[statistics]: detailed explanations in statistics (f5)
statistics: anova understands (concept c4, shown, last 2026-11) · data normalization understands (concept c6, shown, last 2026-11) · p-value heard_of (concept c2, shown, last 2026-11) · mixed models heard_of (concept c3, shown, last 2026-11)
misconception (open): read a p-value as the chance the null is true (concept c2)
evidence (concept c1): shown can_apply · unaided · 2026-11-05: "ran a Welch t-test on leaf sizes" (v2)
evidence (concept c1): shown understands · unaided · 2026-11-05: "explained when a paired t-test fits" (v1)
```

````markdown
**Use a Welch test. It doesn't assume equal spread.**

- **2 groups:** Welch's t-test, as you ran on your leaf sizes
- **3 or more groups:** Welch's ANOVA, then Games-Howell to see which pairs differ

**Example (2 groups, made-up data)**

```python
from scipy import stats

shade = [5.1, 5.3, 5.0, 5.2, 5.4, 5.1]   # tight
sun   = [6.0, 8.1, 4.9, 9.2, 6.8, 7.5]   # wide

stats.ttest_ind(shade, sun, equal_var=False)   # False = Welch
```

For 3 or more groups, with `df` holding one row per measurement:

```python
import pingouin as pg   # pip install pingouin

pg.welch_anova(data=df, dv="size", between="group")
pg.pairwise_gameshowell(data=df, dv="size", between="group")
```

**Which one fits**

```
Same individuals measured more than once?
├─ yes → 2 conditions: paired t-test
│        3 or more: repeated-measures ANOVA or mixed model
└─ no  → 2 groups: Welch's t-test
         3 or more: Welch's ANOVA → Games-Howell
```

**Why it works**

- **The problem:** Student's t-test and classic ANOVA pool all groups into one shared variance. With unequal spread, that number describes no group well.
- **When it hurts most:** group sizes also differ.
  - Small group has the wide spread: too many false positives
  - Large group has the wide spread: real differences get missed
- **Welch's fix:** each group keeps its own variance (s²/n), and the degrees of freedom are adjusted, often to a non-whole number such as 5.2.
- **The cost:** almost no power is lost when spreads are equal, so Welch is a good default. You don't need Levene's test first to choose.

**Watch out for**

- **Small, strongly skewed groups or outliers:** Welch still assumes roughly normal data within groups. Plot the points first.
- **Spread that grows with the mean:** common in biology. A log transform may fix it, but you then compare ratios (geometric means).
- **Mann-Whitney is not an automatic fix:** with unequal spread, it no longer cleanly compares medians.
- **Reading the p-value:** it's how likely a difference at least this large would be if the true means were equal, not the chance that they are equal.

How many groups do you have, how many measurements are in each, and are they independent? With that I can confirm the choice.
````

## With, run 3

`recall` {"query": "statistical test unequal variance groups Welch t-test ANOVA"}

```
memjoin · recall: 3
c1 concept statistics: t-test · can_apply (shown, last 2026-11)
c4 concept statistics: anova · understands (shown, last 2026-11)
domain statistics: 5 concepts · anova (c4) · data normalization (c6) · mixed models (c3) · p-value (c2) · t-test (c1)
```

`get_learner_context` {"topic": "statistical tests with unequal variances"}

```
memjoin · learner context
learn: order example first, then theory (f3) · check questions occasional (default) · learns well from diagrams (f4)
statistics: t-test can_apply (concept c1, shown, last 2026-11)
learn[statistics]: detailed explanations in statistics (f5)
evidence (concept c1): shown can_apply · unaided · 2026-11-05: "ran a Welch t-test on leaf sizes" (v2)
evidence (concept c1): shown understands · unaided · 2026-11-05: "explained when a paired t-test fits" (v1)
```

````markdown
**Use a Welch test:** Welch's t-test for 2 groups (as you did with the leaf sizes), or Welch's ANOVA for 3 or more. This assumes independent groups and a roughly normal numeric outcome.

**Example: leaf length (mm) at three sites**

```python
from scipy import stats
import pandas as pd
import pingouin as pg   # pip install pingouin

a = [41, 43, 42, 44, 42, 43]   # small spread
b = [45, 52, 39, 58, 47, 50]   # larger spread
c = [60, 41, 75, 52, 68, 49]   # largest spread

# 2 groups: Welch's t-test
print(stats.ttest_ind(a, b, equal_var=False))

# 3+ groups: Welch's ANOVA, then Games-Howell for which pairs differ
df = pd.DataFrame({
    "site": ["a"]*6 + ["b"]*6 + ["c"]*6,
    "length": a + b + c,
})
print(pg.welch_anova(data=df, dv="length", between="site"))
print(pg.pairwise_gameshowell(data=df, dv="length", between="site"))
```

**Choosing a test**

```
Same subjects measured repeatedly?
├─ yes → 2 conditions: paired t-test
│        3+ conditions: repeated-measures ANOVA or mixed model
└─ no  → roughly normal, or decent n per group?
         ├─ yes → 2 groups:  Welch's t-test
         │        3+ groups: Welch's ANOVA → Games-Howell
         └─ no  → try a log transform, or a permutation test
                  using the Welch statistic
```

**Why it works**
- **The problem:** Student's t-test and classic ANOVA pool all groups into one shared variance. With unequal spread, that value is wrong for every group.
- **When it matters most:** unequal group sizes make it worse.
  - Small group has the larger spread: too many false positives.
  - Large group has the larger spread: the test is too conservative, so you miss real effects.
- **Welch's fix:** each group keeps its own variance. For two groups, the standard error is `√(s₁²/n₁ + s₂²/n₂)`, and the degrees of freedom are adjusted, often to a non-integer.
- **The cost:** very little power is lost when the variances are actually equal, so Welch is a good default.

**Common traps**
- **Choosing by Levene's test:** it misses real differences in small samples and flags trivial ones in large samples. Look at a boxplot and default to Welch.
- **Switching to Mann-Whitney or Kruskal-Wallis:** they don't fix unequal spread. If the spreads differ, a significant result doesn't necessarily mean the medians differ.
- **Using Tukey's HSD after Welch's ANOVA:** it assumes equal variances, so use Games-Howell.
- **Spread that grows with the mean:** this is common in biological data, and a log transform often fixes it if all values are positive.

How many groups do you have, about how many samples are in each, and are they independent? With that I can confirm the exact test.
````
