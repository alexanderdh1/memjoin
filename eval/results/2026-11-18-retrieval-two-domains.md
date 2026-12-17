# eval-0 retrieval

2026-11-18 · sha 287f58a-dirty · single deterministic run (clock fixed at 2026-11-05, fixed zone; push via build_push with nothing seen, recall via recall_index)

questions: 38 · passed: 31 of 38 (82%) · hit rate: 80% · nothing ok: 100% · forbidden shown: 1 · mean noise: 1.47
card tokens: 210
push/recall tokens: total 1882, max 278
main (35): passed 29 (83%)
held out (3): passed 2 (67%)

| question | path | set | result | tokens | detail |
|---|---|---|---|---|---|
| hard-busy-besides-study | push | main | FAIL | 0 | missing: job_hours |
| hard-picture-synonym | push | main | FAIL | 0 | missing: diagrams |
| hard-next-summer | push | held out | FAIL | 0 | missing: internship |
| hard-danish-typo | push | main | FAIL | 0 | missing: tesseract |
| hard-danish-study | push | main | FAIL | 0 | missing: bsc |
| two-domains-tables | push | main | FAIL | 155 | forbidden shown: scaling; noise: normal_forms.v1, scaling.v1, stats_detail, bullets |
| two-domains-leaves | push | main | FAIL | 0 | missing: scaling |
| push-ttest | push | main | pass | 278 | noise: ttest.v2, stats_detail, normal_forms, scaling, scaling.v1, normal_forms.v1, anova, pvalue, mixed |
| push-semester-current | push | main | pass | 12 |  |
| push-danish-chess | push | main | pass | 15 |  |
| push-genetics-lecturer | push | main | pass | 20 | noise: kim |
| push-project-csv | push | main | pass | 23 |  |
| push-project-ocr | push | main | pass | 24 |  |
| push-internship | push | main | pass | 70 | noise: herbarium, tesseract, stats_detail |
| push-sensitive-knee | push | main | pass | 0 |  |
| push-ended-bakery | push | main | pass | 0 |  |
| push-unconfirmed-hunch | push | main | pass | 0 |  |
| nothing-weather | push | main | pass | 0 |  |
| nothing-stopwords | push | main | pass | 0 |  |
| nothing-recipe | push | main | pass | 0 |  |
| nothing-translate | push | main | pass | 0 |  |
| recall-bakery-past | recall | main | pass | 72 | noise: early_shift, lab_job, job_hours |
| recall-at-past-date | recall | main | pass | 39 | noise: early_shift |
| recall-pvalue-concept | recall | main | pass | 34 |  |
| recall-ids-only | recall | main | pass | 112 |  |
| recall-people-scope | recall | main | pass | 20 |  |
| recall-truncated | recall | main | pass | 42 | noise: ggplot_facets; truncated |
| hard-unequal-spread | push | main | pass | 195 | noise: ttest.v2, stats_detail, anova, scaling, pvalue, mixed, csv_export |
| hard-buried-facets | push | held out | pass | 249 | noise: ggplot2, ggplot2.v1, normal_forms, scaling, scaling.v1, stats_detail, normal_forms.v1, plot, csv_export, job_hours |
| hard-two-records | push | main | pass | 101 | noise: lab_job, sam, herbarium, tesseract, goal, stats_detail |
| hard-near-miss-bakery | push | main | pass | 0 |  |
| hard-recall-supervisor | recall | held out | pass | 87 | noise: tesseract, job_hours, goal |
| hard-recall-pvalue-level | recall | main | pass | 47 | noise: diagrams |
| recall-task-by-words | recall | main | pass | 22 |  |
| recall-tasks-latest | recall | main | pass | 87 | noise: read_task, ocr_task, csv_task |
| push-regex-concept | push | main | pass | 80 | noise: regex.v1, ggplot_facets |
| recall-anova-level | recall | main | pass | 27 |  |
| recall-git-branches | recall | main | pass | 71 | noise: git, domain developer tools |

## Reading (2026-11-18, the two-domain questions)

1. **The finding is real.** "normalize my tables to third normal form" brings the right concept (`database normalization`, databases) and also the other domain's (`data normalization`, statistics, `understands`). The push line starts with its domain (`statistics: data normalization understands`), so Claude can tell the two apart, but the wrong level is in the context.
2. **The other direction misses.** "normalize the leaf measurements before the PCA" brings nothing: `normalize` doesn't reach `normalization` past the threshold, the known word-form limit of word search (as the `hard-*` misses).
3. **Nothing else moved.** The 36 earlier questions score as on 2026-11-17 (the same 5 misses); the seed gained one domain and two concepts.
