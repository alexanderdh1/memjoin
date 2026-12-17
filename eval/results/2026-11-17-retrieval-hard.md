# eval-0 retrieval

2026-11-17 · sha c80ab52 · single deterministic run (clock fixed at 2026-11-05, fixed zone; push via build_push with nothing seen, recall via recall_index)

questions: 36 · passed: 31 of 36 (86%) · hit rate: 82% · nothing ok: 100% · forbidden shown: 0 · mean noise: 1.17
card tokens: 210
push/recall tokens: total 1446, max 174
main (33): passed 29 (88%)
held out (3): passed 2 (67%)

| question | path | set | result | tokens | detail |
|---|---|---|---|---|---|
| hard-busy-besides-study | push | main | FAIL | 0 | missing: job_hours |
| hard-picture-synonym | push | main | FAIL | 0 | missing: diagrams |
| hard-next-summer | push | held out | FAIL | 0 | missing: internship |
| hard-danish-typo | push | main | FAIL | 0 | missing: tesseract |
| hard-danish-study | push | main | FAIL | 0 | missing: bsc |
| push-ttest | push | main | pass | 157 | noise: ttest.v2, stats_detail, anova, pvalue, mixed |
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
| hard-unequal-spread | push | main | pass | 174 | noise: ttest.v2, stats_detail, anova, pvalue, mixed, csv_export |
| hard-buried-facets | push | held out | pass | 110 | noise: ggplot2, ggplot2.v1, plot, csv_export, job_hours |
| hard-two-records | push | main | pass | 101 | noise: lab_job, sam, herbarium, tesseract, goal, stats_detail |
| hard-near-miss-bakery | push | main | pass | 0 |  |
| hard-recall-supervisor | recall | held out | pass | 87 | noise: tesseract, job_hours, goal |
| hard-recall-pvalue-level | recall | main | pass | 47 | noise: diagrams |
| recall-task-by-words | recall | main | pass | 22 |  |
| recall-tasks-latest | recall | main | pass | 87 | noise: read_task, ocr_task, csv_task |
| push-regex-concept | push | main | pass | 80 | noise: regex.v1, ggplot_facets |
| recall-anova-level | recall | main | pass | 27 |  |
| recall-git-branches | recall | main | pass | 71 | noise: git, domain developer tools |
