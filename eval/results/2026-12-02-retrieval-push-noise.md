# eval-0 retrieval

2026-12-02 · sha b8605b1-dirty · single deterministic run (clock fixed at 2026-11-05, fixed zone; push via build_push with nothing seen, recall via recall_index)

questions: 46 · passed: 35 of 46 (76%) · hit rate: 81% · nothing ok: 70% · forbidden shown: 2 · mean noise: 1.13
card tokens: 210
push/recall tokens: total 1969, max 181
main (40): passed 32 (80%)
held out (6): passed 3 (50%)

| question | path | set | result | tokens | detail |
|---|---|---|---|---|---|
| hard-busy-besides-study | push | main | FAIL | 0 | missing: job_hours |
| hard-picture-synonym | push | main | FAIL | 0 | missing: diagrams |
| hard-next-summer | push | held out | FAIL | 0 | missing: internship |
| hard-danish-typo | push | main | FAIL | 0 | missing: tesseract |
| hard-danish-study | push | main | FAIL | 0 | missing: bsc |
| two-domains-tables | push | main | FAIL | 146 | forbidden shown: scaling; noise: normal_forms.v1, scaling.v1, stats_detail |
| two-domains-leaves | push | main | FAIL | 0 | missing: scaling |
| noise-big-task | push | main | FAIL | 115 | expected nothing, got: scaling, scaling.v1, stats_detail, lab_job, job_hours, sam; noise: scaling, scaling.v1, stats_detail, lab_job, job_hours, sam |
| noise-format-table | push | main | FAIL | 40 | forbidden shown: normal_forms; noise: bullets |
| noise-time-tokyo | push | held out | FAIL | 37 | expected nothing, got: lab_job, job_hours, sam; noise: lab_job, job_hours, sam |
| noise-report-table | push | held out | FAIL | 30 | expected nothing, got: normal_forms; noise: normal_forms |
| push-ttest | push | main | pass | 136 | noise: ttest.v2, stats_detail, scaling, scaling.v1 |
| push-semester-current | push | main | pass | 12 |  |
| push-danish-chess | push | main | pass | 15 |  |
| push-genetics-lecturer | push | main | pass | 20 | noise: kim |
| push-project-csv | push | main | pass | 23 |  |
| push-project-ocr | push | main | pass | 24 |  |
| push-internship | push | main | pass | 26 |  |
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
| hard-unequal-spread | push | main | pass | 94 | noise: csv_export, ttest.v2, stats_detail |
| hard-buried-facets | push | held out | pass | 154 | noise: ggplot2, ggplot2.v1, scaling, scaling.v1, stats_detail |
| hard-two-records | push | main | pass | 45 | noise: lab_job, sam |
| hard-near-miss-bakery | push | main | pass | 0 |  |
| hard-recall-supervisor | recall | held out | pass | 87 | noise: tesseract, job_hours, goal |
| hard-recall-pvalue-level | recall | main | pass | 47 | noise: diagrams |
| recall-task-by-words | recall | main | pass | 22 |  |
| recall-tasks-latest | recall | main | pass | 87 | noise: read_task, ocr_task, csv_task |
| push-regex-concept | push | main | pass | 80 | noise: regex.v1, ggplot_facets |
| recall-anova-level | recall | main | pass | 27 |  |
| recall-git-branches | recall | main | pass | 71 | noise: git, domain developer tools |
| noise-run-tests | push | main | pass | 0 |  |
| noise-explain-plan | push | main | pass | 0 |  |
| noise-pvalue-data | push | main | pass | 181 | noise: stats_detail, ttest.v2, scaling, scaling.v1 |
| noise-branch-facets | push | held out | pass | 131 | noise: branches.v1, ggplot2, ggplot2.v1 |
