# eval-0 retrieval

2026-11-05 · sha b7e9fe9 · single deterministic run (fixed clock and zone; push via build_push with nothing seen, recall via recall_index)

questions: 20 · passed: 20 · hit rate: 100% · nothing ok: 100% · forbidden shown: 0 · mean noise: 0.60
card tokens: 210
push/recall tokens: total 605, max 122

| question | path | result | tokens | detail |
|---|---|---|---|---|
| push-ttest | push | pass | 122 | noise: ttest.v2, stats_detail, pvalue |
| push-semester-current | push | pass | 12 |  |
| push-danish-chess | push | pass | 15 |  |
| push-genetics-lecturer | push | pass | 20 | noise: kim |
| push-project-csv | push | pass | 23 |  |
| push-project-ocr | push | pass | 24 |  |
| push-internship | push | pass | 70 | noise: herbarium, tesseract, stats_detail |
| push-sensitive-knee | push | pass | 0 |  |
| push-ended-bakery | push | pass | 0 |  |
| push-unconfirmed-hunch | push | pass | 0 |  |
| nothing-weather | push | pass | 0 |  |
| nothing-stopwords | push | pass | 0 |  |
| nothing-recipe | push | pass | 0 |  |
| nothing-translate | push | pass | 0 |  |
| recall-bakery-past | recall | pass | 72 | noise: early_shift, lab_job, job_hours |
| recall-at-past-date | recall | pass | 39 | noise: early_shift |
| recall-pvalue-concept | recall | pass | 34 |  |
| recall-ids-only | recall | pass | 112 |  |
| recall-people-scope | recall | pass | 20 |  |
| recall-truncated | recall | pass | 42 | noise: ggplot_facets; truncated |
