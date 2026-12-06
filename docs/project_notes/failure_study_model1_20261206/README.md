# Failure study: Model 1 (2026-12-06)

Produced by `src/evaluation/failure_study.py` from the saved test ranks of the three Model 1 runs
(`distilled_text_e5`, seeds 42, 43 and 44; nothing retrained or rescored). The rank files are the same
ones used for the committed significance table (`model1_final_20261202/significance_committed/`,
SHA-256 checked for every seed). See `failure_study.md` for the tables and `failure_study.json` for all
values, thresholds and input hashes.

The categories and their order are the ones fixed on Model 0 (`failure_study_model0_20261126/`),
applied unchanged, with the same sample size (100) and seed (2026).

| | Model 0 | Model 1 |
|---|---|---|
| Failures (true item outside the top 10 in every seed) | 51,005 | 50,597 |
| Hits in every seed | 2,455 | 3,508 |
| Share of all failures: new brand | 46.8% | 47.7% |
| Share of all failures: unpopular target | 39.6% | 39.7% |
| Share of all failures: category switch | 4.8% | 4.7% |
| Share of all failures: near miss | 3.9% | 3.9% |
| Share of all failures: other | 3.5% | 2.8% |
| Share of all failures: long gap | 1.4% | 1.2% |

Model 1 has 1,053 more users who are hits in every seed, but the make-up of the remaining failures is
almost the same as for Model 0: new brands and unpopular target items still account for most of them.
The sample counts differ more between the two models than the shares over all failures, because each
sample is a different random draw of 100.

The case file `cases_for_review.csv` (titles and recent histories of the 100 sampled users, with
columns for a manual check) is kept in the shared Drive, not in Git.
