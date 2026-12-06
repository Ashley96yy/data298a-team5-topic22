# Evaluation metrics commitment (Workbook 2, section 4.4)

This file records Table 4.4.1 of Workbook 2 section 4.4 in the repository, so that the metrics have a dated, reviewable record
in Git. The metrics are committed before any Model 1 result exists and are not revised after results are seen; any later change is
listed in the amendment log at the end.

How to read the dates: **Committed on** is the date given in Workbook 1 or Workbook 2 for that row. **Evidence in Git** is what the
repository can show: rows marked `eval_protocol.json` are defined in `docs/data_run/records/eval_protocol.json` (frozen with the
dataset, manifest created 2026-10-18 UTC, in the repository since commit `ddc1662`, 2026-11-06; the Model 0 full grid ran on 2026-11-07).
Every row is also recorded by the commit that adds this file.

| Metric | Why this metric | Benchmark or split it is measured on | Committed on | Evidence in Git |
|---|---|---|---|---|
| NDCG@10 (primary, also the model selection metric) | Named on the topic slide. Rewards placing the true item near the top of the list, not only inside it. | Full-catalog test split, all 56,017 users. Validation split for selection only. | October 7, 2026 (Workbook 1) | `eval_protocol.json` (selection metric) and this file |
| Recall@10 (equal to HitRate@10, since each user has one true item) | Named on the topic slide. Shows how often the true item appears in a 10-item list. | Full-catalog test split | October 7, 2026 (Workbook 1) | `eval_protocol.json` and this file |
| NDCG@5, NDCG@20, Recall@5, Recall@20, MRR | Check that conclusions hold for shorter and longer lists. MRR uses the full ranking, not only the top K. | Full-catalog test split | October 18, 2026 (eval/eval_protocol.json) | `eval_protocol.json` |
| Coverage@10, Coverage@20, category diversity@10 | Detect a model that looks accurate only because it recommends the same popular items to everyone. | Full-catalog test split, top-K lists | October 18, 2026 (eval/eval_protocol.json) | `eval_protocol.json` |
| NDCG@10, Recall@10 and MRR by user group and item group | Users with short histories and unpopular items are where privacy constraints are expected to hurt most. | Test split by user history length (short, medium, long) and by popularity of the true item (head, mid, tail) | October 7, 2026 (Workbook 1), groups fixed October 18, 2026 | Groups in the frozen dataset (`groups/`, checksums in `manifest.json`) and this file |
| Cold-start Recall@10, NDCG@10, MRR, median rank and mean relative rank | Named on the topic slide. Tests products the model has never seen, compared with the control group, popularity and random ranking. | 1,142 new-product test cases in the cold-start version of the data. The other 54,875 users as the control group. | November 6, 2026 | Cold-start variant in `records/cold_start_info.json` (commit `ddc1662`) and this file |
| Training loss and validation metrics per epoch | Learning curves show whether training converged, overfitted or diverged. | Training and validation splits, every epoch of every run | November 6, 2026 | This file |
| Mean and sample standard deviation over seeds | A single run can be lucky. The spread shows whether a difference between models is larger than run-to-run noise. | Seeds 42, 43 and 44 for each final configuration | October 18, 2026 (eval/eval_protocol.json) | `eval_protocol.json` |
| NDCG@10 and Recall@10 at each privacy budget epsilon | Named on the topic slide. Measures how much accuracy a formal privacy guarantee costs. | Full-catalog test split, Model 4 at epsilon = 0.5, 1, 2, 5 and 10 | October 7, 2026 (Workbook 1) | This file |
| Membership-inference attack AUC (primary attack metric) | Named on the topic slide. Measures how much each model leaks about the data it was trained on. Membership is what differential privacy and federated training are designed to protect. | Interactions used in training against held-out interactions, every model | October 7, 2026 (Workbook 1) | This file |
| Model size, peak memory, time per recommendation on one CPU thread | On-device compute cost from the topic slide. Targets: at most 5 MB, under 100 ms per recommendation, and at most 10% lower NDCG@10 than Model 1. The 10 MB and 25 MB budgets are size ablations, not targets. | Model 3 on the test split | October 7, 2026 (Workbook 1) | This file |
| Data sent per training round and in total | Communication cost from the topic slide. Federated training sends model updates instead of user data. | Model 2 federated training | November 6, 2026 | This file |
| Failure taxonomy: count and share of failures per category | Shows why a model fails, not only how often, and points to fixes. | At least 50 test cases ranked outside the top 10, per final model | November 6, 2026 | This file |
| Training compute (GPU-hours) and recommendation latency | Every benchmark result states its compute. Latency is what a user of the prototype would experience. | Each final run. Latency at the prototype's serving configuration. | November 6, 2026 | This file |
| NDCG@10 and Recall@10 with 100 sampled negatives (secondary) | Comparison with published papers that report sampled metrics. Never used to choose a model. | Test split, fixed negatives in eval/neg_test.npy | October 18, 2026 (eval/eval_protocol.json) | `eval_protocol.json` (sampled negatives in `neg_test.npy`, checksum in `manifest.json`) |
| Paired significance test on per-user NDCG@10, with a 95% confidence interval for the difference | A difference in mean NDCG@10 can come from a few users. A paired test on the same users shows whether it is larger than chance. Most users score 0 under both models, so a two-sided paired randomization (sign-flip) test on the mean per-user difference is used instead of the Wilcoxon signed-rank test, which drops tied pairs. 10,000 permutations, plus a paired bootstrap 95% interval (10,000 resamples of users), random seed 2026. Holm correction across the comparisons in one results table, significance level 0.05. Recall@10 and MRR differences are reported with the same interval but are not used for decisions. | Full-catalog test split, all 56,017 users. For a model trained with seeds 42, 43 and 44, each user's NDCG@10 is the mean over the three seeds. Comparisons: Model 1 against Model 0, and Model 0 and Model 1 each against popularity, Markov and item-kNN. Cold-start: Model 1 against Model 0 on the 1,142 cold test cases, using each case's relative rank. | November 22, 2026 | This file (amendment of 2026-11-22) |
| Retrieval Recall@10 and Recall@50 (RAG step of the multi-agent prototype) | Requested by the professor at Checkpoint 3. Measures whether the retrieval step finds the true next item before any LLM step runs, so retrieval errors are separated from generation errors. | Item-text index built from training data only. Retrieval settings chosen on the validation split, test split reported once. Prototype checks (valid product IDs, no already-seen items, rate of "no suitable match" answers, manual grounding check) on a fixed set of 50 test requests drawn with seed 2026. | November 22, 2026 | This file (amendment of 2026-11-22) |
| G-Eval scores (1 to 5) for faithfulness, relevance, coherence and fluency | Requested by the professor at Checkpoint 3. Ranking metrics cannot judge generated text. G-Eval (Liu et al., EMNLP 2023) uses a judge LLM with fixed evaluation steps and takes the probability-weighted mean of the score tokens, or the mean of 20 samples if token probabilities are unavailable. The judge is from a different model family than the generator, and the judge model, its revision and the prompts are committed to the repository before the first output is scored. Used for language quality only, never to choose a ranking model. | Explanations from the 50 fixed prototype requests, and the LLM profiles of 50 users drawn with seed 2026. Two team members score the same outputs independently. The Spearman correlation between G-Eval and the mean human score, and the agreement between the two people, are reported for each criterion. A criterion whose G-Eval scores do not correlate positively with the human scores (Spearman rho at most 0 or p at least 0.05) is reported as unreliable. | November 22, 2026 | This file (amendment of 2026-11-22) |

Optional additional metric for 298B, only if the team decides to include it: attribute-inference accuracy of the LLM attacker against chance,
with attributes defined from data that exists (categories, brands, price tier, held-out purchases). It does not replace the membership-inference AUC.

## Amendment log
- 2026-11-07: aligned with Table 4.4.1 after review by Sneha (PR #13), before this file was merged. Changes against the first version: membership-inference AUC is the
  primary attack metric (attribute inference moved to an optional addition); Model 3 targets are at most 5 MB, under 100 ms per recommendation and at most 10% lower NDCG@10
  than Model 1, with 10 MB and 25 MB as size ablations; added the cold-start, failure-taxonomy, GPU-hours, communication, learning-curve, group and sampled-negative rows.
- 2026-11-22: added three rows (Sneha) before any Model 1 test-split result exists: the paired significance test on per-user NDCG@10 with its comparisons and
  correction, retrieval Recall@10 and Recall@50 with the prototype checks for the RAG step, and G-Eval for generated text with its human agreement check. RAG and
  G-Eval were requested by the professor at Checkpoint 3. No existing row was changed.
- 2026-11-28: G-Eval scoring method fixed before any real output is scored. The judge returns the four scores as one structured
  JSON object and does not extract token probabilities, so the committed alternative is used: the mean of 20 samples per case
  (temperature 0.7, top_p 1.0, seed 2026 plus the case position), with the judge, revision and rubric pinned in `configs/judge/`
  (PR #22, profile relevance wording added in PR #33). The 50 prototype requests, the 50 profile users and a separate 30-user
  pilot set are frozen in `docs/judge/frozen_selection_20261128/selection.json`. No metric was added or removed.
- 2026-12-02 (post-hoc, written after the Model 1 test results were seen; Ruchika): no existing row was changed, and the seven committed comparisons stand as run
  (`docs/project_notes/model1_final_20261202/significance_committed/` (in PR #41), all significant after Holm). Two additions. (1) Which arm is "Model 1" in the committed comparisons: distillation plus item text, e5
  profiles, alpha 0.8, E1 = 7, seeds 42, 43 and 44. It was chosen on validation NDCG@10 (mean 0.05505, against 0.05477 for distillation alone) but this choice was not
  recorded in Git before the test split was scored; it also has the highest test NDCG@10 of the arms. (2) Four exploratory comparisons, labelled post-hoc because they were
  decided after the test tables of all five arms (distilled e5, distilled MiniLM, distilled plus item text, centroid control, shuffled control) were seen: Model 1 against
  distillation alone; distillation alone against the centroid control; distillation alone against the shuffled control; Model 1 against the centroid control. They use the
  same test, intervals, seeds and per-user seed averaging as the committed row, with Holm correction over these four only, separate from the committed seven. Findings
  from them are reported as post-hoc, never as confirmatory.
- 2026-12-02 (post-hoc sensitivity analysis, scope declared before it is run; Ruchika): agreed with the team after the committed table was seen. The official Model 0 ran on a
  Colab GPU and all Model 1 runs on a MacBook. Model 0 is retrained on that MacBook (MPS) with the frozen data, `configs/config.json`, grid index 7, Adam, seeds 42, 43 and 44
  and the frozen evaluation protocol; the device and software versions are recorded in each run's metadata. Test is scored once per seed, and the paired test of Model 1 against
  this Mac Model 0 is reported as a robustness row next to the committed table. The committed table, the official Model 0 and the existing Model 1 results are not replaced. A repeat
  of the headline Model 1 arm on Colab is not planned. It would be run only if this check shows a meaningful discrepancy, defined now as: the Mac Model 0 mean test NDCG@10
  differs from the official 0.0381 by more than 0.001, or Model 1 against the Mac Model 0 is no longer significant. Such a run would be declared in its own entry first.
- 2026-12-04 (post-hoc, declared before it is run; Sneha, agreed with Ruchika in the team chat): a second set of two exploratory comparisons, decided after the
  test tables of the UMAP arm (`docs/project_notes/model1_umap_20261203/`) and the item-text-only arm (`docs/project_notes/model1_item_text_only_20261204/`) were seen:
  Model 1 with UMAP-reduced profile targets against Model 1 (PCA targets, the arm named "Model 1" above); and item-text-only SASRec against the official Model 0.
  They use the same test, intervals, seeds and per-user seed averaging as the committed row, with Holm correction over these two only, separate from the committed
  seven and from the four comparisons of the 2026-12-02 entry. Findings from them are reported as post-hoc, never as confirmatory. If they are not run before the
  report is frozen, both differences are reported as untested.
- 2026-12-06 (scope for the 298A submission; Sneha): no metric is removed and no result is changed. The team plan places G-Eval and
  retrieval evaluation in 298B, and its Dec 3 cut line made the multi-agent prototype a design only, so these rows have no 298A result:
  retrieval Recall@10 and Recall@50 with the checks on the 50 fixed requests (row added 2026-11-22), and G-Eval with its human
  agreement check (row added 2026-11-22). They move to 298B unchanged. The frozen selection
  (`docs/judge/frozen_selection_20261128/`), the pinned judge and the human agreement tool (`src/evaluation/judge/`) are kept for
  those runs. The failure taxonomy now exists for both final models (`docs/project_notes/failure_study_model0_20261126/` and
  `failure_study_model1_20261206/`).
- 2026-12-06 (Model 1 cold-start method, declared before any cold-start Model 1 run is trained; Sneha): the cold-start row and the
  cold-start part of the significance row are run for Model 1 as follows. Model 1 (distillation plus item text, e5 profiles, PCA,
  alpha 0.8, beta on, E1 = 7, MiniLM item text, grid index 7, Adam) is trained with seeds 42, 43 and 44 on the cold-start variant
  of notebook 05 (`train_model1 --cold-start-variant`). The profiles were written from the main training histories, so the 3,323
  users whose main history contains a cold product get no distillation target (recommendation loss only), and the reducer is fit
  on the remaining users. Item text of cold products is kept, because product text exists before a new product is bought.
  Checkpoints are chosen on cold-variant validation, and test is scored once per seed with `cold_start evaluate`. The committed
  comparison is Model 1 against the existing Model 0 cold-start runs (seeds 42, 43 and 44) on per-case relative rank over the
  1,142 new-product test cases (`significance cold`), with the warm control reported next to it. If the runs do not finish
  before the report is frozen, the comparison is reported as not run.
