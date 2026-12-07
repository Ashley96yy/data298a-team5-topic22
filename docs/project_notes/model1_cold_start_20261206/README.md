# Model 1 cold-start analysis, 2026-12-06

Written by: Sneha Tumkur Narendra

The committed Model 1 (distillation plus item text, e5 profiles, PCA targets, alpha 0.8,
E1 = 7, MiniLM item text, grid index 7, Adam, seeds 42, 43 and 44) trained on the
cold-start variant of the frozen data and scored on the 1,142 new-product test cases,
with the other 54,875 users as the warm control. The method was declared in
`docs/metrics_commitment.md` (amendment of 2026-12-06, PR #48) before these runs.
The paired test is the cold-start part of the committed significance row (amendment of 2026-11-22).

Checkpoints (`best.pt`, `last.pt`) are kept in the shared Drive folder
`298A/evaluation_results/model1_cold_start_20261206`, not in GitHub. This folder holds the
small result files only.

## Checks

- All three runs used code commit `16e1297` (`sneha/model1-cold-start`), finished with status
  PASS and early-stopped on validation NDCG@10. Test was not used for selection.
- Profile file `profiles_e5_large.npz` sha256 `275d09c9c244…` and MiniLM item text sha256
  `630aa65eb5ed…`, both checked in the notebook before training and recorded in each run.
- Each run trained on all 56,017 users and validated on the 55,174 users who keep a validation
  case in the cold variant. The cold-start files are hashed in each `summary.json` (`cold_files`).
- The 3,323 users whose main training history contains a new product get no distillation target
  (`cold_profile_policy`), so their LLM profile cannot carry information about a removed product.
  52,694 users have a target. The item text of new products is kept, as declared.
- Each reloaded checkpoint reproduced its saved validation NDCG@10 exactly (gap 0.0).
- The paired test reproduced each run's recorded mean relative rank from its per-case ranks, and
  Model 0's cold records give 0.9401, as in `model0_test_20261108`.

Environment: Colab T4 GPU, Python 3.13.16, PyTorch 2.8.0+cu128, NumPy 2.2.6, pandas 2.3.2.
The paired test ran on a MacBook (Python 3.11.15, NumPy 2.2.6, SciPy 1.17.1).

| Seed | Epochs | Best epoch | Validation NDCG@10 | Cold relative rank | Warm NDCG@10 |
|---|---|---|---|---|---|
| 42 | 21 | 11 | 0.05570 | 0.9590 | 0.0470 |
| 43 | 20 | 10 | 0.05534 | 0.9561 | 0.0472 |
| 44 | 19 | 9 | 0.05477 | 0.9470 | 0.0467 |

## Cold-start results

Mean ± sample standard deviation over 3 seeds. Relative rank 0.5 = chance, 1.0 = ranked last.
Model 0 rows are from `docs/project_notes/model0_test_20261108/cold_start_3seeds/`.

| Scorer, cases | Recall@10 | NDCG@10 | MRR | Median rank | Relative rank |
|---|---|---|---|---|---|
| Model 1, new products | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.00007 ± 0.00001 | 25,073 ± 65 | 0.954 ± 0.006 |
| Model 0, new products | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.00004 ± 0.00000 | 24,947 ± 53 | 0.940 ± 0.006 |
| Popularity, new products | 0.0000 | 0.0000 | 0.00004 | 25,228 | 0.974 |
| Chance level, new products | 0.0004 | 0.0002 | 0.00041 | 12,948 | 0.500 |
| Model 1, warm control | 0.0800 ± 0.0004 | 0.0470 ± 0.0003 | 0.04268 ± 0.00022 | 860 ± 10 | 0.121 ± 0.002 |
| Model 0, warm control | 0.0664 ± 0.0006 | 0.0387 ± 0.0002 | 0.03527 ± 0.00030 | 1,124 ± 11 | 0.134 ± 0.001 |
| Popularity, warm control | 0.0256 | 0.0134 | 0.01326 | 2,222 | 0.238 |

## Paired test (committed)

Two-sided paired randomization (sign-flip) test on per-case relative rank, each case averaged over
seeds 42, 43 and 44, 10,000 permutations, paired bootstrap 95% interval (10,000 resamples), seed 2026.
One comparison, so no correction.

| Comparison (A minus B) | Relative rank A | Relative rank B | Difference | 95% CI | p | Significant |
|---|---|---|---|---|---|---|
| Model 1 vs Model 0 | 0.9541 | 0.9401 | +0.0140 | [+0.0078, +0.0198] | < 0.0001 | yes |

A positive difference means Model 1 ranks the new product lower than Model 0 does. NDCG@10 is 0 for
both models on every new-product case, so the secondary NDCG@10 difference is 0.

## Reading

- Neither model places any new product in the top 10. Both rank new products far below chance,
  only a little above popularity.
- Model 1 ranks new products lower than Model 0 in every seed (0.959, 0.956, 0.947 against
  0.946, 0.934, 0.941), and the paired difference is significant. The size is small: about
  1.4% of the candidates, or roughly 360 positions in mean rank.
- On the warm control Model 1 is clearly better than Model 0 (NDCG@10 0.0470 against 0.0387),
  the same direction as the main test result (0.0464 against 0.0381). So the cold-variant runs
  trained normally, and the cold-start gap is specific to new products.
- The item text of new products did not help them. A possible reason, not tested here: a new
  product's ID embedding never appears as a training target, so the full softmax only pushes its
  score down, and the shared text projection is not enough to lift it. This is a hypothesis only.

## Files

| Folder | Contents |
|---|---|
| `cold_runs/` | `run_config.json`, `summary.json`, `history.csv`, `distill_log.csv` and `cold_evaluation.json` (per-case ranks) of each seed |
| `cold_start_3seeds/` | Cold-start table and `cold_start.json` over the three seeds |
| `significance_cold/` | `significance.md` and `significance.json` for Model 1 against Model 0 |

## Commands

The Colab notebook that ran training and scoring is
`notebooks/model_experiments/19_model1_cold_start_colab.ipynb` (saved with its outputs).
`D` is the shared Drive folder `298A`.

```sh
python -B -m src.training.train_model1 --config configs/config.json --grid-index 7 --seed 42 \
  --optimizer Adam --device cuda --targets "$D/model1_profiles/full_v2_qwen35_9b/profiles_e5_large.npz" \
  --alpha 0.8 --stage1-epochs 7 --item-text-embeddings "$D/model1_item_text/minilm_full_pinned_20261112T002342156654Z" \
  --cold-start-variant --output-dir "$OUT/distilled_text_e5_cold_s42"   # also 43, 44
python -B -m src.evaluation.cold_start evaluate --device cuda --config configs/config.json --grid-index 7 \
  --label "Model 1" --run-dirs "$OUT/distilled_text_e5_cold_s42" "$OUT/distilled_text_e5_cold_s43" \
  "$OUT/distilled_text_e5_cold_s44" --output-dir "$OUT/model1_cold_start_3seeds"
M0=docs/project_notes/model0_test_20261108/cold_runs
M1=docs/project_notes/model1_cold_start_20261206/cold_runs
python -B -m src.evaluation.significance cold --processed data/processed \
  --model "Model 0=$M0/seed_42_cold_evaluation.json,$M0/seed_43_cold_evaluation.json,$M0/seed_44_cold_evaluation.json" \
  --model "Model 1=$M1/seed_42_cold_evaluation.json,$M1/seed_43_cold_evaluation.json,$M1/seed_44_cold_evaluation.json" \
  --output docs/project_notes/model1_cold_start_20261206/significance_cold
```
