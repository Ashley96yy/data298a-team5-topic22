# Model 1 final runs, test evaluation and Mac sensitivity check, 2026-12-02

Written by: Ruchika Chaurasia

Five Model 1 arms, three seeds each (42, 43, 44), all trained and scored on one MacBook (MPS, Python 3.11.18, torch 2.8.0). Grid index 7 (hidden 128,
dropout 0.5, learning rate 0.0005), Adam, frozen data (manifest sha256 e4b7801c0d9e...), frozen evaluation protocol. Selection used validation NDCG@10 only.
Checkpoints (`best.pt`) and per-user ranks (`test_ranks.npz`) are in the shared Drive, `298A/model1_results`, not in Git.

## Arms and settings
| Arm | Targets | alpha / beta / E1 |
|---|---|---|
| distilled_text_e5 (full Model 1) | Qwen3.5-9B profiles, e5-large, plus MiniLM item-text fusion | 0.8 / on / 7 |
| distilled_e5 | same profiles, no item text | 0.8 / on / 7 |
| distilled_minilm | same profiles, MiniLM encoder | 0.8 / on / 7 |
| centroid_control | item-text centroids as profiles, no LLM | 0.8 / on / 12 |
| shuffled_control | each user gets another user's profile | 0.8 / on / 12 |

alpha, beta and E1 for the first three come from the e5 grid winner (`runs/grid_e5/best.json`), and for the controls from their own grid (`runs/grid_centroid/best.json`),
both chosen on validation (seed 42). Item-text embeddings: MiniLM, artifact sha256 630aa65eb5edbb0482d96bc14c5e8d42af606fd284de214119c92e6c6c81082a.

## Validation NDCG@10 (best epoch)
| Arm | s42 | s43 | s44 | Mean |
|---|---|---|---|---|
| distilled_text_e5 | 0.05507 | 0.05525 | 0.05482 | 0.05505 |
| distilled_e5 | 0.05483 | 0.05484 | 0.05464 | 0.05477 |
| distilled_minilm | 0.05436 | 0.05439 | 0.05467 | 0.05447 |
| centroid_control | 0.05434 | 0.05395 | 0.05391 | 0.05407 |
| shuffled_control | 0.04471 | 0.04430 | 0.04393 | 0.04431 |

## Test results (full catalog, 56,017 users, mean ± sample sd over 3 seeds)
| Arm | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|
| distilled_text_e5 | 0.0788 ± 0.0006 | 0.0464 ± 0.0002 | 0.0423 ± 0.0002 |
| distilled_e5 | 0.0780 ± 0.0001 | 0.0460 ± 0.0001 | 0.0419 ± 0.0001 |
| distilled_minilm | 0.0784 ± 0.0004 | 0.0461 ± 0.0003 | 0.0418 ± 0.0004 |
| centroid_control | 0.0774 ± 0.0005 | 0.0458 ± 0.0003 | 0.0417 ± 0.0003 |
| shuffled_control | 0.0638 ± 0.0011 | 0.0376 ± 0.0008 | 0.0347 ± 0.0007 |
| Model 0, official (Colab GPU) | 0.0648 ± 0.0006 | 0.0381 ± 0.0003 | 0.0350 ± 0.0002 |
| Model 0, Mac retrain (this folder) | 0.0647 ± 0.0009 | 0.0380 ± 0.0004 | 0.0350 ± 0.0002 |

Full tables, groups and coverage are in `test_arms/` and `model0_mac/test_3seeds/`.

## Paired significance (committed test, per-user NDCG@10, 10,000 permutations, Holm over the 7 committed comparisons)
"Model 1" is the distilled_text_e5 arm (designation recorded in the amendment log of `docs/metrics_commitment.md`).
| Model 1 vs Model 0 | Model 0 | Difference | 95% CI | Holm p |
|---|---|---|---|---|
| official Model 0 (`significance_committed/`) | 0.0381 | +0.0083 (+21.7%) | [+0.0075, +0.0090] | 0.0007 |
| Mac Model 0 (`significance_mac_model0/`) | 0.0380 | +0.0083 (+21.9%) | [+0.0076, +0.0090] | 0.0007 |

All seven committed comparisons (Model 1 and Model 0 against Model 0, popularity, Markov and item-kNN) are significant in both tables.
The matrix-multiply RuntimeWarnings printed by `significance.py` on Apple Silicon were checked against an independent einsum calculation: no non-finite values, maximum difference 2e-18.

## Hardware sensitivity check
The official Model 0 ran on a Colab GPU and every Model 1 run on this Mac. Model 0 was retrained on the Mac with the same data, configuration, seeds and protocol.
Mean test NDCG@10 differs by about 0.0001 (0.0380 against 0.0381), far below the 0.001 threshold declared in the amendment log, and Model 1 stays significant
against the Mac Model 0. A repeat of Model 1 on Colab was therefore not run.

## What these results do and do not show
- Distillation toward the real user profile helps by about 20% (0.0458 to 0.0464 against 0.0381); the shuffled control stays at the Model 0 level (0.0376).
- The LLM-written profile (distilled_e5) beats the no-LLM centroid control by only about 0.0002 on test, within seed variation. This comparison is post-hoc; the paired test (`significance_posthoc/`) finds no difference (+0.0002, 95% CI [-0.0004, +0.0008], Holm p = 0.51).
- Item text adds about 0.0004 over distillation alone on every seed. Also post-hoc; the paired test (`significance_posthoc/`) gives +0.0004, 95% CI [+0.0001, +0.0007], Holm p = 0.038.
- Model 1 against the centroid control is +0.0006 (95% CI [-0.0000, +0.0012], Holm p = 0.11, not significant), so the LLM-written profiles are not shown to add anything beyond a smooth user-specific target. Distillation only beats the shuffled control by +0.0084 (Holm p = 0.0004).
- Second post-hoc set (`significance_posthoc2/`): Model 1 UMAP is below Model 1 (-0.0054, Holm p = 0.0002) and Item text only is above Model 0 (+0.0045, Holm p = 0.0002). Both sets are exploratory; Holm is applied within each set only.
- Three seeds, one dataset, one split. Which arm is "Model 1" was chosen on validation but recorded after the test split was scored (see the amendment log).

## Layout
`runs/` (grids, 15 final runs: summary, history, run configuration), `test_arms/` (test tables per arm), `significance_committed/`, `significance_mac_model0/`, `significance_posthoc/` and `significance_posthoc2/` (exploratory post-hoc tests, not confirmatory), `model0_mac/` (Mac Model 0 runs and test table).

## Commands
Training: `python run_model1.py final ...` (run kit outside Git; each run is `python -m src.training.train_model1 ... --seed S --optimizer Adam --device mps`).
Model 0 on the Mac: `python -B -m src.evaluation.multi_seed train --runs-dir results/model0_mac_seeds --seeds 42 43 44 --config configs/config.json --grid-index 7 --optimizer Adam --device mps`.
Test scoring: `python -B -m src.evaluation.multi_seed evaluate --device mps --config configs/config.json --grid-index 7 --label <arm> --run-dirs <seed 42 43 44 folders> --output-dir <new folder>`.
Significance: `python -B -m src.evaluation.significance compare --model "Model 0=<3 run folders>" --model "Model 1=<3 run folders>" --baseline-ranks <baseline folder> --output <new folder>`.
