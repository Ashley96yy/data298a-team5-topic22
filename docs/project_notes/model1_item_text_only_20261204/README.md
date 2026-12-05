# Item-text-only SASRec (no profile distillation): exploratory arm, 2026-12-04

Written by: Ruchika Chaurasia

**Status: exploratory and post hoc.** This arm was run after the Model 1 test results (PR #41) were known. It does not replace the reported Model 1 and was not
used to choose any setting. It answers one question: how much of the Model 1 gain over Model 0 comes from the MiniLM item text alone, without any profile distillation.

## What was run
`src/training/train_item_text.py` (item-only entry point from PR #17, already on `main`). No code was changed. The model is `TextSASRec`: the Model 0 SASRec
(grid index 7: hidden 128, dropout 0.5, learning rate 0.0005, Adam, no scheduler) plus frozen MiniLM item-text embeddings, fused with the item ID embedding
through a bias-free projection initialised at zero. There is no profile distillation, no PCA or UMAP and no teacher.

Embedding artifact: the same pinned MiniLM full-catalog artifact used by the other text arms (`minilm_full_pinned_20261112T002342156654Z`).
Frozen data (manifest sha256 e4b7801c0d9ea27d0b39a6af253ac154d6f4a7181d8a7c1dc31d651a050af0e5). Seeds 42, 43, 44. MacBook, Apple GPU via torch MPS.
Model selection used validation NDCG@10 only; each run stopped after 10 epochs without improvement (15 epochs run).

## Validation NDCG@10 (best epoch 5 in all three seeds)
| Seed | Best epoch | Validation NDCG@10 |
|---|---|---|
| 42 | 5 | 0.05019 |
| 43 | 5 | 0.05026 |
| 44 | 5 | 0.04997 |
| Mean | | 0.05014 |

For comparison, the reported full Model 1 (PCA) has validation mean 0.05505 with best epochs around 10 to 11. Here validation peaks at epoch 5 and then declines.

## Test results (full catalog, 56,017 users, mean ± sample sd over 3 seeds)
| Arm | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| Item text only | 0.0732 ± 0.0005 | 0.0427 ± 0.0002 | 0.1019 ± 0.0011 | 0.0499 ± 0.0004 | 0.0390 ± 0.0002 |

Per seed NDCG@10: 0.0424 (42), 0.0429 (43), 0.0427 (44). With 100 sampled negatives: NDCG@10 0.4550 ± 0.0011. Coverage@10 0.4065, ILD@10 0.2649.
Groups (NDCG@10): head 0.0626, mid 0.0128, tail 0.0062; short 0.0492, medium 0.0373, long 0.0246. The tables are in `test_arm/`.

## Where it sits (test NDCG@10, values from PR #41 except the new row)
| Arm | NDCG@10 | Change from Model 0 |
|---|---|---|
| Model 0 | 0.0381 ± 0.0003 | |
| Item text only (this arm) | 0.0427 ± 0.0002 | +0.0046 (+12%) |
| Shuffled-profile control | 0.0376 | -0.0005 |
| No-LLM centroid control (distillation, no LLM profiles) | 0.0458 | +0.0077 (+20%) |
| Distillation only, LLM e5 profiles | 0.0460 | +0.0079 (+21%) |
| Full Model 1 (distillation plus item text) | 0.0464 | +0.0083 (+22%) |

## Reading
Item text alone gives a gain over Model 0 that is much larger than the seed spread (about 0.0002), but smaller than the gain from the distillation setup.
The no-LLM centroid control, which distils without any LLM-written profile, reaches 0.0458, almost the same as distillation from LLM profiles (0.0460).
So the comparison supports a benefit from the distillation setup, but does not isolate it as LLM-specific: the LLM-specific increment is about 0.0002, small and not significance-tested.
The shuffled-profile control (0.0376) shows only that the distillation targets have to belong to the right users.
The effects of item text and distillation overlap: adding item text to distillation adds 0.0004 (0.0460 to 0.0464), while adding distillation to item text adds 0.0037 (0.0427 to 0.0464).
All of this is a post hoc, three-seed comparison, and the paired significance tests have not been run; the committed comparison list in `significance.py`
does not include these pairs, so differences are descriptive.
The earlier validation peak (epoch 5 here, epochs 10 to 11 in Model 1) may mean distillation slows overfitting; that is a hypothesis we did not test.

## Reproduce
```
for S in 42 43 44; do
  python -m src.training.train_item_text --config configs/config.json --grid-index 7 --seed $S \
    --embeddings <MiniLM item-text artifact> --device mps --output-dir results/model1_runs/final/item_text_only_s$S
done
python -B -m src.evaluation.multi_seed evaluate --device mps --config configs/config.json --grid-index 7 --label item_text_only \
  --run-dirs <the three run folders> --output-dir results/model1_item_text_only_test
```
Run folders and checkpoints are not in Git. `run_summaries/` holds each run's `summary.json`.
