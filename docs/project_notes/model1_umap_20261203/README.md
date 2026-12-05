# Model 1 with UMAP-reduced profile targets: exploratory comparison, 2026-12-03

Written by: Ruchika Chaurasia

**Status: exploratory and post hoc.** This arm was run after the Model 1 test results (PR #41) were known. It does not replace the reported Model 1,
which reduces profile embeddings with PCA. Nothing here was used to choose a setting.

## What was changed
`train_model1.py` gained `--reducer {pca,umap}` (default `pca`, so every earlier run is unchanged), `--umap-seed` and `--reduced-targets-cache`.
The reducers live in `src/models/reducers.py`; `src/models/distill.py` is untouched because the item-text notebook pins it byte for byte.
UMAP is fit on training-user profile embeddings only and the output is standardised per dimension, like the PCA targets.

UMAP settings are ours, not the paper's (the paper's settings were not available to us): `n_neighbors` 15, `min_dist` 0.1, cosine distance, 128 components,
`random_state` 42, `n_jobs` 1, `compatibility_layout=True`. Library: umap-learn 0.6.0 (`requirements-umap.txt`), numba 0.68.1, numpy 2.2.6.

UMAP was not exactly repeatable on the full data in a first attempt: seed 42 produced targets with a different fingerprint (5c204ded...) from seeds 43 and 44.
Those three runs were kept aside and are not reported. The reported runs fit UMAP once, saved the reduced targets (`--reduced-targets-cache`) and trained all
three seeds on that file, so the three runs share one targets fingerprint: `reduced_targets_sha256` 0f2602bf91e8bcf4cdda1498957926e800ee7e7b9a084887284a8103683def5e.
Why seed 42 differed in the first attempt is not established.

## Setup (same as the full Model 1 arm except the reduction)
Profiles `profiles_e5_large.npz` (sha256 275d09c9c244e4c51e500fec13a162a80601a921f8ceae36c0cdf9124dc83536), MiniLM item-text fusion (same artifact as the
other text arms), grid index 7, Adam, alpha 0.8, beta on, E1 7, seeds 42, 43, 44, frozen data (manifest sha256 e4b7801c0d9e...), MacBook MPS.

## Validation NDCG@10 (best epoch 13 in all three seeds)
| Arm | s42 | s43 | s44 | Mean |
|---|---|---|---|---|
| Model 1 with UMAP (distilled_text_e5_umap) | 0.04765 | 0.04816 | 0.04799 | 0.04793 |
| Model 1 with PCA (distilled_text_e5, reported) | 0.05507 | 0.05525 | 0.05482 | 0.05505 |

## Test results (full catalog, 56,017 users, mean ± sample sd over 3 seeds)
| Arm | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 | MRR |
|---|---|---|---|---|---|
| Model 1 with UMAP | 0.0410 ± 0.0004 | 0.0708 ± 0.0006 | 0.0478 ± 0.0005 | 0.0981 ± 0.0010 | 0.0373 ± 0.0003 |

Per seed NDCG@10: 0.0410 (42), 0.0406 (43), 0.0413 (44). Reference values from PR #41: Model 1 with PCA 0.0464, Model 0 0.0381 ± 0.0003,
no-LLM centroid control 0.0458, shuffled-profile control 0.0376. Groups: head 0.0600, mid 0.0118, tail 0.0067; short 0.0472, medium 0.0353, long 0.0253.
Coverage@10 0.4952, ILD@10 0.2688. The tables are in `test_arm/`.

## Reading
With these settings UMAP targets gave about 12% lower test NDCG@10 than PCA targets (0.0410 against 0.0464) and about 8% higher than Model 0, on validation and test alike.
We kept PCA. This does not show that UMAP is worse in general: the settings are ours and untuned, and 128 components is high for UMAP.
The paired significance test against the PCA arm has not been run; it needs a post-hoc option in `significance.py`, because the committed comparison list does not include this pair.

## Reproduce
```
pip install -r requirements-umap.txt
for S in 42 43 44; do
  python -m src.training.train_model1 --config configs/config.json --grid-index 7 --seed $S --optimizer Adam --device mps \
    --targets profiles_e5_large.npz --alpha 0.8 --stage1-epochs 7 --item-text-embeddings <MiniLM item-text artifact> --reducer umap \
    --reduced-targets-cache results/model1_runs/umap_targets_e5.npz --output-dir results/model1_runs/final/distilled_text_e5_umap_s$S
done
python -B -m src.evaluation.multi_seed evaluate --device mps --config configs/config.json --grid-index 7 --label umap_text_e5 \
  --run-dirs <the three run folders> --output-dir results/model1_umap_test
```
The reduced-targets file (about 29 MB) and the checkpoints are not in Git.
