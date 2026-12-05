# Exploratory post-hoc paired tests, full-catalog test split (not confirmatory)

| Comparison (A minus B) | NDCG@10 A | NDCG@10 B | Difference | Relative | 95% CI | p | Holm p | Significant |
|---|---|---|---|---|---|---|---|---|
| Model 1 vs Distillation only | 0.0464 | 0.0460 | +0.0004 | +0.8% | [+0.0001, +0.0007] | 0.0127 | 0.0381 | yes |
| Distillation only vs Centroid control | 0.0460 | 0.0458 | +0.0002 | +0.4% | [-0.0004, +0.0008] | 0.5067 | 0.5067 | no |
| Distillation only vs Shuffled control | 0.0460 | 0.0376 | +0.0084 | +22.4% | [+0.0076, +0.0092] | < 0.0001 | 0.0004 | yes |
| Model 1 vs Centroid control | 0.0464 | 0.0458 | +0.0006 | +1.3% | [-0.0000, +0.0012] | 0.0528 | 0.1056 | no |

Exploratory: decided after the test tables were seen (post-hoc entry of 2026-12-02 in docs/metrics_commitment.md). Correction: Holm, across these four post-hoc comparisons only, separate from the committed seven. Report as post-hoc, never as confirmatory.
