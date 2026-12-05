# Exploratory post-hoc paired tests, second set, full-catalog test split (not confirmatory)

| Comparison (A minus B) | NDCG@10 A | NDCG@10 B | Difference | Relative | 95% CI | p | Holm p | Significant |
|---|---|---|---|---|---|---|---|---|
| Model 1 UMAP vs Model 1 | 0.0410 | 0.0464 | -0.0054 | -11.6% | [-0.0061, -0.0047] | < 0.0001 | 0.0002 | yes |
| Item text only vs Model 0 | 0.0427 | 0.0381 | +0.0045 | +11.9% | [+0.0040, +0.0051] | < 0.0001 | 0.0002 | yes |

Exploratory: decided after the test tables were seen (post-hoc entry of 2026-12-04 in docs/metrics_commitment.md). Correction: Holm, across these two post-hoc comparisons only, separate from the committed seven and from the 2026-12-02 set. Report as post-hoc, never as confirmatory.
