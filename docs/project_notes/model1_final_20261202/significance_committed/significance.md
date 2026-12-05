# Paired significance tests, full-catalog test split

| Comparison (A minus B) | NDCG@10 A | NDCG@10 B | Difference | Relative | 95% CI | p | Holm p | Significant |
|---|---|---|---|---|---|---|---|---|
| Model 1 vs Model 0 | 0.0464 | 0.0381 | +0.0083 | +21.7% | [+0.0075, +0.0090] | < 0.0001 | 0.0007 | yes |
| Model 0 vs popularity | 0.0381 | 0.0131 | +0.0250 | +190.7% | [+0.0237, +0.0263] | < 0.0001 | 0.0007 | yes |
| Model 0 vs markov_last_item | 0.0381 | 0.0274 | +0.0107 | +38.9% | [+0.0098, +0.0116] | < 0.0001 | 0.0007 | yes |
| Model 0 vs itemknn_cosine | 0.0381 | 0.0204 | +0.0177 | +86.8% | [+0.0166, +0.0189] | < 0.0001 | 0.0007 | yes |
| Model 1 vs popularity | 0.0464 | 0.0131 | +0.0333 | +253.7% | [+0.0318, +0.0347] | < 0.0001 | 0.0007 | yes |
| Model 1 vs markov_last_item | 0.0464 | 0.0274 | +0.0189 | +69.1% | [+0.0179, +0.0200] | < 0.0001 | 0.0007 | yes |
| Model 1 vs itemknn_cosine | 0.0464 | 0.0204 | +0.0260 | +127.3% | [+0.0246, +0.0273] | < 0.0001 | 0.0007 | yes |

