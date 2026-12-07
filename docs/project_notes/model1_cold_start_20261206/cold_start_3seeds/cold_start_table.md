# Cold-start test: Model 1, seeds 42, 43, 44

Model trained on the cold variant (new products removed from training). 1,142 new-product test cases, 54,875 warm control cases scored by the same model. Mean ± sample std over seeds. Relative rank 0.5 = chance, 1.0 = last.

| Scorer, cases | Recall@10 | NDCG@10 | MRR | median_rank | mean_relative_rank |
|---|---|---|---|---|---|
| Model 1, new products | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.00007 ± 0.00001 | 25073 ± 65 | 0.954 ± 0.006 |
| Popularity, new products | 0.0000 | 0.0000 | 0.00004 | 25228 | 0.974 |
| Chance level, new products | 0.0004 | 0.0002 | 0.00041 | 12948 | 0.500 |
| Model 1, warm control | 0.0800 ± 0.0004 | 0.0470 ± 0.0003 | 0.04268 ± 0.00022 | 860 ± 10 | 0.121 ± 0.002 |
| Popularity, warm control | 0.0256 | 0.0134 | 0.01326 | 2222 | 0.238 |
