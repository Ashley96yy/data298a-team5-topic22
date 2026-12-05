# model0_mac: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| model0_mac, full catalog | 0.0647 ± 0.0009 | 0.0380 ± 0.0004 | 0.0899 ± 0.0007 | 0.0444 ± 0.0003 | 0.0350 ± 0.0002 |
| model0_mac, 100 sampled negatives | 0.6309 ± 0.0023 | 0.4219 ± 0.0016 | 0.7611 ± 0.0008 | 0.4548 ± 0.0013 | 0.3725 ± 0.0014 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| model0_mac, full catalog | 0.5952 ± 0.0051 | 0.6930 ± 0.0043 | 0.2873 ± 0.0029 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0414 ± 0.0025 | 0.0234 ± 0.0005 | 0.0226 ± 0.0002 |
| user_group | medium | 17,276 | 0.0562 ± 0.0006 | 0.0325 ± 0.0002 | 0.0302 ± 0.0000 |
| user_group | short | 32,133 | 0.0740 ± 0.0012 | 0.0440 ± 0.0006 | 0.0401 ± 0.0004 |
| target_item_group | head | 35,176 | 0.0938 ± 0.0013 | 0.0550 ± 0.0006 | 0.0503 ± 0.0004 |
| target_item_group | mid | 8,622 | 0.0197 ± 0.0003 | 0.0124 ± 0.0002 | 0.0123 ± 0.0003 |
| target_item_group | tail | 12,219 | 0.0124 ± 0.0005 | 0.0073 ± 0.0002 | 0.0069 ± 0.0002 |
