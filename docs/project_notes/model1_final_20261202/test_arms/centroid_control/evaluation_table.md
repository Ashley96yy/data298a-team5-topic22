# centroid_control: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| centroid_control, full catalog | 0.0774 ± 0.0005 | 0.0458 ± 0.0003 | 0.1058 ± 0.0001 | 0.0529 ± 0.0003 | 0.0417 ± 0.0003 |
| centroid_control, 100 sampled negatives | 0.6545 ± 0.0026 | 0.4485 ± 0.0018 | 0.7735 ± 0.0023 | 0.4786 ± 0.0017 | 0.3987 ± 0.0015 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| centroid_control, full catalog | 0.6301 ± 0.0154 | 0.7303 ± 0.0147 | 0.2654 ± 0.0025 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0456 ± 0.0011 | 0.0269 ± 0.0004 | 0.0261 ± 0.0001 |
| user_group | medium | 17,276 | 0.0688 ± 0.0006 | 0.0397 ± 0.0003 | 0.0363 ± 0.0003 |
| user_group | short | 32,133 | 0.0885 ± 0.0005 | 0.0530 ± 0.0004 | 0.0478 ± 0.0003 |
| target_item_group | head | 35,176 | 0.1116 ± 0.0008 | 0.0661 ± 0.0005 | 0.0600 ± 0.0004 |
| target_item_group | mid | 8,622 | 0.0265 ± 0.0007 | 0.0158 ± 0.0006 | 0.0150 ± 0.0006 |
| target_item_group | tail | 12,219 | 0.0148 ± 0.0004 | 0.0084 ± 0.0003 | 0.0078 ± 0.0004 |
