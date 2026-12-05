# distilled_e5: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| distilled_e5, full catalog | 0.0780 ± 0.0001 | 0.0460 ± 0.0001 | 0.1077 ± 0.0004 | 0.0535 ± 0.0002 | 0.0419 ± 0.0001 |
| distilled_e5, 100 sampled negatives | 0.6614 ± 0.0026 | 0.4545 ± 0.0029 | 0.7782 ± 0.0032 | 0.4841 ± 0.0030 | 0.4042 ± 0.0029 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| distilled_e5, full catalog | 0.5938 ± 0.0209 | 0.6947 ± 0.0221 | 0.2627 ± 0.0073 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0452 ± 0.0005 | 0.0269 ± 0.0003 | 0.0262 ± 0.0004 |
| user_group | medium | 17,276 | 0.0704 ± 0.0004 | 0.0403 ± 0.0004 | 0.0367 ± 0.0003 |
| user_group | short | 32,133 | 0.0889 ± 0.0004 | 0.0530 ± 0.0001 | 0.0479 ± 0.0002 |
| target_item_group | head | 35,176 | 0.1125 ± 0.0006 | 0.0665 ± 0.0003 | 0.0604 ± 0.0002 |
| target_item_group | mid | 8,622 | 0.0271 ± 0.0010 | 0.0158 ± 0.0005 | 0.0151 ± 0.0004 |
| target_item_group | tail | 12,219 | 0.0146 ± 0.0010 | 0.0081 ± 0.0006 | 0.0076 ± 0.0005 |
