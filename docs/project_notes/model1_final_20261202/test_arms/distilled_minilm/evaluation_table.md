# distilled_minilm: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| distilled_minilm, full catalog | 0.0784 ± 0.0004 | 0.0461 ± 0.0003 | 0.1076 ± 0.0004 | 0.0534 ± 0.0003 | 0.0418 ± 0.0004 |
| distilled_minilm, 100 sampled negatives | 0.6595 ± 0.0029 | 0.4535 ± 0.0014 | 0.7789 ± 0.0046 | 0.4837 ± 0.0018 | 0.4035 ± 0.0010 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| distilled_minilm, full catalog | 0.5804 ± 0.0311 | 0.6809 ± 0.0314 | 0.2659 ± 0.0014 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0466 ± 0.0005 | 0.0274 ± 0.0004 | 0.0265 ± 0.0006 |
| user_group | medium | 17,276 | 0.0699 ± 0.0007 | 0.0401 ± 0.0004 | 0.0365 ± 0.0005 |
| user_group | short | 32,133 | 0.0896 ± 0.0006 | 0.0531 ± 0.0004 | 0.0479 ± 0.0004 |
| target_item_group | head | 35,176 | 0.1134 ± 0.0005 | 0.0668 ± 0.0006 | 0.0605 ± 0.0007 |
| target_item_group | mid | 8,622 | 0.0276 ± 0.0004 | 0.0156 ± 0.0003 | 0.0145 ± 0.0002 |
| target_item_group | tail | 12,219 | 0.0137 ± 0.0009 | 0.0079 ± 0.0005 | 0.0075 ± 0.0004 |
