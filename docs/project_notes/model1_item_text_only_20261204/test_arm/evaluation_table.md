# item_text_only: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| item_text_only, full catalog | 0.0732 ± 0.0005 | 0.0427 ± 0.0002 | 0.1019 ± 0.0011 | 0.0499 ± 0.0004 | 0.0390 ± 0.0002 |
| item_text_only, 100 sampled negatives | 0.6695 ± 0.0015 | 0.4550 ± 0.0011 | 0.7924 ± 0.0017 | 0.4861 ± 0.0011 | 0.4024 ± 0.0009 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| item_text_only, full catalog | 0.4065 ± 0.0132 | 0.5093 ± 0.0130 | 0.2649 ± 0.0055 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0425 ± 0.0016 | 0.0246 ± 0.0003 | 0.0242 ± 0.0000 |
| user_group | medium | 17,276 | 0.0655 ± 0.0002 | 0.0373 ± 0.0000 | 0.0343 ± 0.0001 |
| user_group | short | 32,133 | 0.0837 ± 0.0005 | 0.0492 ± 0.0004 | 0.0445 ± 0.0003 |
| target_item_group | head | 35,176 | 0.1077 ± 0.0009 | 0.0626 ± 0.0005 | 0.0568 ± 0.0004 |
| target_item_group | mid | 8,622 | 0.0218 ± 0.0004 | 0.0128 ± 0.0004 | 0.0128 ± 0.0004 |
| target_item_group | tail | 12,219 | 0.0104 ± 0.0005 | 0.0062 ± 0.0002 | 0.0062 ± 0.0001 |
