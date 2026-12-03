# shuffled_control: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| shuffled_control, full catalog | 0.0638 ± 0.0011 | 0.0376 ± 0.0008 | 0.0893 ± 0.0016 | 0.0440 ± 0.0009 | 0.0347 ± 0.0007 |
| shuffled_control, 100 sampled negatives | 0.6260 ± 0.0012 | 0.4200 ± 0.0019 | 0.7516 ± 0.0017 | 0.4518 ± 0.0021 | 0.3714 ± 0.0022 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| shuffled_control, full catalog | 0.6079 ± 0.0110 | 0.7079 ± 0.0115 | 0.2972 ± 0.0027 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0380 ± 0.0008 | 0.0219 ± 0.0003 | 0.0217 ± 0.0000 |
| user_group | medium | 17,276 | 0.0560 ± 0.0016 | 0.0318 ± 0.0008 | 0.0294 ± 0.0006 |
| user_group | short | 32,133 | 0.0733 ± 0.0013 | 0.0439 ± 0.0010 | 0.0402 ± 0.0009 |
| target_item_group | head | 35,176 | 0.0933 ± 0.0018 | 0.0547 ± 0.0012 | 0.0503 ± 0.0011 |
| target_item_group | mid | 8,622 | 0.0180 ± 0.0006 | 0.0111 ± 0.0004 | 0.0110 ± 0.0004 |
| target_item_group | tail | 12,219 | 0.0112 ± 0.0002 | 0.0068 ± 0.0001 | 0.0065 ± 0.0000 |
