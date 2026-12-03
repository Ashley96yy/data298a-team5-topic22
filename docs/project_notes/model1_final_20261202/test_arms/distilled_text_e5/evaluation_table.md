# distilled_text_e5: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| distilled_text_e5, full catalog | 0.0788 ± 0.0006 | 0.0464 ± 0.0002 | 0.1091 ± 0.0005 | 0.0540 ± 0.0002 | 0.0423 ± 0.0002 |
| distilled_text_e5, 100 sampled negatives | 0.6714 ± 0.0000 | 0.4611 ± 0.0004 | 0.7891 ± 0.0013 | 0.4909 ± 0.0007 | 0.4095 ± 0.0006 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| distilled_text_e5, full catalog | 0.5875 ± 0.0352 | 0.6897 ± 0.0366 | 0.2672 ± 0.0027 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0449 ± 0.0016 | 0.0267 ± 0.0001 | 0.0263 ± 0.0005 |
| user_group | medium | 17,276 | 0.0714 ± 0.0004 | 0.0407 ± 0.0002 | 0.0370 ± 0.0004 |
| user_group | short | 32,133 | 0.0898 ± 0.0009 | 0.0535 ± 0.0003 | 0.0484 ± 0.0003 |
| target_item_group | head | 35,176 | 0.1137 ± 0.0013 | 0.0670 ± 0.0007 | 0.0608 ± 0.0006 |
| target_item_group | mid | 8,622 | 0.0268 ± 0.0008 | 0.0159 ± 0.0004 | 0.0155 ± 0.0004 |
| target_item_group | tail | 12,219 | 0.0151 ± 0.0018 | 0.0084 ± 0.0010 | 0.0079 ± 0.0008 |
