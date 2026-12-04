# umap_text_e5: test results over seeds 42, 43, 44

Mean ± sample standard deviation over 3 seeds, 56,017 test users. Selection used validation NDCG@10 only.

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | MRR |
|---|---|---|---|---|---|
| umap_text_e5, full catalog | 0.0708 ± 0.0006 | 0.0410 ± 0.0004 | 0.0981 ± 0.0010 | 0.0478 ± 0.0005 | 0.0373 ± 0.0003 |
| umap_text_e5, 100 sampled negatives | 0.6507 ± 0.0013 | 0.4404 ± 0.0007 | 0.7766 ± 0.0014 | 0.4723 ± 0.0007 | 0.3899 ± 0.0005 |

| Model | Coverage@10 | Coverage@20 | ILD@10 |
|---|---|---|---|
| umap_text_e5, full catalog | 0.4952 ± 0.0009 | 0.5993 ± 0.0013 | 0.2688 ± 0.0073 |

| Grouping | Group | Cases | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|
| user_group | long | 6,608 | 0.0447 ± 0.0016 | 0.0253 ± 0.0004 | 0.0241 ± 0.0004 |
| user_group | medium | 17,276 | 0.0628 ± 0.0008 | 0.0353 ± 0.0006 | 0.0323 ± 0.0006 |
| user_group | short | 32,133 | 0.0805 ± 0.0007 | 0.0472 ± 0.0003 | 0.0426 ± 0.0002 |
| target_item_group | head | 35,176 | 0.1039 ± 0.0009 | 0.0600 ± 0.0006 | 0.0542 ± 0.0005 |
| target_item_group | mid | 8,622 | 0.0202 ± 0.0003 | 0.0118 ± 0.0002 | 0.0116 ± 0.0001 |
| target_item_group | tail | 12,219 | 0.0114 ± 0.0005 | 0.0067 ± 0.0002 | 0.0066 ± 0.0002 |
