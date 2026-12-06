# Failure study: Model 1

Failure: true item outside the top 10 in every seed. 50,597 of 56,017 test users fail; 3,508 are hits in every seed. Random sample of 100 failures (seed 2026), one category each by the first rule that applies, in this order.

| Category | Count | % of failures (sample) | % of all failures | Example case | Definition |
|---|---|---|---|---|---|
| near_miss | 5 | 5% | 3.9% | case 12 | True item ranked 11 to 20 in at least one seed |
| unpopular_target | 44 | 44% | 39.7% | case 1 | True item outside the head of training popularity (mid or tail) |
| new_brand | 37 | 37% | 47.7% | case 2 | True item's brand not in the user's history |
| category_switch | 8 | 8% | 4.7% | case 48 | True item's category differs from the user's most recent item |
| long_gap | 0 | 0% | 1.2% | n/a | More than 180 days since the last known interaction |
| other | 6 | 6% | 2.8% | case 28 | Popular item of a familiar brand and category, bought soon after |
| total | 100 | 100% | 100% | | |

How common each condition is (not exclusive):

| Condition | Among failures | Among hits in every seed |
|---|---|---|
| near_miss | 3.9% | n/a |
| unpopular_target | 40.2% | 9.0% |
| new_brand | 83.7% | 27.5% |
| category_switch | 56.1% | 25.6% |
| long_gap | 42.4% | 18.2% |
| short_history | 56.6% | 66.3% |
