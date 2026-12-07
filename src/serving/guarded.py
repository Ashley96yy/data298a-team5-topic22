"""Glue between the demo recommender and the basic guardrails (src/guardrails/basic.py).

guarded_table() runs one request through: input check -> model -> output check -> popularity fallback, and returns
the table the app shows plus the reason codes. Rejected requests return an empty table and one reason code.
"""
import numpy as np

from src.guardrails.basic import (EMPTY_HISTORY, FALLBACK_FILL, HISTORY_TRUNCATED, MAX_HISTORY, RECOMMENDER_ERROR,
                                  guarded_recommend)

TABLE_COLUMNS = ['item_idx', 'title', 'brand', 'cat_l2', 'price_num']

# Plain-language text for each reason code the app can show. Codes are the only thing the rejection log stores.
MESSAGES = {
    'history_not_a_list': 'The history was not a list of products, so the request was rejected.',
    'history_item_not_integer': 'The history contained something that is not a product id, so the request was rejected.',
    'history_item_out_of_catalog': 'The history contained a product that is not in the catalog, so the request was rejected.',
    'invalid_k': 'The number of recommendations was not valid, so the request was rejected.',
    'unknown_method': 'The chosen recommender is not available, so the request was rejected.',
    EMPTY_HISTORY: 'No history yet: showing the most popular products (cold start).',
    HISTORY_TRUNCATED: f'Long history: the model used only your latest {MAX_HISTORY} products; all of them are still excluded from the list.',
    FALLBACK_FILL: 'The model returned too few valid products, so the list was completed with popular ones.',
    RECOMMENDER_ERROR: 'The model failed on this request, so popular products are shown instead.',
}


def guarded_table(rec, history, method, k, log=None, request_id=None):
    """Return (table, info). info has ok, request_id, reason_codes, used_fallback. table keeps rank, item and metadata."""
    def recommend_ids(hist, name, kk):
        return rec.recommend(hist, name, kk)['item_idx'].tolist()

    info = guarded_recommend(recommend_ids, rec.popularity, history, k, method=method, methods=rec.methods,
                             request_id=request_id, log=log)
    ids = info['items']
    table = rec.items.loc[ids, TABLE_COLUMNS].copy() if ids else rec.items.iloc[0:0][TABLE_COLUMNS].copy()
    table.insert(0, 'rank', np.arange(1, len(table) + 1))
    return table.reset_index(drop=True), info


def explain(codes):
    """Plain-language lines for the reason codes of one request, in a stable order."""
    return [MESSAGES[c] for c in codes if c in MESSAGES]
