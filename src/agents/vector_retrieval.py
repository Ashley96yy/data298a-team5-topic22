"""Verified vector shortlist; Model 1 remains the personalization scorer."""
import numpy as np
from src.agents.workflow import AgentError


def validate_catalog(index, rec):
    left = index.items.set_index('item_idx').sort_index()
    right = rec.items.sort_index()
    if not left.index.equals(right.index):
        raise AgentError('Retrieval index and Model 1 catalog IDs differ.')
    for column in ('title', 'brand', 'cat_l2'):
        if not left[column].fillna('').astype(str).equals(right[column].fillna('').astype(str)):
            raise AgentError('Retrieval index and Model 1 catalog metadata differ.')
    if not np.allclose(left.price_num, right.price_num, equal_nan=True):
        raise AgentError('Retrieval index and Model 1 catalog prices differ.')


def shortlist(index, rec, history, request, plan, max_price, category):
    validate_catalog(index, rec)
    bounds = [x for x in (max_price, plan['max_price']) if x is not None]
    # Eligibility is rechecked against the Model 1 catalog after vector retrieval.
    hits = index.search(request, k=min(100, rec.n_items), exclude_items=history,
                        price_max=min(bounds) if bounds else None,
                        categories=[category or plan['category']] if category or plan['category'] else None)
    return {int(row['item_idx']): float(row['score']) for row in hits.to_dict('records')}
