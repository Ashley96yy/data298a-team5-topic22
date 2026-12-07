"""Guardrails and retrieval inside the demo app, on a small synthetic catalog (no real data or checkpoints needed)."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.guardrails.basic import RejectionLog
from src.retrieval.item_index import build_index
from src.serving.guarded import explain, guarded_table
from src.serving.recommend import Recommender, build_artifacts

ROOT = Path(__file__).resolve().parents[1]
try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

N_ITEMS = 120


def make_catalog(tmp):
    rng = np.random.default_rng(0)
    items = pd.DataFrame({
        'item_idx': np.arange(1, N_ITEMS + 1),
        'title': [f'Product {i}' for i in range(1, N_ITEMS + 1)],
        'brand': [f'Brand{i % 7}' for i in range(1, N_ITEMS + 1)],
        'category_path': ['Skin Care > Face > Creams' if i % 2 else 'Skin Care > Body > Lotions' for i in range(1, N_ITEMS + 1)],
        'cat_l2': ['Face' if i % 2 else 'Body' for i in range(1, N_ITEMS + 1)],
        'cat_l3': ['Creams' if i % 2 else 'Lotions' for i in range(1, N_ITEMS + 1)],
        'price_num': rng.uniform(5, 60, N_ITEMS),
        'price_band': ['mid'] * N_ITEMS,
    })
    seq = pd.DataFrame({'user_idx': np.arange(40),
                        'train_items': [list(rng.choice(np.arange(1, N_ITEMS + 1), size=6, replace=False)) for _ in range(40)]})
    processed = Path(tmp) / 'processed'
    processed.mkdir()
    items.to_parquet(processed / 'items.parquet', index=False)
    seq.to_parquet(processed / 'sequences.parquet', index=False)
    artifacts = Path(tmp) / 'artifacts'
    build_artifacts(processed, artifacts, n_example_users=10)
    emb = rng.normal(size=(N_ITEMS, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    index_dir = Path(tmp) / 'index'
    build_index(emb, items, {'encoder': {'model': 'synthetic'}}, index_dir)
    return artifacts, index_dir


class GuardedTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.artifacts, cls.index_dir = make_catalog(cls.tmp.name)
        cls.rec = Recommender(cls.artifacts)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_normal_request_returns_k_unseen_items(self):
        table, info = guarded_table(self.rec, [1, 2, 3], 'markov', 10)
        self.assertTrue(info['ok'])
        self.assertEqual(len(table), 10)
        self.assertFalse({1, 2, 3} & set(table['item_idx']))
        self.assertEqual(list(table['rank']), list(range(1, 11)))

    def test_empty_history_is_a_popularity_cold_start(self):
        table, info = guarded_table(self.rec, [], 'popularity', 10)
        self.assertTrue(info['ok'])
        self.assertEqual(len(table), 10)
        self.assertIn('empty_history', info['reason_codes'])

    def test_malformed_request_is_rejected_and_only_the_code_is_logged(self):
        log = RejectionLog()
        table, info = guarded_table(self.rec, [1, 'x'], 'markov', 10, log=log)
        self.assertFalse(info['ok'])
        self.assertTrue(table.empty)
        self.assertEqual(info['reason_codes'], ['history_item_not_integer'])
        self.assertEqual(set(log.records[0]), {'request_id', 'reason_code', 'time_utc'})
        self.assertTrue(explain(info['reason_codes']))

    def test_out_of_catalog_item_is_rejected(self):
        _, info = guarded_table(self.rec, [N_ITEMS + 5], 'markov', 10)
        self.assertEqual(info['reason_codes'], ['history_item_out_of_catalog'])

    def test_history_over_50_uses_latest_50_and_still_excludes_all(self):
        history = list(range(1, 61))
        table, info = guarded_table(self.rec, history, 'markov', 10)
        self.assertIn('history_truncated', info['reason_codes'])
        self.assertFalse(set(history) & set(table['item_idx']))

    def test_model_failure_falls_back_to_popularity(self):
        def broken(history):
            raise RuntimeError('boom')
        self.rec.register('broken', broken)
        try:
            table, info = guarded_table(self.rec, [1, 2], 'broken', 10)
        finally:
            self.rec._scorers.pop('broken')
        self.assertTrue(info['ok'])
        self.assertEqual(len(table), 10)
        self.assertIn('recommender_error', info['reason_codes'])
        self.assertTrue(info['used_fallback'])

    def test_unknown_method_is_rejected(self):
        _, info = guarded_table(self.rec, [1], 'sasrec', 10)        # not registered in this test
        self.assertEqual(info['reason_codes'], ['unknown_method'])


@unittest.skipUnless(AppTest is not None, 'needs streamlit')
class AppGuardrailTests(unittest.TestCase):
    ENV_KEYS = ('DEMO_ARTIFACTS', 'ITEM_INDEX_DIR', 'SASREC_CHECKPOINT', 'SASREC_CHECKPOINT_SHA256',
                'MODEL1_CHECKPOINT', 'MODEL1_CHECKPOINT_SHA256')

    @classmethod
    def setUpClass(cls):
        cls.saved_env = {k: os.environ.get(k) for k in cls.ENV_KEYS}
        cls.tmp = tempfile.TemporaryDirectory()
        cls.artifacts, cls.index_dir = make_catalog(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        import streamlit as st
        for key, value in cls.saved_env.items():                    # leave the environment as other tests expect it
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        st.cache_resource.clear()                                   # drop the synthetic catalog the app cached
        cls.tmp.cleanup()

    def run_app(self, with_index):
        import streamlit as st
        st.cache_resource.clear()                                   # the app caches loaders per process
        os.environ['DEMO_ARTIFACTS'] = str(self.artifacts)
        for key in ('SASREC_CHECKPOINT', 'SASREC_CHECKPOINT_SHA256', 'MODEL1_CHECKPOINT', 'MODEL1_CHECKPOINT_SHA256'):
            os.environ.pop(key, None)
        if with_index:
            os.environ['ITEM_INDEX_DIR'] = str(self.index_dir)
        else:
            os.environ.pop('ITEM_INDEX_DIR', None)
        at = AppTest.from_file(str(ROOT / 'app' / 'Recommendations.py'), default_timeout=60)
        at.run()
        return at

    def test_app_runs_with_guardrails_and_without_retrieval(self):
        at = self.run_app(with_index=False)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[0].value), 10)

    def test_app_shows_retrieval_table_for_a_history(self):
        at = self.run_app(with_index=True)
        [b for b in at.button if b.label == 'Load a real example user'][0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 2)                      # recommendations + retrieval
        history = set(at.session_state['history'])
        self.assertFalse(history & set(at.dataframe[1].value['title'].str.replace('Product ', '').astype(int)))

    def test_bad_index_folder_only_affects_the_retrieval_section(self):
        at = self.run_app(with_index=False)
        import streamlit as st
        st.cache_resource.clear()
        os.environ['ITEM_INDEX_DIR'] = str(Path(self.tmp.name) / 'no_such_index')
        at = AppTest.from_file(str(ROOT / 'app' / 'Recommendations.py'), default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[0].value), 10)                # recommendations still render
        self.assertTrue(any('not loaded' in c.value for c in at.caption))

    def test_text_query_without_sentence_transformers_falls_back(self):
        import sys
        saved = sys.modules.get('sentence_transformers', 'absent')
        sys.modules['sentence_transformers'] = None                    # makes "import sentence_transformers" fail
        try:
            at = self.run_app(with_index=True)
            [b for b in at.button if b.label == 'Load a real example user'][0].click().run()
            [t for t in at.text_input if t.key == 'retrieval_text'][0].set_value('gentle moisturizer').run()
            self.assertFalse(at.exception)
            self.assertTrue(any('sentence-transformers' in w.value for w in at.warning))
            self.assertEqual(len(at.dataframe), 2)                      # history-based fallback still shows items
        finally:
            if saved == 'absent':
                sys.modules.pop('sentence_transformers', None)
            else:
                sys.modules['sentence_transformers'] = saved

    def test_cold_start_shows_the_guardrail_note(self):
        at = self.run_app(with_index=False)
        self.assertTrue(any('popular' in c.value.lower() for c in at.caption))


if __name__ == '__main__':
    unittest.main()
