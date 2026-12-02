"""Distilled student serving: synthetic checkpoints, never benchmark evidence."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests import test_serving_sasrec as fixtures
from src.models.text_sasrec import TextSASRec
from src.serving.recommend import Recommender, file_sha256
from src.serving.sasrec import register_model1


class Model1ServingTests(unittest.TestCase):
    setUp = fixtures.SASRecServingTests.setUp
    tearDown = fixtures.SASRecServingTests.tearDown

    def prepare(self, text=False):
        self.payload['metadata']['purpose'] = 'model1_profile_distillation'
        if text:
            vectors = np.random.default_rng(42).normal(size=(9, 3)).astype('float32')
            vectors[0] = 0
            self.model = TextSASRec(8, vectors, max_len=5, hidden_size=8,
                                   num_heads=2, num_layers=1, dropout=0.2).eval()
            with torch.no_grad():
                self.model.item_embedding.projection.weight.fill_(0.05)
            self.payload['model'] = self.model.state_dict()
            self.payload['metadata'].update(model_class='TextSASRec', text_architecture=self.model.architecture)
        torch.save(self.payload, self.checkpoint)

    def register(self):
        rec = Recommender(self.artifacts)
        scorer = register_model1(rec, self.checkpoint, file_sha256(self.checkpoint), self.artifacts)
        return rec, scorer

    def test_plain_and_text_students_match_training_scores_and_mask_history(self):
        for text in (False, True):
            with self.subTest(text=text):
                self.prepare(text)
                rec, scorer = self.register()
                with torch.inference_mode():
                    expected = self.model.next_item_scores(torch.tensor([[0, 0, 1, 2, 3]]))[0].numpy()
                np.testing.assert_array_equal(scorer([1, 2, 3]), expected)
                result = rec.recommend([1, 2, 3], 'model1', k=3)
                self.assertEqual(len(result), 3)
                self.assertFalse(set(result.item_idx) & {0, 1, 2, 3})

    def test_checkpoint_replacement_after_hash_does_not_change_loaded_weights(self):
        self.prepare()
        original_load = torch.load
        def replace_then_load(source, **kwargs):
            self.checkpoint.write_bytes(b'concurrent replacement')
            return original_load(source, **kwargs)
        with patch('torch.load', side_effect=replace_then_load):
            rec, scorer = self.register()
        self.assertEqual(len(rec.recommend([1, 2, 3], 'model1', k=3)), 3)
        self.assertEqual(scorer.best_epoch, 2)

    def test_model0_cannot_be_labelled_model1(self):
        with self.assertRaisesRegex(ValueError, 'profile-distilled'):
            self.register()

    def test_inconsistent_text_architecture_rejected(self):
        self.prepare(True)
        self.payload['metadata']['text_architecture']['max_len'] = 6
        torch.save(self.payload, self.checkpoint)
        with self.assertRaisesRegex(ValueError, 'architecture'):
            self.register()

    def test_nonfinite_text_buffer_rejected(self):
        self.prepare(True)
        self.payload['model']['item_embedding.text'][1, 0] = float('nan')
        torch.save(self.payload, self.checkpoint)
        with self.assertRaises(ValueError):
            self.register()

    def test_changed_frozen_data_rejected(self):
        self.prepare()
        self.payload['metadata']['manifest_sha256'] = 'different'
        torch.save(self.payload, self.checkpoint)
        with self.assertRaisesRegex(ValueError, 'different frozen data'):
            self.register()

    def test_streamlit_selects_model1_and_serves_live(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        self.prepare(True)
        settings = {'DEMO_ARTIFACTS': str(self.artifacts), 'MODEL1_CHECKPOINT': str(self.checkpoint),
                    'MODEL1_CHECKPOINT_SHA256': file_sha256(self.checkpoint),
                    'SASREC_CHECKPOINT': '', 'SASREC_CHECKPOINT_SHA256': ''}
        with patch.dict(os.environ, settings):
            st.cache_resource.clear()
            try:
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app/Recommendations.py'),
                                        default_timeout=60).run()
                self.assertFalse(app.exception)
                app.radio[0].set_value('model1')
                app.slider[0].set_value(3)
                [b for b in app.button if b.label == 'Load a real example user'][0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.dataframe[0].value), 3)
                self.assertTrue(any('Method: model1' in c.value for c in app.caption))
            finally:
                st.cache_resource.clear()


if __name__ == '__main__':
    unittest.main()
