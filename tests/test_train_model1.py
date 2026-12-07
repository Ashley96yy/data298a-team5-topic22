import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.item_embeddings import digest, save_embeddings
from src.data.verified_embeddings import load_verified_embeddings
from src.data.profile_file import write_profile_file, read_profile_file
from src.models.text_sasrec import load_text_checkpoint
from src.models.distill import DistillLog
from src.training.train_model1 import (build_targets, check_optimizer, cold_profile_exclusions, cold_variant_inputs,
                                      make_schedule, synthetic_model1_smoke, targets_sha256, write_synthetic_profile)
from tests.test_evaluation import INFO, cold_frame, main_sequences, synthetic_data, write_cold_files


HAS_UMAP = importlib.util.find_spec('umap') is not None


class ColdStartVariantTests(unittest.TestCase):
    """Items 9 and 10 are cold; user 2's main history holds item 10, user 1 only lost a cold validation item."""

    def processed(self, tmp):
        write_cold_files(tmp, cold_frame(), [9, 10], INFO)
        names = ['cold_start/cold_items.npy', 'cold_start/cold_sequences.parquet', 'cold_start/cold_start_info.json']
        manifest = {'processed_files': {n: {'sha256': digest(Path(tmp) / n)} for n in names}}
        (Path(tmp) / 'manifest.json').write_text(json.dumps(manifest))
        return tmp

    def test_only_users_with_a_cold_product_in_their_main_history_lose_the_profile(self):
        np.testing.assert_array_equal(cold_profile_exclusions(main_sequences(), [9, 10]), [2])

    def test_inputs_use_the_cold_sequences_and_drop_only_those_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = synthetic_data(main_sequences())
            sequences, val_users, eval_data, profile_users, metadata = cold_variant_inputs(self.processed(tmp), data)
        self.assertEqual(list(sequences.train_items.iloc[2]), [3, 5, 6])          # cold item 10 removed
        np.testing.assert_array_equal(val_users, [0, 2, 3])                         # user 1 lost its validation case
        np.testing.assert_array_equal(profile_users, [0, 1, 3])
        self.assertEqual(metadata['variant'], 'cold_start')
        self.assertEqual(metadata['cold_profile_policy']['users_excluded'], 1)
        self.assertEqual(sorted(metadata['cold_files']), ['cold_start/cold_items.npy', 'cold_start/cold_sequences.parquet',
                                                         'cold_start/cold_start_info.json'])
        self.assertEqual(int(eval_data['sequences'].val_item.iloc[1]), -1)

    def test_changed_cold_files_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            processed = self.processed(tmp)
            np.save(Path(tmp) / 'cold_start/cold_items.npy', np.asarray([9], dtype=np.int32))
            with self.assertRaises(ValueError):
                cold_variant_inputs(processed, synthetic_data(main_sequences()))

    def test_cold_targets_cover_only_the_kept_users(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = synthetic_data(main_sequences())
            _, _, _, profile_users, _ = cold_variant_inputs(self.processed(tmp), data)
        profile = {'user_idx': np.arange(4), 'embeddings': np.random.default_rng(0).normal(size=(4, 6)), 'sha256': 'x'}
        targets, _ = build_targets(profile, 4, 2, users=profile_users)
        self.assertEqual(targets.valid.tolist(), [True, True, False, True])


class ScheduleTests(unittest.TestCase):
    def test_stage1_must_leave_room_for_stage2(self):
        self.assertEqual(make_schedule(0.6, 3, 10).selection_starts_at(), 4)
        for bad in (0, 10, 11, -1):
            with self.assertRaises(ValueError):
                make_schedule(0.6, bad, 10)


class OptimizerGuardTests(unittest.TestCase):
    def test_cli_optimizer_must_match_the_configured_one(self):
        check_optimizer({'optimizer': 'Adam'}, 'Adam')
        check_optimizer({}, 'AdamW')                                 # older configs do not declare an optimizer
        with self.assertRaises(ValueError):
            check_optimizer({'optimizer': 'Adam'}, 'AdamW')


class TargetTests(unittest.TestCase):
    def profile(self, n=30, d=12, seed=0):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'p.npz'
            write_profile_file(path, np.arange(n), np.random.default_rng(seed).normal(size=(n, d)), 'llm_profile', True)
            return read_profile_file(path)

    def test_targets_have_the_hidden_size_and_cover_the_profile_users(self):
        targets, _ = build_targets(self.profile(), n_users=40, n_components=8)
        self.assertEqual(tuple(targets.values.shape), (40, 8))
        self.assertEqual(int(targets.valid.sum()), 30)                               # users 30..39 have no profile

    def test_subset_of_users_only_keeps_those_rows(self):
        targets, _ = build_targets(self.profile(), 40, 8, users=np.arange(10))
        self.assertEqual(int(targets.valid.sum()), 10)

    def test_profile_user_outside_the_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            build_targets(self.profile(n=30), n_users=20, n_components=8)

    def test_hash_is_stable_and_changes_with_the_values(self):
        a, _ = build_targets(self.profile(seed=0), 40, 8)
        b, _ = build_targets(self.profile(seed=0), 40, 8)
        c, _ = build_targets(self.profile(seed=1), 40, 8)
        self.assertEqual(targets_sha256(a), targets_sha256(b))
        self.assertNotEqual(targets_sha256(a), targets_sha256(c))

    def test_unknown_reduction_is_rejected(self):
        with self.assertRaises(ValueError):
            build_targets(self.profile(), 40, 8, reduction='tsne')

    @unittest.skipUnless(HAS_UMAP, 'umap-learn is not installed')
    def test_umap_targets_have_the_hidden_size_cover_the_same_users_and_are_repeatable(self):
        a, reducer = build_targets(self.profile(), 40, 4, reduction='umap', umap_seed=3)
        b, _ = build_targets(self.profile(), 40, 4, reduction='umap', umap_seed=3)
        c, _ = build_targets(self.profile(), 40, 4, reduction='umap', umap_seed=4)
        self.assertEqual(tuple(a.values.shape), (40, 4))
        self.assertEqual(int(a.valid.sum()), 30)
        self.assertEqual(targets_sha256(a), targets_sha256(b))
        self.assertNotEqual(targets_sha256(a), targets_sha256(c))
        self.assertEqual(reducer.describe()['method'], 'umap_standardised')

    @unittest.skipUnless(HAS_UMAP, 'umap-learn is not installed')
    def test_umap_cache_gives_identical_targets_across_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'targets.npz'
            a, _ = build_targets(self.profile(), 40, 4, reduction='umap', reduced_cache=cache)
            b, _ = build_targets(self.profile(), 40, 4, reduction='umap', reduced_cache=cache)
            self.assertEqual(targets_sha256(a), targets_sha256(b))
            self.assertTrue(cache.exists())

    @unittest.skipUnless(HAS_UMAP, 'umap-learn is not installed')
    def test_umap_is_fit_on_the_selected_training_users_only(self):
        targets, reducer = build_targets(self.profile(n=40), 40, 4, users=np.arange(20), reduction='umap')
        self.assertEqual(int(targets.valid.sum()), 20)
        self.assertEqual(reducer.model_.embedding_.shape[0], 20)


class SmokeTests(unittest.TestCase):
    def test_synthetic_smoke_runs_end_to_end_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            summary = synthetic_model1_smoke(out)
            self.assertGreaterEqual(summary['best_epoch'], 3)                        # stage 1 is epochs 1-2: never selected
            meta = json.loads((out / 'run_config.json').read_text())['metadata']
            self.assertEqual(meta['distill_schedule']['stage1_epochs'], 2)
            self.assertEqual(meta['profile_source'], 'synthetic')
            self.assertEqual(len(meta['reduced_targets_sha256']), 64)
            self.assertEqual(meta['reduction']['fit_on'], 'training users only')
            options = json.loads((out / 'run_config.json').read_text())['trainer_options']
            self.assertEqual(options['selection_start_epoch'], 3)
            log = pd.read_csv(out / 'distill_log.csv')
            self.assertEqual(log['alpha'].tolist()[:2], [0.6, 0.6])
            self.assertTrue((log['alpha'].iloc[2:] == 0.0).all())
            self.assertTrue((out / 'best.pt').exists())

    def test_default_smoke_still_records_the_pca_reduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            synthetic_model1_smoke(Path(tmp) / 'run')
            meta = json.loads((Path(tmp) / 'run' / 'run_config.json').read_text())['metadata']
            self.assertEqual(meta['reduction'], {'method': 'pca_standardised', 'n_components': 16,
                                                 'fit_on': 'training users only'})

    @unittest.skipUnless(HAS_UMAP, 'umap-learn is not installed')
    def test_umap_smoke_runs_and_records_the_reduction_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            summary = synthetic_model1_smoke(out, reduction='umap')
            self.assertGreaterEqual(summary['best_epoch'], 3)
            meta = json.loads((out / 'run_config.json').read_text())['metadata']
            self.assertEqual(meta['reduction']['method'], 'umap_standardised')
            self.assertEqual(meta['reduction']['n_components'], 16)
            self.assertTrue(meta['reduction']['umap_learn_version'])
            self.assertEqual(len(meta['reduced_targets_sha256']), 64)


class ItemTextSmokeTests(unittest.TestCase):
    def test_text_student_trains_with_distillation_and_records_what_the_loaders_need(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            summary = synthetic_model1_smoke(out, item_text=True)
            self.assertGreaterEqual(summary['best_epoch'], 3)                        # same two-stage schedule as the plain student
            meta = json.loads((out / 'run_config.json').read_text())['metadata']
            self.assertEqual(meta['model_class'], 'TextSASRec')
            self.assertEqual(meta['text_architecture']['text_dimension'], 8)
            self.assertEqual(meta['profile_source'], 'synthetic')
            log = pd.read_csv(out / 'distill_log.csv')
            self.assertEqual(log['alpha'].tolist()[:2], [0.6, 0.6])
            model, checkpoint = load_text_checkpoint(out / 'best.pt')                # the loader the evaluator uses
            self.assertEqual(checkpoint['epoch'], summary['best_epoch'])
            self.assertTrue(torch.isfinite(model.next_item_scores(torch.tensor([[0, 0, 1, 2, 3]]))).all())

    def test_plain_smoke_is_not_marked_as_a_text_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            synthetic_model1_smoke(Path(tmp) / 'run')
            meta = json.loads((Path(tmp) / 'run' / 'run_config.json').read_text())['metadata']
            self.assertNotIn('model_class', meta)


class SmokeFlagTests(unittest.TestCase):
    def test_synthetic_smoke_refuses_item_text_embeddings(self):
        import contextlib, io
        from unittest.mock import patch
        from src.training import train_model1
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err:
            argv = ['train_model1', '--synthetic-smoke', '--output-dir', str(Path(tmp) / 'run'),
                    '--item-text-embeddings', str(Path(tmp) / 'does_not_exist')]
            with patch('sys.argv', argv), self.assertRaises(SystemExit) as raised:
                train_model1.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn('does not use --item-text-embeddings', err.getvalue())
            self.assertFalse((Path(tmp) / 'run').exists())             # nothing was trained


class VerifiedEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        pd.DataFrame({'item_idx': [1, 2, 3], 'item_text': ['a', 'b', 'c']}).to_parquet(self.root / 'item_text.parquet')
        (self.root / 'dataset_info.json').write_text(json.dumps({'n_items': 3}))
        names = ['item_text.parquet', 'dataset_info.json']
        (self.root / 'manifest.json').write_text(json.dumps({'processed_files': {n: {'sha256': digest(self.root / n)} for n in names}}))
        matrix = np.random.default_rng(0).normal(size=(4, 384)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix[0] = 0
        self.metadata = {'n_items': 3, 'manifest_sha256': digest(self.root / 'manifest.json'),
                         'verified_files': {n: digest(self.root / n) for n in names},
                         'model_id': 'sentence-transformers/all-MiniLM-L6-v2',
                         'revision': '1110a243fdf4706b3f48f1d95db1a4f5529b4d41', 'dimension': 384, 'pooling': 'mean',
                         'max_length': 256, 'encoder': 'minilm', 'normalize': True, 'encoded_items': 3,
                         'complete_catalog': True}
        self.matrix = matrix

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, name, metadata=None):
        save_embeddings(self.root / name, 'minilm', self.matrix, metadata or self.metadata)
        return self.root / name

    def test_matching_artifact_loads(self):
        vectors, metadata = load_verified_embeddings(self.root, self.save('ok'), 3)
        self.assertEqual(vectors.shape, (4, 384))
        self.assertEqual(metadata['encoder'], 'minilm')

    def test_changed_source_file_is_refused(self):
        directory = self.save('ok')
        pd.DataFrame({'item_idx': [1, 2, 3], 'item_text': ['a', 'b', 'changed']}).to_parquet(self.root / 'item_text.parquet')
        with self.assertRaisesRegex(ValueError, 'differs from the frozen|belongs to a different|Embedding source differs'):
            load_verified_embeddings(self.root, directory, 3)

    def test_artifact_recording_a_modified_source_is_refused_even_if_it_matches_the_disk(self):
        pd.DataFrame({'item_idx': [1, 2, 3], 'item_text': ['a', 'b', 'changed']}).to_parquet(self.root / 'item_text.parquet')
        forged = {**self.metadata, 'verified_files': {n: digest(self.root / n) for n in self.metadata['verified_files']}}
        directory = self.save('forged', forged)                       # artifact and disk agree, the frozen manifest does not
        with self.assertRaisesRegex(ValueError, 'different source than the frozen manifest'):
            load_verified_embeddings(self.root, directory, 3)

    def test_source_missing_from_the_frozen_manifest_is_refused(self):
        manifest = json.loads((self.root / 'manifest.json').read_text())
        del manifest['processed_files']['item_text.parquet']
        (self.root / 'manifest.json').write_text(json.dumps(manifest))
        metadata = {**self.metadata, 'manifest_sha256': digest(self.root / 'manifest.json')}
        with self.assertRaisesRegex(ValueError, 'no hash for embedding source'):
            load_verified_embeddings(self.root, self.save('nomanifest', metadata), 3)

    def test_artifact_must_record_both_source_files(self):
        metadata = {**self.metadata, 'verified_files': {'item_text.parquet': self.metadata['verified_files']['item_text.parquet']}}
        with self.assertRaisesRegex(ValueError, 'both verified source files'):
            load_verified_embeddings(self.root, self.save('partial', metadata), 3)

    def test_wrong_catalog_size_is_refused(self):
        with self.assertRaises(ValueError):
            load_verified_embeddings(self.root, self.save('ok'), 4)


class InterruptedRunTests(unittest.TestCase):
    """A failed or interrupted run must not lose the auxiliary (distillation) history of the epochs it finished."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.profile, self.first, self.second = root / 'profiles.npz', root / 'first', root / 'second'
        write_synthetic_profile(self.profile)

    def tearDown(self):
        self.tmp.cleanup()

    def fail_at(self, epoch):
        with self.assertRaises(Exception):
            synthetic_model1_smoke(self.first, fail_at_epoch=epoch, profile_path=self.profile)

    def test_a_failed_run_keeps_the_history_of_the_epochs_it_finished(self):
        self.fail_at(2)
        self.assertEqual(pd.read_csv(self.first / 'distill_log.csv')['epoch'].tolist(), [1, 2])   # epoch 2 trained, then validation failed
        self.assertEqual(torch.load(self.first / 'last.pt', weights_only=True)['epoch'], 1)     # the checkpoint is one epoch behind
        self.assertEqual(sorted(p.name for p in self.first.iterdir() if p.name.endswith('.tmp')), [])

    def test_a_resumed_run_has_the_complete_history_from_epoch_1(self):
        self.fail_at(2)
        first_log = pd.read_csv(self.first / 'distill_log.csv')
        summary = synthetic_model1_smoke(self.second, resume_from=self.first / 'last.pt', profile_path=self.profile)
        log = pd.read_csv(self.second / 'distill_log.csv')
        history = pd.read_csv(self.second / 'history.csv')
        self.assertEqual(log['epoch'].tolist(), [1, 2, 3, 4])
        self.assertEqual(log['epoch'].tolist(), history['epoch'].tolist())                       # same coverage as the trainer
        self.assertEqual(log['alpha'].tolist(), [0.6, 0.6, 0.0, 0.0])
        self.assertAlmostEqual(log.loc[0, 'recommendation_loss'], first_log.loc[0, 'recommendation_loss'], places=9)
        self.assertAlmostEqual(log.loc[0, 'distill_loss'], first_log.loc[0, 'distill_loss'], places=9)
        self.assertFalse((self.second / 'distill_log_resumed.csv').exists())
        self.assertGreaterEqual(summary['best_epoch'], 3)

    def test_the_epoch_that_will_be_trained_again_is_not_carried_over_twice(self):
        self.fail_at(3)                                                                          # checkpoint at epoch 2, log has 1, 2, 3
        self.assertEqual(pd.read_csv(self.first / 'distill_log.csv')['epoch'].tolist(), [1, 2, 3])
        synthetic_model1_smoke(self.second, resume_from=self.first / 'last.pt', profile_path=self.profile)
        self.assertEqual(pd.read_csv(self.second / 'distill_log.csv')['epoch'].tolist(), [1, 2, 3, 4])

    def test_resume_is_refused_without_the_previous_log(self):
        self.fail_at(2)
        (self.first / 'distill_log.csv').unlink()
        with self.assertRaises(ValueError):
            synthetic_model1_smoke(self.second, resume_from=self.first / 'last.pt', profile_path=self.profile)
        self.assertFalse((self.second / 'distill_log.csv').exists())

    def test_resume_is_refused_when_the_previous_log_does_not_cover_the_finished_epochs(self):
        self.fail_at(3)
        incomplete = DistillLog(self.first / 'distill_log.csv')
        incomplete.append({'epoch': 2, 'alpha': 0.6, 'recommendation_loss': 1.0, 'distill_loss': 1.0})   # epoch 1 missing
        with self.assertRaises(ValueError):
            synthetic_model1_smoke(self.second, resume_from=self.first / 'last.pt', profile_path=self.profile)


if __name__ == '__main__':
    unittest.main()
