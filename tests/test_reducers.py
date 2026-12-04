import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.models.distill import PCAReducer
from src.models.reducers import StandardisedPCA, UMAPReducer, make_reducer, reduce_with_cache

HAS_UMAP = importlib.util.find_spec('umap') is not None


def clustered(n=80, d=12, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(4, d)) * 3
    return centres[rng.integers(0, 4, n)] + rng.normal(size=(n, d))


class ReducerFactoryTests(unittest.TestCase):
    def test_factory_returns_the_requested_reducer_and_rejects_unknown_names(self):
        self.assertIsInstance(make_reducer('pca', 4), PCAReducer)
        self.assertIsInstance(make_reducer('umap', 4, 7), UMAPReducer)
        with self.assertRaises(ValueError):
            make_reducer('tsne', 4)

    def test_pca_fit_transform_equals_fit_then_transform_and_describes_itself_as_before(self):
        X = clustered()
        self.assertTrue(np.array_equal(StandardisedPCA(4).fit_transform(X), PCAReducer(4).fit(X).transform(X)))
        self.assertEqual(StandardisedPCA(4).describe(),
                         {'method': 'pca_standardised', 'n_components': 4, 'fit_on': 'training users only'})

    def test_umap_input_checks_do_not_need_the_library_to_pass_or_fail_clearly(self):
        reducer = UMAPReducer(3)
        with self.assertRaises(RuntimeError):
            reducer.transform(clustered())                       # not fitted (raised before the library is needed)


@unittest.skipUnless(HAS_UMAP, 'umap-learn is not installed (pip install -r requirements-umap.txt)')
class UMAPReducerTests(unittest.TestCase):
    def test_same_seed_gives_identical_standardised_targets_and_another_seed_differs(self):
        X = clustered()
        a, b = UMAPReducer(3, seed=1).fit_transform(X), UMAPReducer(3, seed=1).fit_transform(X)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(a.shape, (80, 3))
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.allclose(a.mean(axis=0), 0.0, atol=1e-4))
        self.assertTrue(np.allclose(a.std(axis=0), 1.0, atol=1e-3))
        self.assertFalse(np.allclose(a, UMAPReducer(3, seed=2).fit_transform(X)))

    def test_clusters_stay_together(self):
        rng = np.random.default_rng(0)
        centres = rng.normal(size=(2, 12)) * 8
        labels = np.repeat([0, 1], 40)
        X = centres[labels] + rng.normal(size=(80, 12))
        Z = UMAPReducer(2, seed=0).fit_transform(X)
        gap = np.linalg.norm(Z[labels == 0].mean(0) - Z[labels == 1].mean(0))
        spread = max(Z[labels == 0].std(0).max(), Z[labels == 1].std(0).max())
        self.assertGreater(gap, 2 * spread)

    def test_transform_maps_new_users_with_the_same_scale(self):
        X = clustered()
        reducer = UMAPReducer(3, seed=0).fit(X)
        new = reducer.transform(clustered(n=6, seed=5))
        self.assertEqual(new.shape, (6, 3))
        self.assertTrue(np.isfinite(new).all())

    def test_bad_inputs_are_rejected(self):
        X = clustered()
        with self.assertRaises(ValueError):
            UMAPReducer(3).fit(np.where(np.arange(X.size).reshape(X.shape) == 7, np.nan, X))
        with self.assertRaises(ValueError):
            UMAPReducer(3).fit(clustered(n=15))                  # not more users than n_neighbors
        with self.assertRaises(ValueError):
            UMAPReducer(3).fit(X[0])                             # not a matrix

    def test_describe_records_every_setting_and_the_library_version(self):
        reducer = UMAPReducer(3, seed=9).fit(clustered())
        info = reducer.describe()
        self.assertEqual((info['method'], info['seed'], info['n_neighbors'], info['min_dist'], info['metric']),
                         ('umap_standardised', 9, 15, 0.1, 'cosine'))
        self.assertTrue(info['umap_learn_version'])
        self.assertEqual(info['fit_on'], 'training users only')


@unittest.skipUnless(HAS_UMAP, 'umap-learn is not installed (pip install -r requirements-umap.txt)')
class TargetsCacheTests(unittest.TestCase):
    def setUp(self):
        self.X = clustered()
        self.users = np.arange(len(self.X))
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / 'sub' / 'umap_targets.npz'

    def tearDown(self):
        self.dir.cleanup()

    def test_second_call_loads_identical_targets_without_refitting(self):
        first = reduce_with_cache(UMAPReducer(3, seed=1), self.users, self.X, 'sha-a', self.path)
        again = UMAPReducer(3, seed=1)
        with mock.patch.object(UMAPReducer, 'fit_transform', side_effect=AssertionError('refit')):
            second = reduce_with_cache(again, self.users, self.X, 'sha-a', self.path)
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(again.describe()['umap_learn_version'])

    def test_cache_from_another_profile_or_settings_or_users_is_refused(self):
        reduce_with_cache(UMAPReducer(3, seed=1), self.users, self.X, 'sha-a', self.path)
        with self.assertRaises(ValueError):
            reduce_with_cache(UMAPReducer(3, seed=1), self.users, self.X, 'sha-b', self.path)
        with self.assertRaises(ValueError):
            reduce_with_cache(UMAPReducer(3, seed=2), self.users, self.X, 'sha-a', self.path)
        with self.assertRaises(ValueError):
            reduce_with_cache(UMAPReducer(3, seed=1), self.users[:-1], self.X[:-1], 'sha-a', self.path)

    def test_cache_made_with_another_umap_version_is_refused(self):
        reduce_with_cache(UMAPReducer(3, seed=1), self.users, self.X, 'sha-a', self.path)
        with mock.patch.object(UMAPReducer, 'installed_version', return_value='0.0.0'):
            with self.assertRaises(ValueError) as caught:
                reduce_with_cache(UMAPReducer(3, seed=1), self.users, self.X, 'sha-a', self.path)
        self.assertIn('0.0.0', str(caught.exception))

    def test_cache_path_without_npz_suffix_is_found_on_the_next_run(self):
        bare = Path(self.dir.name) / 'sub' / 'umap_targets'
        first = reduce_with_cache(UMAPReducer(3, seed=1), self.users, self.X, 'sha-a', bare)
        self.assertTrue(bare.with_name('umap_targets.npz').exists())
        with mock.patch.object(UMAPReducer, 'fit_transform', side_effect=AssertionError('refit')):
            second = reduce_with_cache(UMAPReducer(3, seed=1), self.users, self.X, 'sha-a', bare)
        self.assertTrue(np.array_equal(first, second))


if __name__ == '__main__':
    unittest.main()
