"""Reductions of profile embeddings to the student's hidden size for Model 1: PCA (default) or UMAP.

Kept apart from distill.py on purpose: the item-text Colab notebook pins distill.py byte for byte (see
tests/test_item_text_notebook.py), and adding an optional reducer must not change code that earlier runs pinned.
PCA is exactly PCAReducer from distill.py; only fit_transform and describe are added here. Both reducers are fit on
TRAINING-user profile embeddings only (leakage rule) and standardised per dimension.
"""
import json
from pathlib import Path

import numpy as np

from src.models.distill import PCAReducer


class StandardisedPCA(PCAReducer):
    """PCAReducer with the same interface as UMAPReducer. Numerically identical to PCAReducer."""

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def describe(self):
        """What is recorded in the run metadata (kept identical to the entry written before UMAP existed)."""
        return {'method': 'pca_standardised', 'n_components': self.n_components, 'fit_on': 'training users only'}


class UMAPReducer:
    """UMAP (McInnes et al., 2018) reduction of profile embeddings. Fit on training-user profile embeddings only.

    [decision] The paper names UMAP but the settings below are ours: n_neighbors 15 and min_dist 0.1 (the library
    defaults), cosine distance (the profile embeddings are L2-normalised), and a fixed random_state, which also makes
    the fit single-threaded and repeatable. compatibility_layout=True keeps the long-established 0.5.x algorithm;
    umap-learn 0.6 warns that its default will change, so the choice is pinned and recorded. The output is centred and
    scaled per dimension, like the PCA targets.

    The training users' targets must come from fit_transform(): UMAP's own embedding of the fitted points.
    transform() maps new points approximately and is not what the targets use. UMAP is not a linear map, so unlike PCA
    its output for a user depends on which other users were in the fit.
    """

    def __init__(self, n_components, seed=42, n_neighbors=15, min_dist=0.1, metric='cosine', eps=1e-8):
        self.n_components, self.seed, self.n_neighbors = int(n_components), int(seed), int(n_neighbors)
        self.min_dist, self.metric, self.eps = float(min_dist), str(metric), float(eps)
        self.model_ = self.mean_ = self.scale_ = None
        self.version_ = None

    def fit_transform(self, X):
        try:
            import umap
        except ImportError as error:
            raise ImportError('UMAP needs the umap-learn package: pip install -r requirements-umap.txt') from error
        X = PCAReducer._checked(X, 'X')
        if X.ndim != 2:
            raise ValueError('X must be (n_users, d)')
        if X.shape[0] <= max(self.n_neighbors, self.n_components + 1):
            raise ValueError(f'UMAP needs more users than n_neighbors ({self.n_neighbors}) and n_components + 1 '
                             f'({self.n_components + 1}); got {X.shape[0]}')
        model = umap.UMAP(n_components=self.n_components, n_neighbors=self.n_neighbors, min_dist=self.min_dist,
                          metric=self.metric, random_state=self.seed, n_jobs=1,
                          compatibility_layout=True)
        Z = np.asarray(model.fit_transform(X), dtype=np.float64)
        if not np.isfinite(Z).all():
            raise FloatingPointError('non-finite values after UMAP')
        self.model_, self.version_ = model, umap.__version__
        self.mean_, self.scale_ = Z.mean(axis=0), Z.std(axis=0) + self.eps
        return ((Z - self.mean_) / self.scale_).astype(np.float32)

    def fit(self, X):
        self.fit_transform(X)
        return self

    @staticmethod
    def installed_version():
        """Version of the umap-learn package installed now (what a fit made in this process would use)."""
        try:
            import umap
        except ImportError as error:
            raise ImportError('UMAP needs the umap-learn package: pip install -r requirements-umap.txt') from error
        return str(umap.__version__)

    def transform(self, X):
        if self.model_ is None:
            raise RuntimeError('fit the reducer first')
        Z = np.asarray(self.model_.transform(PCAReducer._checked(X, 'X')), dtype=np.float64)
        if not np.isfinite(Z).all():
            raise FloatingPointError('non-finite values after UMAP transform')
        return ((Z - self.mean_) / self.scale_).astype(np.float32)

    def describe(self):
        return {'method': 'umap_standardised', 'n_components': self.n_components, 'n_neighbors': self.n_neighbors,
                'min_dist': self.min_dist, 'metric': self.metric, 'seed': self.seed, 'compatibility_layout': True,
                'umap_learn_version': self.version_,
                'fit_on': 'training users only', 'targets_from': 'fit_transform of the training users'}


def make_reducer(name, n_components, umap_seed=42):
    if name == 'pca':
        return StandardisedPCA(n_components)
    if name == 'umap':
        return UMAPReducer(n_components, seed=umap_seed)
    raise ValueError(f"unknown reduction {name!r}; choose 'pca' or 'umap'")


def reduce_with_cache(reducer, user_idx, embeddings, profile_sha256, cache_path):
    """fit_transform, or reuse the targets saved by an earlier run, so that every seed trains on identical targets.

    UMAP is not exactly repeatable on the full data even with a fixed random_state (the nearest-neighbour search varies
    between fits), so the first run saves its reduced targets and later runs load them. The cache is refused unless it
    came from the same profile file (SHA-256), the same users, the same settings and the same library version.
    PCA needs no cache: it is exact.
    """
    cache_path = Path(cache_path)
    if cache_path.suffix != '.npz':  # np.savez appends .npz; check and write the same file name
        cache_path = cache_path.with_name(cache_path.name + '.npz')
    key = {'profile_sha256': profile_sha256, **{k: v for k, v in reducer.describe().items() if k != 'umap_learn_version'}}
    key['n_users'] = int(len(user_idx))
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as saved:
            saved_key = json.loads(str(saved['key']))
            if saved_key != key:
                raise ValueError(f'targets cache {cache_path} was made with other settings or another profile file; '
                                 'delete it or use another path')
            if not np.array_equal(saved['user_idx'], user_idx):
                raise ValueError(f'targets cache {cache_path} covers different users')
            saved_version, installed = str(saved['umap_learn_version']), reducer.installed_version()
            if saved_version != installed:
                raise ValueError(f'targets cache {cache_path} was made with umap-learn {saved_version} but {installed} is '
                                 'installed; install the same version or delete the cache and refit')
            reducer.version_ = saved_version
            return saved['values'].astype(np.float32)
    values = reducer.fit_transform(embeddings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, key=json.dumps(key, sort_keys=True), user_idx=np.asarray(user_idx), values=values,
             umap_learn_version=str(reducer.version_))
    return values
