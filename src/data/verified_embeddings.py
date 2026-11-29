"""Training-time check of an item-text embedding artifact against the current frozen dataset.

Kept apart from src.data.item_embeddings, whose bytes are pinned in the Colab encoding notebook.
"""
from pathlib import Path

from src.data.item_embeddings import digest, load_embeddings


def load_verified_embeddings(processed, directory, n_items):
    """load_embeddings plus the checks a training run needs: the artifact belongs to the current frozen dataset, and the two
    source files it was built from (dataset_info.json, item_text.parquet) still hash to what the artifact recorded."""
    processed = Path(processed)
    vectors, metadata = load_embeddings(directory, manifest_sha256=digest(processed / 'manifest.json'), n_items=n_items)
    if set(metadata['verified_files']) != {'dataset_info.json', 'item_text.parquet'}:
        raise ValueError('Embedding artifact must record both verified source files')
    for name, expected_hash in metadata['verified_files'].items():
        if digest(processed / name) != expected_hash:
            raise ValueError('Embedding source differs from current frozen input: ' + name)
    return vectors, metadata
