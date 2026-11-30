"""Training-time check of an item-text embedding artifact against the current frozen dataset.

Kept apart from src.data.item_embeddings, whose bytes are pinned in the Colab encoding notebook.
"""
import hashlib
import json
from pathlib import Path

from src.data.item_embeddings import digest, load_embeddings


def load_verified_embeddings(processed, directory, n_items):
    """load_embeddings plus the checks a training run needs. The frozen manifest is the authority: the artifact must belong
    to this manifest, the two source files it was built from (dataset_info.json, item_text.parquet) must be recorded in the
    manifest, the artifact must record the same hashes, and the files on disk must still have them. An artifact that records
    the hash of a modified source file is refused even though it matches the file on disk."""
    processed = Path(processed)
    manifest_bytes = (processed / 'manifest.json').read_bytes()           # hashed and parsed from the same bytes
    vectors, metadata = load_embeddings(directory, manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), n_items=n_items)
    if set(metadata['verified_files']) != {'dataset_info.json', 'item_text.parquet'}:
        raise ValueError('Embedding artifact must record both verified source files')
    frozen = json.loads(manifest_bytes).get('processed_files') or {}
    for name, recorded in metadata['verified_files'].items():
        expected = (frozen.get(name) or {}).get('sha256')
        if not expected:
            raise ValueError('Frozen manifest has no hash for embedding source: ' + name)
        if recorded != expected:
            raise ValueError('Embedding artifact records a different source than the frozen manifest: ' + name)
        if digest(processed / name) != expected:
            raise ValueError('Embedding source differs from the frozen manifest: ' + name)
    return vectors, metadata
