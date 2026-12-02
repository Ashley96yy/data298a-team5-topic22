"""Optional, inference-only SASRec adapter for the demo's register(name, fn) API."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from src.serving.recommend import ARTIFACT_FILES, file_sha256


class SASRecScorer:
    """Load a trusted checkpoint only after verifying its hash and frozen catalog.

    No LLM, training or test evaluation is performed. PyTorch is imported only
    when this optional adapter is used, keeping the baseline demo lightweight.
    """

    def __init__(self, checkpoint_path, artifacts_dir, expected_sha256, *, device='cpu', model1=False):
        import torch
        from src.models.sasrec import SASRec

        checkpoint_path, artifacts_dir = Path(checkpoint_path), Path(artifacts_dir)
        if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
                or any(c not in '0123456789abcdef' for c in expected_sha256)):
            raise ValueError('Provide the independently verified checkpoint SHA-256')
        checkpoint_bytes = checkpoint_path.read_bytes()
        if hashlib.sha256(checkpoint_bytes).hexdigest() != expected_sha256:
            raise ValueError('SASRec checkpoint checksum mismatch')
        manifest = json.loads((artifacts_dir / 'artifact_manifest.json').read_text())
        if manifest.get('schema_version') != 1 or not manifest.get('source_manifest_sha256'):
            raise ValueError('Rebuild demo artifacts from the frozen processed manifest')
        for name in ARTIFACT_FILES:
            if file_sha256(artifacts_dir / name) != manifest['artifact_files'].get(name):
                raise ValueError(f'Demo artifact checksum mismatch: {name}')
        checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=True)
        metadata = checkpoint['metadata']
        if model1 and metadata.get('purpose') != 'model1_profile_distillation':
            raise ValueError('Model 1 requires a profile-distilled checkpoint')
        if (metadata.get('manifest_sha256') != manifest['source_manifest_sha256']
                or any(metadata.get('verified_files', {}).get(name) != value
                       for name, value in manifest['source_files'].items()
                       if name == 'sequences.parquet')):
            raise ValueError('Checkpoint and demo artifacts use different frozen data')
        if checkpoint.get('schema_version') != 1 or checkpoint.get('epoch', 0) < 1:
            raise ValueError('Expected a completed project best.pt checkpoint')
        if not np.isfinite(checkpoint.get('validation_NDCG@10', float('nan'))):
            raise ValueError('Checkpoint is missing its validation score')
        self.n_items, self.max_len = manifest['n_items'], metadata['max_seq_len']
        if type(self.n_items) is not int or self.n_items < 1 or type(self.max_len) is not int or self.max_len < 1:
            raise ValueError('Invalid catalog size or sequence length')
        hyper = metadata['model_hyperparameters']
        self.device = torch.device(device)
        shape = dict(max_len=self.max_len, hidden_size=hyper['hidden_size'],
                     dropout=hyper['dropout'], num_heads=metadata['model_heads'],
                     num_layers=metadata['model_layers'])
        if model1 and metadata.get('model_class') == 'TextSASRec':
            from src.models.text_sasrec import TextSASRec
            architecture = metadata['text_architecture']
            text = checkpoint['model']['item_embedding.text']
            expected = dict(n_items=self.n_items, **shape)
            if (any(architecture.get(k) != v for k, v in expected.items())
                    or tuple(text.shape) != (self.n_items + 1, architecture['text_dimension'])):
                raise ValueError('Model 1 text architecture does not match checkpoint metadata')
            self.model = TextSASRec(self.n_items, text.numpy(), **shape)
        else:
            if model1 and metadata.get('model_class', 'SASRec') != 'SASRec':
                raise ValueError('Unsupported Model 1 architecture')
            self.model = SASRec(self.n_items, **shape)
        self.model.load_state_dict(checkpoint['model'], strict=True)
        self.model.to(self.device).eval()
        if any(not torch.isfinite(p).all() for p in self.model.state_dict().values()):
            raise ValueError('Nonfinite checkpoint parameters')
        self.checkpoint_sha256 = expected_sha256
        self.best_epoch = checkpoint['epoch']

    def __call__(self, history):
        import torch

        if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
               or not 1 <= i <= self.n_items for i in history):
            raise ValueError('History must contain integer item IDs from this catalog')
        history = list(history)[-self.max_len:]
        tokens = torch.zeros((1, self.max_len), dtype=torch.long, device=self.device)
        if history:
            tokens[0, -len(history):] = torch.tensor(history, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            scores = self.model.next_item_scores(tokens)[0]
        if scores.shape != (self.n_items + 1,) or not torch.isfinite(scores).all():
            raise ValueError('Invalid SASRec score vector')
        return scores.cpu().numpy()


def register_sasrec(recommender, checkpoint_path, expected_sha256, artifacts_dir, *, device='cpu'):
    """Register a scorer after all loading and provenance checks succeed."""
    scorer = SASRecScorer(checkpoint_path, artifacts_dir, expected_sha256, device=device)
    if scorer.n_items != recommender.n_items:
        raise ValueError('SASRec catalog size does not match the recommender')
    recommender.register('sasrec', scorer)
    return scorer


def register_model1(recommender, checkpoint_path, expected_sha256, artifacts_dir, *, device='cpu'):
    """Serve the distilled student; profiles and an LLM are not needed at inference."""
    scorer = SASRecScorer(checkpoint_path, artifacts_dir, expected_sha256, device=device, model1=True)
    if scorer.n_items != recommender.n_items:
        raise ValueError('Model 1 catalog size does not match the recommender')
    recommender.register('model1', scorer)
    return scorer
