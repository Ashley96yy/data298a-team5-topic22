"""Model 1 entry point: ONE configuration and ONE seed of the LLM-distilled SASRec student.

Same data, model, validator, trainer and 8-configuration grid as Model 0 (src.training.train). The additions are the
frozen per-user profile targets, the two-stage distillation schedule (src.models.distill) and the trainer hook from PR #11.

    python -m src.training.train_model1 --config configs/config.json --grid-index 7 --seed 42 --optimizer Adam \
        --device cuda --targets profiles.npz --alpha 0.6 --stage1-epochs 20 --output-dir results/model1/g7_s42_a0.6_e20

(alpha and stage-1 length above are placeholders until the team decides them.) Profile file format: src/data/profile_file.py.
Add --item-text-embeddings DIR to train the student as a TextSASRec (frozen item-text vectors fused into the item embedding,
src.models.text_sasrec) instead of a plain SASRec; the distillation is unchanged. DIR is an artifact written by
src.data.item_embeddings and is checked against the frozen dataset before training.
Smoke test of the plumbing on synthetic data only (never a result):   --synthetic-smoke --output-dir /tmp/m1_smoke

Add --cold-start-variant to train on the cold-start variant of notebook 05 (cold products removed from every training
sequence, cold validation targets blanked), for the cold-start row of docs/metrics_commitment.md. The profiles were
written from the main training histories, so a user whose main history contains a cold product could carry it in the
profile. Those users get no distillation target (recommendation loss only), and the reducer is fit on the remaining
users. Item text of cold products is kept: product text exists for a new product before anyone buys it.
"""
import argparse
import hashlib
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.verified_embeddings import load_verified_embeddings
from src.data.profile_file import read_profile_file, write_profile_file
from src.data.sequence_dataset import make_dataloaders
from src.models.distill import DistillLog, DistillSchedule, ProfileTargets, make_epoch_fn
from src.models.reducers import make_reducer, reduce_with_cache
from src.models.sasrec import SASRec
from src.models.text_sasrec import TextSASRec
from src.training.integration_check import digest, load_verified_data
from src.training.train import TIE_POLICY, code_provenance, resolve_config
from src.training.trainer import TrainingSettings, fit, make_shared_validator, seed_everything

ROOT = Path(__file__).resolve().parents[2]


def cold_profile_exclusions(main_sequences, cold_items):
    """Users whose MAIN training history contains a cold product: their profile could describe it."""
    cold = set(int(i) for i in cold_items)
    has_cold = main_sequences.train_items.apply(lambda items: any(int(i) in cold for i in items))
    return np.sort(main_sequences.user_idx[has_cold].to_numpy())


def cold_variant_inputs(processed_dir, data, limit_train_users=None, limit_val_users=None):
    """Training sequences, validation users, validator data and metadata for the cold-start variant."""
    from src.evaluation import cold_start_data as cold
    from src.evaluation.common import COLD_FILES, verify_files

    cold_hashes = verify_files(Path(processed_dir), COLD_FILES)
    variant = cold.load_cold_variant(processed_dir, data)
    frame = variant['frame'][cold.COLUMNS]
    sequences = frame.iloc[:limit_train_users] if limit_train_users else frame
    val_users = cold.validation_users(frame)[:limit_val_users]
    excluded = cold_profile_exclusions(data['sequences'], variant['cold_items'])
    profile_users = np.setdiff1d(sequences.user_idx.to_numpy(), excluded)
    metadata = {'variant': 'cold_start', 'cold_files': cold_hashes,
                'cold_profile_policy': {
                    'rule': 'no distillation target for users whose main training history contains a cold product',
                    'users_excluded': int(len(excluded)),
                    'excluded_users_sha256': hashlib.sha256(excluded.astype(np.int64).tobytes()).hexdigest()}}
    return sequences, val_users, {**data, 'sequences': frame}, profile_users, metadata


def release_mps_cache_after(validate):
    """Free PyTorch's cached Apple-GPU memory after each full-catalog validation. Memory only, no change to any value:
    on a 16 GB Mac the validation cache otherwise leaves too little room for the next training epoch."""
    def wrapped(model):
        try:
            return validate(model)
        finally:
            torch.mps.empty_cache()
    return wrapped


def check_optimizer(training, optimizer):
    """Same guard as src.training.train: the CLI optimizer must equal the configured one (older configs may omit it)."""
    if training.get('optimizer', optimizer) != optimizer:
        raise ValueError('CLI optimizer differs from configured optimizer')


def make_schedule(alpha, stage1_epochs, epochs, use_beta=True):
    """Stage 1 must exist and must leave at least one epoch for stage 2 (otherwise nothing could be selected)."""
    if type(stage1_epochs) is not int or not 1 <= stage1_epochs < epochs:
        raise ValueError(f'--stage1-epochs must be an integer in [1, epochs - 1] (epochs = {epochs})')
    return DistillSchedule(alpha=alpha, stage1_epochs=stage1_epochs, use_beta=use_beta)


def text_model_metadata(model, embedding_metadata):
    """What the checkpoint loader (load_text_checkpoint) and the test evaluator read back for a TextSASRec run."""
    return {'model_class': 'TextSASRec', 'text_architecture': model.architecture,
            'text_fusion': 'ID plus bias-free projected frozen text; tied input/output',
            'projection_initialization': 'zeros', 'embedding_artifact': embedding_metadata}


def build_targets(profile, n_users, n_components, users=None, reduction='pca', umap_seed=42, reduced_cache=None):
    """PCA (default) or UMAP fit on the (training-user) profile embeddings only, then one frozen target row per user
    with a profile."""
    user_idx, embeddings = profile['user_idx'], profile['embeddings']
    if user_idx.max() >= n_users:
        raise ValueError('profile file has a user_idx outside the dataset')
    if users is not None:
        keep = np.isin(user_idx, users)
        user_idx, embeddings = user_idx[keep], embeddings[keep]
    if len(user_idx) == 0:
        raise ValueError('no profile rows for the selected training users')
    reducer = make_reducer(reduction, n_components, umap_seed)
    if reduced_cache and reduction == 'umap':
        reduced = reduce_with_cache(reducer, user_idx, embeddings, profile['sha256'], reduced_cache)
    else:
        reduced = reducer.fit_transform(embeddings)
    targets = ProfileTargets.from_arrays(n_users, user_idx, reduced)
    return targets, reducer


def targets_sha256(targets):
    h = hashlib.sha256()
    h.update(targets.values.numpy().tobytes())
    h.update(targets.valid.numpy().tobytes())
    return h.hexdigest()


def distill_metadata(profile, targets, schedule, n_components, reducer=None):
    return {
        'distill_schedule': asdict(schedule),
        'profile_file_sha256': profile['sha256'],
        'profile_source': profile['source'],
        'profile_rows': int(len(profile['user_idx'])),
        'users_with_target': int(targets.valid.sum()),
        'reduction': (reducer.describe() if reducer is not None else
                      {'method': 'pca_standardised', 'n_components': n_components, 'fit_on': 'training users only'}),
        'reduced_targets_sha256': targets_sha256(targets),
        'distill_source_sha256': digest(ROOT / 'src/models/distill.py'),
        'train_model1_sha256': digest(Path(__file__).resolve()),
    }


def previous_log_rows(resume_from):
    """History to carry into a resumed run: the previous run's distillation log up to the checkpoint's epoch.

    Rows after the checkpoint epoch belong to epochs that will be trained again, so they are dropped. A missing or
    incomplete log is an error: a resumed run must not silently lose the auxiliary history of the finished epochs.
    """
    checkpoint = torch.load(resume_from, map_location='cpu', weights_only=True)
    done = int(checkpoint['epoch'])
    path = Path(resume_from).parent / 'distill_log.csv'
    if not path.exists():
        raise ValueError(f'Cannot resume: {path} is missing; it holds the distillation history of epochs 1 to {done}')
    rows = [row for row in DistillLog.read(path) if row['epoch'] <= done]
    if [row['epoch'] for row in rows] != list(range(1, done + 1)):
        raise ValueError(f'Cannot resume: {path} does not cover epochs 1 to {done} exactly')
    return rows


def run_distilled(model, loaders, validate, settings, output_dir, metadata, targets, schedule, resume_from=None):
    """Train with the distillation hook. distill_log.csv is written after every epoch, so a failed or interrupted run keeps
    the history of the epochs it finished. A resumed run starts from the previous log's rows up to the checkpoint epoch,
    so its distill_log.csv covers the whole run (epochs 1 to the last one), as the trainer's history.csv does."""
    initial = previous_log_rows(resume_from) if resume_from else []
    log = DistillLog(Path(output_dir) / 'distill_log.csv', initial)
    hook = make_epoch_fn(targets, schedule, log)
    return fit(model, loaders['train'], validate, settings, output_dir, metadata=metadata, resume_from=resume_from,
               epoch_fn=hook, selection_start_epoch=schedule.selection_starts_at())


def write_synthetic_profile(path, n_users=40):
    write_profile_file(path, np.arange(n_users), np.random.default_rng(0).normal(size=(n_users, 24)), 'synthetic', True)


def synthetic_model1_smoke(output_dir, *, fail_at_epoch=None, resume_from=None, profile_path=None, item_text=False,
                          reduction='pca'):
    """Plumbing check on a tiny synthetic fixture. Not Amazon data, not a research result.

    fail_at_epoch injects a validation failure at that epoch (to test interrupted runs); resume_from resumes a previous
    run into output_dir; profile_path reuses one profile file, so both runs record the same profile hash; item_text trains
    a TextSASRec on random synthetic text vectors instead of a plain SASRec."""
    torch.set_num_threads(2)
    seed_everything(42)
    n_users, n_items, hidden = 40, 30, 16
    sequences = pd.DataFrame({
        'user_idx': list(range(n_users)),
        'train_items': [[(3 * u + k) % n_items + 1 for k in range(3)] for u in range(n_users)],
        'val_item': [(u + 7) % n_items + 1 for u in range(n_users)],
        'test_item': [(u + 11) % n_items + 1 for u in range(n_users)]})
    loaders = make_dataloaders(sequences, max_len=50, batch_size=8, eval_batch_size=8, seed=42, pin_memory=False)
    if item_text:
        text = np.random.default_rng(1).normal(size=(n_items + 1, 8)).astype(np.float32)
        text[0] = 0.0
        model = TextSASRec(n_items, text, max_len=50, hidden_size=hidden, num_heads=2, num_layers=1, dropout=0.1)
    else:
        model = SASRec(n_items, max_len=50, hidden_size=hidden, num_heads=2, num_layers=1, dropout=0.1)

    calls = {'n': 0}

    @torch.no_grad()
    def validate(current):                                   # synthetic-only ranking, as in src.training.train.synthetic_smoke
        calls['n'] += 1
        if calls['n'] == fail_at_epoch:
            raise RuntimeError('injected validation failure')
        ranks = []
        for batch in loaders['val']:
            scores = current.next_item_scores(batch['input_seq']).clone()
            scores[:, 0] = -torch.inf
            scores.scatter_(1, batch['history'], -torch.inf)
            target = batch['target']
            target_scores = scores.gather(1, target[:, None])
            ids = torch.arange(scores.shape[1])[None, :]
            ranks.extend((1 + (scores > target_scores).sum(1) + ((scores == target_scores) & (ids < target[:, None])).sum(1)).tolist())
        ranks = np.asarray(ranks, dtype=float)
        return {'NDCG@10': float(np.where(ranks <= 10, 1 / np.log2(ranks + 1), 0).mean())}

    if profile_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'synthetic_profiles.npz'
            write_synthetic_profile(path, n_users)
            profile = read_profile_file(path, allow_synthetic=True)
    else:
        profile = read_profile_file(profile_path, allow_synthetic=True)
    targets, reducer = build_targets(profile, n_users, hidden, reduction=reduction)
    schedule = make_schedule(0.6, 2, 4)
    settings = TrainingSettings(epochs=4, patience=2, optimizer='Adam', learning_rate=0.001, weight_decay=0.0, seed=42)
    metadata = {'purpose': 'synthetic_smoke_only_not_Amazon_results', 'selection_split': 'val',
                **distill_metadata(profile, targets, schedule, hidden, reducer)}
    if item_text:
        metadata.update(text_model_metadata(model, {'synthetic': True}))
    return run_distilled(model, loaders, validate, settings, output_dir, metadata, targets, schedule,
                         resume_from=resume_from)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='configs/config.json')
    parser.add_argument('--grid-index', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--optimizer', choices=['Adam', 'AdamW'])
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    parser.add_argument('--output-dir', required=True, help='New run directory; never overwrite a run')
    parser.add_argument('--resume', help='Trusted last.pt, resuming into a new output directory')
    parser.add_argument('--targets', help='Profile file (.npz), see src/data/profile_file.py')
    parser.add_argument('--alpha', type=float, help='weight of the distillation term in stage 1, in (0, 1]')
    parser.add_argument('--stage1-epochs', type=int)
    parser.add_argument('--reducer', choices=['pca', 'umap'], default='pca',
                        help='reduction of the profile embeddings to the hidden size (umap needs umap-learn)')
    parser.add_argument('--umap-seed', type=int, default=42, help='random_state of the UMAP fit (targets only)')
    parser.add_argument('--reduced-targets-cache', help='UMAP only: save the reduced targets here on the first run and reuse '
                        'them on later runs, so all seeds train on identical targets (UMAP is not exactly repeatable)')
    parser.add_argument('--item-text-embeddings', help='Item-text embedding artifact directory: train a TextSASRec student')
    parser.add_argument('--no-beta', action='store_true', help='turn off the dynamic rescaling of the distillation term')
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--limit-train-users', type=int)
    parser.add_argument('--limit-val-users', type=int)
    parser.add_argument('--min-delta', type=float, default=0.0)
    parser.add_argument('--synthetic-smoke', action='store_true')
    parser.add_argument('--cold-start-variant', action='store_true',
                        help='train on the cold-start variant (cold products removed); see the module docstring')
    args = parser.parse_args()
    if args.synthetic_smoke and args.item_text_embeddings:
        parser.error('--synthetic-smoke trains a plain SASRec on synthetic data and does not use --item-text-embeddings; '
                     'drop one of them')
    if args.synthetic_smoke and args.cold_start_variant:
        parser.error('--synthetic-smoke does not use the frozen data, so it cannot use --cold-start-variant')
    if args.synthetic_smoke:
        summary = synthetic_model1_smoke(args.output_dir)
        print('Synthetic Model 1 smoke: PASS (plumbing only, not a result):', summary['best_epoch'])
        return
    try:
        if args.targets is None or args.alpha is None or args.stage1_epochs is None:
            raise ValueError('A real run needs --targets, --alpha and --stage1-epochs')
        if not 0.0 < args.alpha <= 1.0:
            raise ValueError('--alpha must be in (0, 1]')
        if args.optimizer is None:
            raise ValueError('Choose --optimizer explicitly; Adam and AdamW are not interchangeable')
        config = resolve_config(args.config, args.grid_index, args.seed)
        training, hyper = config['training'], config['model_hyperparameters']
        check_optimizer(training, args.optimizer)
        schedule = make_schedule(args.alpha, args.stage1_epochs, training['epochs'], not args.no_beta)
        settings = TrainingSettings(
            epochs=training['epochs'], patience=training['early_stopping_patience'], optimizer=args.optimizer,
            learning_rate=hyper['learning_rate'], weight_decay=training['weight_decay'], seed=args.seed,
            device=args.device, min_delta=args.min_delta)
        evaluator, data, hashes = load_verified_data(config['data']['processed_dir'], config)
        variant_metadata, eval_data = {}, data
        if args.cold_start_variant:
            sequences, users, eval_data, profile_users, variant_metadata = cold_variant_inputs(
                config['data']['processed_dir'], data, args.limit_train_users, args.limit_val_users)
        else:
            sequences = data['sequences'].iloc[:args.limit_train_users] if args.limit_train_users else data['sequences']
            users = data['sequences'].user_idx.iloc[:args.limit_val_users].to_numpy()
            profile_users = sequences.user_idx.to_numpy()
        profile = read_profile_file(args.targets)                       # synthetic profiles are refused here
        targets, reducer = build_targets(profile, data['n_users'], hyper['hidden_size'],
                                         users=profile_users, reduction=args.reducer,
                                         umap_seed=args.umap_seed, reduced_cache=args.reduced_targets_cache)
        embedding_metadata = None
        if args.item_text_embeddings:
            vectors, embedding_metadata = load_verified_embeddings(
                config['data']['processed_dir'], args.item_text_embeddings, data['n_items'])
        seed_everything(args.seed)
        shape = dict(max_len=data['max_seq_len'], hidden_size=hyper['hidden_size'], dropout=hyper['dropout'],
                     num_heads=training['num_heads'], num_layers=training['num_layers'])
        model = SASRec(data['n_items'], **shape) if embedding_metadata is None else TextSASRec(data['n_items'], vectors, **shape)
        loaders = make_dataloaders(sequences, max_len=data['max_seq_len'], batch_size=training['batch_size'],
                                   seed=args.seed, sliding_window=False, pin_memory=args.device == 'cuda')
        validate = make_shared_validator(evaluator, eval_data, device=args.device, batch_size=args.eval_batch_size,
                                         users=users)
        if args.device == 'mps':
            validate = release_mps_cache_after(validate)
        purpose = 'model1_profile_distillation'
        metadata = {'purpose': 'cold_start_variant_' + purpose if args.cold_start_variant else purpose,
                    'selection_split': 'val', 'selection_metric': 'NDCG@10',
                    'sampled': False, 'tie_policy': TIE_POLICY.copy(), 'test_evaluated': False,
                    'model_hyperparameters': hyper, 'model_layers': training['num_layers'],
                    'model_heads': training['num_heads'], 'max_seq_len': data['max_seq_len'],
                    'batch_size': training['batch_size'], 'train_users': len(sequences), 'validation_users': len(users),
                    'eval_batch_size': args.eval_batch_size, 'sliding_window': False,
                    'manifest_sha256': digest(Path(config['data']['processed_dir']) / 'manifest.json'),
                    'verified_files': hashes, **distill_metadata(profile, targets, schedule, hyper['hidden_size'], reducer),
                    **variant_metadata, **code_provenance()}
        if args.cold_start_variant:
            for name in ('src/evaluation/cold_start_data.py', 'src/evaluation/common.py'):
                metadata['source_sha256'][name] = digest(ROOT / name)
        if embedding_metadata is not None:
            metadata.update(text_model_metadata(model, embedding_metadata))
            for name in ('src/models/text_sasrec.py', 'src/data/item_embeddings.py', 'src/data/verified_embeddings.py'):
                metadata['source_sha256'][name] = digest(ROOT / name)
        run_distilled(model, loaders, validate, settings, args.output_dir, metadata, targets, schedule, args.resume)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f'Training not started/completed: {error}\n')


if __name__ == '__main__':
    main()
