"""Freeze the users for the G-Eval cases and the prototype checks before any output is generated or scored.

docs/metrics_commitment.md fixes 50 test requests for the prototype and the LLM profiles of 50 users, both drawn with
seed 2026, and the judge README asks for the selection to be frozen before the judge runs. This script draws them
from the frozen test users (sequences.parquet, verified against the manifest) and writes one selection record.

* Three independent random streams come from SeedSequence(2026): prototype requests, profiles, and a pilot set.
  Each stream is a random order of all users. The first 50 users of a stream are the selection and the next 20, in
  order, are its reserves (used only if a selected user turns out to have no profile or no output, always taking the
  first unused reserve).
* The pilot set (30 users) is for trying the judge and the prompts on validation-split outputs. It excludes every
  selected and reserve user of the other two sets, so tuning never touches the scored cases.

Only user_idx integers are written (no histories, titles or text).

    python -m src.evaluation.judge_selection --processed data/processed --output docs/judge/frozen_selection_20261128
"""
import argparse
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.common import digest, json_ready, write_new

SEED = 2026
SELECTED = 50
RESERVES = 20
PILOT = 30
STREAMS = ('prototype_requests', 'profiles', 'pilot')


def draw(users, seed=SEED, selected=SELECTED, reserves=RESERVES, pilot=PILOT):
    """Return {'prototype_requests': {...}, 'profiles': {...}, 'pilot': [...]} of user_idx lists."""
    users = np.asarray(sorted(set(int(u) for u in users)), dtype=np.int64)
    if len(users) < 2 * (selected + reserves) + pilot:
        raise ValueError('not enough users for the selection, reserves and pilot set')
    streams = dict(zip(STREAMS, np.random.SeedSequence(seed).spawn(len(STREAMS))))
    out = {}
    for name in ('prototype_requests', 'profiles'):
        order = np.random.default_rng(streams[name]).permutation(users)
        out[name] = {'selected': sorted(order[:selected].tolist()),
                     'reserves_in_order': order[selected:selected + reserves].tolist()}
    taken = {u for name in ('prototype_requests', 'profiles') for part in out[name].values() for u in part}
    order = np.random.default_rng(streams['pilot']).permutation(users)
    out['pilot'] = sorted([int(u) for u in order if int(u) not in taken][:pilot])
    return out


def read_verified_users(processed):
    """Read the manifest and sequences.parquet once each, check the bytes, and parse those same bytes.

    Hashing one read and parsing another would let a file replaced in between give a selection that does not
    match the recorded hash.
    """
    manifest_bytes = (processed / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    data = (processed / 'sequences.parquet').read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != manifest['processed_files']['sequences.parquet']['sha256']:
        raise ValueError('Manifest checksum mismatch: sequences.parquet')
    users = pd.read_parquet(io.BytesIO(data), columns=['user_idx'])['user_idx'].to_numpy()
    return users, {'sequences.parquet': actual}, hashlib.sha256(manifest_bytes).hexdigest()


def run(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'{output} exists; a frozen selection is never overwritten')
    processed = Path(args.processed)
    users, hashes, manifest_sha256 = read_verified_users(processed)
    selection = draw(users)
    record = {'purpose': 'frozen users for the G-Eval cases and the prototype checks (docs/metrics_commitment.md)',
              'seed': SEED, 'method': 'SeedSequence(2026).spawn(3): one random order of all test users per set; '
                                      'first 50 selected, next 20 reserves in order; pilot excludes both sets',
              'n_users_drawn_from': int(len(users)), 'selection': selection,
              'reserve_rule': 'replace a selected user only if it has no profile or no output, using the first '
                              'unused reserve of the same set, and record every replacement',
              'verified_inputs': hashes, 'manifest_sha256': manifest_sha256,
              'code_sha256': digest(Path(__file__)), 'numpy_version': np.__version__,
              'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    output.mkdir(parents=True)
    write_new(output / 'selection.json', json.dumps(json_ready(record), indent=2) + '\n')
    print(f"wrote {output / 'selection.json'}: {SELECTED} prototype requests, {SELECTED} profiles, "
          f'{RESERVES} reserves each, {PILOT} pilot users')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--processed', default='data/processed')
    parser.add_argument('--output', required=True, help='new directory')
    args = parser.parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, FileExistsError, KeyError, ValueError) as error:
        sys.exit(f'Not run: {error}')


if __name__ == '__main__':
    main()
