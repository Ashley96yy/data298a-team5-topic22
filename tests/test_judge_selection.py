"""Frozen G-Eval selection: deterministic, the right sizes, disjoint where it must be, and never overwritten."""
import contextlib
import io
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import judge_selection as J


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.users = np.arange(1000)

    def test_sizes_and_determinism(self):
        first, second = J.draw(self.users), J.draw(np.random.default_rng(1).permutation(self.users))
        self.assertEqual(first, second)                       # input order does not matter
        for name in ('prototype_requests', 'profiles'):
            self.assertEqual(len(first[name]['selected']), 50)
            self.assertEqual(len(first[name]['reserves_in_order']), 20)
            self.assertEqual(len(set(first[name]['selected']) | set(first[name]['reserves_in_order'])), 70)
        self.assertEqual(len(first['pilot']), 30)

    def test_sets_use_different_streams(self):
        s = J.draw(self.users)
        self.assertNotEqual(s['prototype_requests']['selected'], s['profiles']['selected'])

    def test_pilot_never_touches_scored_or_reserve_users(self):
        s = J.draw(self.users)
        taken = {u for n in ('prototype_requests', 'profiles') for part in s[n].values() for u in part}
        self.assertFalse(taken & set(s['pilot']))

    def test_other_seed_gives_another_selection(self):
        self.assertNotEqual(J.draw(self.users)['profiles'], J.draw(self.users, seed=7)['profiles'])

    def test_too_few_users_is_refused(self):
        with self.assertRaises(ValueError):
            J.draw(np.arange(100))


class CommandTests(unittest.TestCase):
    def test_writes_once_from_verified_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            processed = Path(tmp) / 'processed'
            processed.mkdir()
            pd.DataFrame({'user_idx': np.arange(500)}).to_parquet(processed / 'sequences.parquet')
            (processed / 'manifest.json').write_text(json.dumps(
                {'processed_files': {'sequences.parquet': {'sha256': J.digest(processed / 'sequences.parquet')}}}))
            out = Path(tmp) / 'selection'
            with contextlib.redirect_stdout(io.StringIO()):
                J.main(['--processed', str(processed), '--output', str(out)])
            record = json.loads((out / 'selection.json').read_text())
            self.assertEqual(record['seed'], 2026)
            self.assertEqual(record['n_users_drawn_from'], 500)
            self.assertEqual(record['selection'], J.draw(np.arange(500)))
            with self.assertRaises(SystemExit):
                J.main(['--processed', str(processed), '--output', str(out)])

    def test_file_replaced_after_reading_cannot_change_the_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            processed = Path(tmp) / 'processed'
            processed.mkdir()
            sequences = processed / 'sequences.parquet'
            pd.DataFrame({'user_idx': np.arange(500)}).to_parquet(sequences)
            original_hash = J.digest(sequences)
            (processed / 'manifest.json').write_text(json.dumps(
                {'processed_files': {'sequences.parquet': {'sha256': original_hash}}}))
            replacement = Path(tmp) / 'replacement.parquet'
            pd.DataFrame({'user_idx': np.arange(1000, 1500)}).to_parquet(replacement)

            real_read_bytes, reads = Path.read_bytes, []

            def read_then_replace(path):
                data = real_read_bytes(path)
                reads.append(path.name)
                if path == sequences:                              # swap the file right after it is read
                    sequences.write_bytes(real_read_bytes(replacement))
                return data

            out = Path(tmp) / 'selection'
            with mock.patch.object(Path, 'read_bytes', read_then_replace), \
                    contextlib.redirect_stdout(io.StringIO()):
                J.main(['--processed', str(processed), '--output', str(out)])
            record = json.loads((out / 'selection.json').read_text())
            self.assertEqual(record['verified_inputs'], {'sequences.parquet': original_hash})
            self.assertEqual(record['selection'], J.draw(np.arange(500)))
            self.assertEqual(record['n_users_drawn_from'], 500)
            self.assertEqual(reads.count('sequences.parquet'), 1)
            self.assertEqual(reads.count('manifest.json'), 1)
            self.assertNotEqual(J.digest(sequences), original_hash)    # the swap really happened

    def test_changed_sequences_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            processed = Path(tmp) / 'processed'
            processed.mkdir()
            pd.DataFrame({'user_idx': np.arange(500)}).to_parquet(processed / 'sequences.parquet')
            (processed / 'manifest.json').write_text(json.dumps({'processed_files': {'sequences.parquet': {'sha256': 'x'}}}))
            with self.assertRaises(SystemExit):
                J.main(['--processed', str(processed), '--output', str(Path(tmp) / 'out')])


if __name__ == '__main__':
    unittest.main()
