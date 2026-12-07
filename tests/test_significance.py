"""Significance tests on synthetic ranks: formulas, test behaviour, Holm, seed averaging and integrity checks."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation import significance as S


def rec_eval_ndcg(ranks, k=10):
    """rec_eval.metrics_from_ranks NDCG@k, written out independently."""
    ranks = np.asarray(ranks, dtype=float)
    return float(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0).mean())


def write_run(directory, seed, users, ranks, recorded=None, tie='average_rank_then_metrics'):
    directory.mkdir(parents=True)
    np.savez(directory / 'test_ranks.npz', user_idx=np.asarray(users), ranks=np.asarray(ranks, dtype=float),
             topk=np.zeros((len(users), 20), dtype=np.int64))
    record = {'seed': seed, 'ranks_file': 'test_ranks.npz', 'n_test_cases': len(users),
              'tie_policy': {'name': tie},
              'test_full': {'NDCG@10': rec_eval_ndcg(ranks) if recorded is None else recorded}}
    (directory / 'test_evaluation.json').write_text(json.dumps(record))
    return directory


class StatisticsTests(unittest.TestCase):
    def test_per_user_metrics_match_rec_eval_including_tied_ranks(self):
        ranks = np.array([1, 2, 3.5, 10, 10.5, 11, 400])
        m = S.per_user_metrics(ranks)
        self.assertAlmostEqual(m['NDCG@10'].mean(), rec_eval_ndcg(ranks), places=15)
        self.assertEqual(m['Recall@10'].tolist(), [1, 1, 1, 1, 0, 0, 0])
        self.assertAlmostEqual(m['MRR'][2], 1 / 3.5)
        with self.assertRaises(ValueError):
            S.per_user_metrics([0.5, 2])

    def test_identical_models_give_p_one_and_zero_interval(self):
        p, observed = S.randomization_test(np.zeros(500), n_permutations=999)
        self.assertEqual((p, observed), (1.0, 0.0))
        self.assertEqual(S.bootstrap_interval(np.zeros(500), n_resamples=999), (0.0, 0.0))

    def test_clear_difference_gives_smallest_p_and_interval_excludes_zero(self):
        diff = np.random.default_rng(0).normal(0.05, 0.1, size=2000)
        p, _ = S.randomization_test(diff, n_permutations=999)
        self.assertEqual(p, 1 / 1000)
        low, high = S.bootstrap_interval(diff, n_resamples=999)
        self.assertGreater(low, 0)
        self.assertLess(low, diff.mean())
        self.assertGreater(high, diff.mean())

    def test_no_real_difference_is_not_significant(self):
        diff = np.random.default_rng(1).normal(0, 0.1, size=2000)
        p, _ = S.randomization_test(diff, n_permutations=999)
        self.assertGreater(p, 0.05)

    def test_test_is_two_sided_and_reproducible(self):
        diff = np.random.default_rng(2).normal(0.004, 0.1, size=1000)
        first = S.randomization_test(diff, 999, S._streams()[0])[0]
        self.assertEqual(first, S.randomization_test(diff, 999, S._streams()[0])[0])
        self.assertEqual(first, S.randomization_test(-diff, 999, S._streams()[0])[0])

    def test_holm_adjustment(self):
        np.testing.assert_allclose(S.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(S.holm([0.5, 0.6]), [1.0, 1.0])

    def test_compare_reports_primary_and_secondary(self):
        rng = np.random.default_rng(3)
        a = S.per_user_metrics(rng.integers(1, 30, size=3000))
        b = S.per_user_metrics(rng.integers(1, 60, size=3000))
        result = S.compare(a, b, n_permutations=499, n_resamples=499)
        self.assertAlmostEqual(result['difference'], result['mean_a'] - result['mean_b'])
        self.assertLess(result['ci95'][0], result['ci95'][1])
        self.assertEqual(set(result['secondary']), {'Recall@10', 'MRR'})


class LoadingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.users = np.arange(50)
        rng = np.random.default_rng(4)
        self.ranks = {seed: rng.integers(1, 40, size=50).astype(float) for seed in S.SEEDS}

    def runs(self, prefix='m0', **override):
        dirs = []
        for seed in S.SEEDS:
            ranks = override.get(seed, self.ranks[seed])
            dirs.append(write_run(self.root / f'{prefix}_{seed}', seed, self.users, ranks))
        return dirs

    def test_seed_average_is_per_user_mean(self):
        users, metrics, source = S.load_model(self.runs())
        expected = np.mean([S.per_user_metrics(self.ranks[s])['NDCG@10'] for s in S.SEEDS], axis=0)
        np.testing.assert_allclose(metrics['NDCG@10'], expected)
        self.assertEqual(source['seeds'], [42, 43, 44])

    def test_users_are_sorted_before_averaging(self):
        dirs = self.runs()
        shuffled = np.random.default_rng(5).permutation(50)
        write_run(self.root / 'shuffled_43', 43, self.users[shuffled], self.ranks[43][shuffled])
        _, metrics, _ = S.load_model([dirs[0], self.root / 'shuffled_43', dirs[2]])
        _, reference, _ = S.load_model(dirs)
        np.testing.assert_allclose(metrics['NDCG@10'], reference['NDCG@10'])

    def test_ranks_that_do_not_reproduce_the_record_are_refused(self):
        dirs = self.runs()
        record = json.loads((dirs[1] / 'test_evaluation.json').read_text())
        record['test_full']['NDCG@10'] += 0.001
        (dirs[1] / 'test_evaluation.json').write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'do not reproduce'):
            S.load_model(dirs)

    def test_wrong_or_missing_seeds_are_refused(self):
        dirs = self.runs()
        with self.assertRaisesRegex(ValueError, 'committed seeds'):
            S.load_model(dirs[:2])
        with self.assertRaisesRegex(ValueError, 'twice'):
            S.load_model([dirs[0], dirs[0], dirs[1]])

    def test_different_users_are_refused(self):
        dirs = self.runs()
        write_run(self.root / 'other_44', 44, self.users + 1, self.ranks[44])
        with self.assertRaisesRegex(ValueError, 'users differ'):
            S.load_model([dirs[0], dirs[1], self.root / 'other_44'])

    def test_other_tie_policy_is_refused(self):
        dirs = self.runs()
        write_run(self.root / 'tie_44', 44, self.users, self.ranks[44], tie='expected_metrics')
        with self.assertRaisesRegex(ValueError, 'tie policy'):
            S.load_model([dirs[0], dirs[1], self.root / 'tie_44'])

    def test_align_reorders_to_reference_users(self):
        users = np.array([3, 1, 2])
        metrics = {'NDCG@10': np.array([0.3, 0.1, 0.2])}
        np.testing.assert_allclose(S.align(users, metrics, np.array([1, 2, 3]))['NDCG@10'], [0.1, 0.2, 0.3])
        with self.assertRaises(ValueError):
            S.align(users, metrics, np.array([1, 2, 4]))

    def write_baselines(self):
        directory = self.root / 'baselines'
        directory.mkdir()
        rng = np.random.default_rng(6)
        arrays = {name: rng.integers(1, 200, size=50).astype(float) for name in S.BASELINES}
        np.savez(directory / 'baseline_test_ranks.npz', user_idx=self.users, **arrays)
        record = {'ranks_sha256': S.digest(directory / 'baseline_test_ranks.npz'),
                  'provenance': {'verified_files': {}}}
        (directory / 'baseline_ranks.json').write_text(json.dumps(record))
        return directory

    def test_compare_command_writes_table_with_holm_over_present_comparisons(self):
        baselines = self.write_baselines()
        model = 'Model 0=' + ','.join(str(d) for d in self.runs())
        out = self.root / 'out'
        with contextlib.redirect_stdout(io.StringIO()):
            S.main(['compare', '--model', model, '--baseline-ranks', str(baselines), '--output', str(out)])
        payload = json.loads((out / 'significance.json').read_text())
        rows = payload['comparisons']
        self.assertEqual([(r['a'], r['b']) for r in rows], [('Model 0', b) for b in S.BASELINES])
        np.testing.assert_allclose([r['p_holm'] for r in rows], S.holm([r['p_value'] for r in rows]))
        self.assertIn('Model 1 vs Model 0', payload['not_yet_available'])
        self.assertIn('Model 0 vs popularity', (out / 'significance.md').read_text())
        with self.assertRaises(SystemExit):
            S.main(['compare', '--model', model, '--baseline-ranks', str(baselines), '--output', str(out)])

    def posthoc_models(self):
        rng = np.random.default_rng(8)
        args = []
        for i, name in enumerate(['Model 1', 'Distillation only', 'Centroid control', 'Shuffled control']):
            dirs = [write_run(self.root / f'arm{i}_{seed}', seed, self.users,
                              np.clip(self.ranks[seed] + rng.integers(-3, 4, size=50), 1, None))
                    for seed in S.SEEDS]
            args += ['--model', f'{name}=' + ','.join(str(d) for d in dirs)]
        return args

    def test_posthoc_set_runs_the_four_exploratory_comparisons_as_their_own_family(self):
        out = self.root / 'posthoc'
        with contextlib.redirect_stdout(io.StringIO()):
            S.main(['compare', '--set', 'posthoc', *self.posthoc_models(), '--output', str(out)])
        payload = json.loads((out / 'significance.json').read_text())
        rows = payload['comparisons']
        self.assertEqual([(r['a'], r['b']) for r in rows], S.POSTHOC)
        np.testing.assert_allclose([r['p_holm'] for r in rows], S.holm([r['p_value'] for r in rows]))
        self.assertEqual(payload['set'], 'posthoc')
        self.assertIn('post-hoc', payload['commitment'])
        self.assertIn('these four post-hoc comparisons only', payload['settings']['correction'])
        self.assertEqual(payload['not_yet_available'], [])
        text = (out / 'significance.md').read_text()
        self.assertIn('not confirmatory', text)
        self.assertIn('Model 1 vs Centroid control', text)

    def test_posthoc_result_for_a_pair_equals_the_same_pair_run_alone(self):
        out = self.root / 'posthoc'
        with contextlib.redirect_stdout(io.StringIO()):
            S.main(['compare', '--set', 'posthoc', *self.posthoc_models(), '--output', str(out)])
        row = json.loads((out / 'significance.json').read_text())['comparisons'][0]
        a = S.load_model([self.root / f'arm0_{s}' for s in S.SEEDS])[1]
        b = S.load_model([self.root / f'arm1_{s}' for s in S.SEEDS])[1]
        alone = S.compare(a, b)
        self.assertAlmostEqual(row['p_value'], alone['p_value'])
        self.assertAlmostEqual(row['difference'], alone['difference'])

    def test_posthoc_set_needs_exactly_its_four_models_and_no_baselines(self):
        models = self.posthoc_models()
        cases = {
            'missing one model': models[:-2],
            'an extra model': models + ['--model', 'Model 0=' + ','.join(str(d) for d in self.runs(prefix='m0'))],
            'baselines given': models + ['--baseline-ranks', str(self.write_baselines())],
        }
        for label, args in cases.items():
            with self.subTest(label), self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                S.main(['compare', '--set', 'posthoc', *args, '--output', str(self.root / label.replace(' ', '_'))])

    def models_for(self, names, seed=9):
        rng = np.random.default_rng(seed)
        args = []
        for i, name in enumerate(names):
            dirs = [write_run(self.root / f'set{seed}_{i}_{s}', s, self.users,
                              np.clip(self.ranks[s] + rng.integers(-3, 4, size=50), 1, None)) for s in S.SEEDS]
            args += ['--model', f'{name}=' + ','.join(str(d) for d in dirs)]
        return args

    def test_second_posthoc_set_is_its_own_family(self):
        out = self.root / 'posthoc2'
        with contextlib.redirect_stdout(io.StringIO()):
            S.main(['compare', '--set', 'posthoc2',
                    *self.models_for(['Model 1 UMAP', 'Model 1', 'Item text only', 'Model 0']), '--output', str(out)])
        payload = json.loads((out / 'significance.json').read_text())
        rows = payload['comparisons']
        self.assertEqual([(r['a'], r['b']) for r in rows], S.POSTHOC_2)
        np.testing.assert_allclose([r['p_holm'] for r in rows], S.holm([r['p_value'] for r in rows]))
        self.assertEqual(payload['set'], 'posthoc2')
        self.assertIn('2026-12-04', payload['commitment'])
        self.assertIn('these two post-hoc comparisons only', payload['settings']['correction'])
        text = (out / 'significance.md').read_text()
        self.assertIn('post-hoc entry of 2026-12-04', text)
        self.assertIn('Item text only vs Model 0', text)

    def test_second_posthoc_set_refuses_the_first_sets_models(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            S.main(['compare', '--set', 'posthoc2', *self.posthoc_models(), '--output', str(self.root / 'x')])
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            S.main(['compare', '--set', 'posthoc2', *self.models_for(['Model 1 UMAP', 'Model 1']),
                    '--output', str(self.root / 'y')])

    def test_committed_set_stays_the_default(self):
        baselines = self.write_baselines()
        out = self.root / 'default'
        with contextlib.redirect_stdout(io.StringIO()):
            S.main(['compare', '--model', 'Model 0=' + ','.join(str(d) for d in self.runs()),
                    '--baseline-ranks', str(baselines), '--output', str(out)])
        payload = json.loads((out / 'significance.json').read_text())
        self.assertEqual(payload['set'], 'committed')
        self.assertEqual(payload['commitment'], 'docs/metrics_commitment.md, amendment of 2026-11-22')

    def test_changed_baseline_file_is_refused(self):
        baselines = self.write_baselines()
        with np.load(baselines / 'baseline_test_ranks.npz') as saved:
            arrays = {k: saved[k] for k in saved.files}
        arrays['popularity'] = arrays['popularity'] + 1
        np.savez(baselines / 'baseline_test_ranks.npz', **arrays)
        with self.assertRaisesRegex(ValueError, 'changed'):
            S.load_baselines(baselines)



class ColdStartTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.users = np.array([3, 7, 11, 20, 31, 40])
        self.candidates = np.array([1000, 900, 950, 1000, 980, 1000])

    def write(self, name, seed, ranks, recorded=None, users=None):
        users = self.users if users is None else users
        ranks = np.asarray(ranks, dtype=float)
        rel = float((ranks / self.candidates).mean()) if recorded is None else recorded
        record = {'seed': seed, 'cold': {'mean_relative_rank': rel},
                  'cold_ranks': {'user_idx': list(map(int, users[::-1])), 'ranks': list(ranks[::-1])}}
        path = self.root / f'{name}_{seed}.json'
        path.write_text(json.dumps(record))
        return path

    def records(self, name, ranks_by_seed):
        return [self.write(name, s, ranks_by_seed[s]) for s in S.SEEDS]

    def test_relative_rank_is_averaged_over_seeds_per_case(self):
        ranks = {42: [10, 450, 950, 1, 500, 999], 43: [20, 450, 950, 3, 500, 999], 44: [30, 450, 950, 5, 500, 999]}
        averaged, info = S.load_cold_records(self.records('m', ranks), self.users, self.candidates)
        expected = np.mean([np.asarray(ranks[s]) / self.candidates for s in S.SEEDS], axis=0)
        np.testing.assert_allclose(averaged['relative_rank'], expected)
        self.assertEqual(info['seeds'], [42, 43, 44])

    def test_ranks_that_do_not_reproduce_the_record_are_refused(self):
        paths = self.records('m', {s: [5, 5, 5, 5, 5, 5] for s in S.SEEDS})
        paths[0] = self.write('bad', 42, [5, 5, 5, 5, 5, 5], recorded=0.9)
        with self.assertRaisesRegex(ValueError, 'reproduce'):
            S.load_cold_records(paths, self.users, self.candidates)

    def test_other_users_or_seeds_are_refused(self):
        paths = self.records('m', {s: [5] * 6 for s in S.SEEDS})
        with self.assertRaisesRegex(ValueError, 'users differ'):
            S.load_cold_records(paths, self.users + 1, self.candidates)
        with self.assertRaisesRegex(ValueError, 'seeds'):
            S.load_cold_records(paths[:2], self.users, self.candidates)

    def test_identical_models_give_p_one(self):
        a, _ = S.load_cold_records(self.records('m', {s: [100, 200, 300, 400, 500, 600] for s in S.SEEDS}),
                                   self.users, self.candidates)
        row = S.cold_compare(a, a, n_permutations=500, n_resamples=500)
        self.assertEqual(row['difference'], 0.0)
        self.assertEqual(row['p_value'], 1.0)

    def test_better_ranks_give_a_negative_difference(self):
        self.users = np.arange(60)
        self.candidates = np.full(60, 1000)
        rng = np.random.default_rng(1)
        worse = {s: rng.integers(800, 1000, size=60) for s in S.SEEDS}
        better = {s: worse[s] - rng.integers(300, 500, size=60) for s in S.SEEDS}
        a, _ = S.load_cold_records(self.records('a', better), self.users, self.candidates)
        b, _ = S.load_cold_records(self.records('b', worse), self.users, self.candidates)
        row = S.cold_compare(a, b, n_permutations=2000, n_resamples=2000)
        self.assertLess(row['difference'], 0)
        self.assertLess(row['ci95'][1], 0)
        self.assertTrue(row['significant'])

    def test_cold_command_needs_both_models(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            S.main(['cold', '--model', 'Model 0=a.json,b.json,c.json', '--output', str(self.root / 'x')])

if __name__ == '__main__':
    unittest.main()
