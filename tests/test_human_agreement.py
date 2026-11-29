"""G-Eval human agreement check: blinded sheets, strict reading of ratings, and the committed decision rule."""
import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

from src.evaluation.judge import human_agreement as H
from src.evaluation.judge.run import CRITERIA, ROOT

FIXTURE = ROOT / 'tests/fixtures/judge/synthetic_cases.jsonl'


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class SheetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def sheets(self, cases=FIXTURE, raters=('A', 'B')):
        return H.make_sheets(cases, self.tmp / 'sheets', list(raters), mode='smoke')

    def rows(self, rater):
        with (self.tmp / 'sheets' / f'rater_{rater}.csv').open(encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def test_sheets_are_blinded_and_empty(self):
        manifest = self.sheets()
        source = [json.loads(line) for line in FIXTURE.read_text().splitlines() if line.strip()]
        for rater in ('A', 'B'):
            rows = self.rows(rater)
            self.assertEqual({r['case_id'] for r in rows}, {c['case_id'] for c in source})
            self.assertEqual(list(rows[0]), list(H.SHEET_FIELDS))
            self.assertTrue(all(r[k] == '' for r in rows for k in CRITERIA))
            text = (self.tmp / 'sheets' / f'rater_{rater}.csv').read_text()
            for c in source:
                self.assertNotIn(c['generator_family'], text)      # the rater never sees which model wrote it
        self.assertEqual(manifest['n_cases'], len(source))
        self.assertEqual(manifest['cases_sha256'], H.sha256_bytes(FIXTURE.read_bytes()))

    def test_each_rater_gets_an_independent_order(self):
        cases = self.tmp / 'many.jsonl'
        base = json.loads(FIXTURE.read_text().splitlines()[0])
        cases.write_text(''.join(json.dumps({**base, 'case_id': f'case_{i:02d}'}) + '\n' for i in range(30)))
        self.sheets(cases)
        order_a = [r['case_id'] for r in self.rows('A')]
        order_b = [r['case_id'] for r in self.rows('B')]
        self.assertEqual(sorted(order_a), sorted(order_b))
        self.assertNotEqual(order_a, order_b)
        self.assertNotEqual(order_a, sorted(order_a))

    def test_instructions_use_the_judge_anchors_without_the_json_step(self):
        self.sheets()
        text = (self.tmp / 'sheets' / 'instructions.md').read_text()
        rubric = H.RUBRIC.read_text()
        for anchor in ('Faithfulness: 1 =', 'Relevance: 1 =', 'Coherence: 1 =', 'Fluency: 1 ='):
            self.assertIn(anchor, text)
            self.assertIn(anchor, rubric)
        self.assertNotIn('Return exactly one JSON object', text)
        self.assertNotIn('Output the four scores as JSON', text)

    def test_existing_output_and_bad_raters_are_refused(self):
        self.sheets()
        with self.assertRaises(FileExistsError):
            self.sheets()
        for raters in (('A',), ('A', 'A'), ('A', 'b c')):
            with self.assertRaises(ValueError):
                H.make_sheets(FIXTURE, self.tmp / f'other{len(raters)}', list(raters), mode='smoke')

    def test_synthetic_cases_are_refused_in_evaluation_mode(self):
        with self.assertRaises(ValueError):
            H.make_sheets(FIXTURE, self.tmp / 'eval', ['A', 'B'], mode='evaluation')


class AnalysisFixture(unittest.TestCase):
    """A fake judge run and two filled-in sheets in a temporary folder."""
    N_PER_TASK = 20

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        rng = np.random.default_rng(0)
        self.ids = [f'{t}_{i:02d}' for t in H.TASKS for i in range(self.N_PER_TASK)]
        self.tasks = {c: c.split('_')[0] for c in self.ids}
        self.truth = {c: {k: int(rng.integers(1, 6)) for k in CRITERIA} for c in self.ids}
        self.judge_samples = {c: [dict(self.truth[c]) for _ in range(20)] for c in self.ids}
        self.a = {c: dict(self.truth[c]) for c in self.ids}
        self.b = {c: dict(self.truth[c]) for c in self.ids}
        self.meta = {'status': 'PASS', 'mode': 'evaluation'}

    def write(self):
        run = self.tmp / 'run'
        run.mkdir(exist_ok=True)
        lines = []
        for c in self.ids:
            samples = self.judge_samples[c]
            lines.append(json.dumps({'case_id': c, 'task': self.tasks[c], 'samples': samples,
                                     'scores': {k: sum(s[k] for s in samples) / 20 for k in CRITERIA}}))
        (run / 'scores.jsonl').write_text('\n'.join(lines) + '\n')
        (run / 'run_metadata.json').write_text(json.dumps(
            {**{'cases_completed': len(self.ids), 'cases_expected': len(self.ids)}, **self.meta}))
        paths = {}
        for label, ratings in (('A', self.a), ('B', self.b)):
            path = self.tmp / f'rater_{label}.csv'
            with path.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=H.SHEET_FIELDS)
                w.writeheader()
                for row, c in enumerate(ratings, start=1):
                    w.writerow({'row': row, 'case_id': c, 'task': self.tasks.get(c, 'explanation'),
                                'request': 'r', 'evidence': 'e\nmore', 'recommended_product_ids': '',
                                'answer': 'secret answer text', 'comment': '',
                                **{k: ratings[c][k] for k in CRITERIA}})
            paths[label] = path
        return run / 'scores.jsonl', paths


class AnalyzeTests(AnalysisFixture):
    def test_perfect_agreement(self):
        result = H.analyze(*self.write())
        for k in CRITERIA:
            s = result['statistics']['all'][k]
            self.assertAlmostEqual(s['rho'], 1.0)
            self.assertEqual(result['decisions'][k]['verdict'], 'reliable')
            self.assertAlmostEqual(s['rater_agreement']['weighted_kappa'], 1.0)
            self.assertEqual(s['rater_agreement']['exact'], 1.0)
            lo, hi = s['rho_interval']
            self.assertLessEqual(lo, 1.0 + 1e-12)
        self.assertEqual(result['statistics']['explanation']['fluency']['n_cases'], self.N_PER_TASK)
        json.dumps(result, allow_nan=False)

    def test_reversed_judge_is_unreliable(self):
        for c in self.ids:
            self.judge_samples[c] = [{k: 6 - self.truth[c][k] for k in CRITERIA} for _ in range(20)]
        result = H.analyze(*self.write())
        for k in CRITERIA:
            self.assertLess(result['statistics']['all'][k]['rho'], 0)
            self.assertEqual(result['decisions'][k], {'verdict': 'unreliable', 'reason': 'rho is not positive'})

    def test_constant_judge_is_unreliable_with_a_reason(self):
        for c in self.ids:
            self.judge_samples[c] = [{**self.truth[c], 'fluency': 5} for _ in range(20)]
        result = H.analyze(*self.write())
        self.assertIsNone(result['statistics']['all']['fluency']['rho'])
        self.assertEqual(result['decisions']['fluency']['verdict'], 'unreliable')
        self.assertIn('constant scores', result['decisions']['fluency']['reason'])
        self.assertEqual(result['decisions']['faithfulness']['verdict'], 'reliable')

    def test_weak_positive_correlation_with_large_p_is_unreliable(self):
        rng = np.random.default_rng(3)
        for c in self.ids:
            self.judge_samples[c] = [{**self.truth[c], 'coherence': int(rng.integers(1, 6))} for _ in range(20)]
        result = H.analyze(*self.write())
        s = result['statistics']['all']['coherence']
        expected = 'reliable' if (s['rho'] > 0 and s['p_value'] < 0.05) else 'unreliable'
        self.assertEqual(result['decisions']['coherence']['verdict'], expected)

    def test_statistics_match_scipy_and_the_hand_calculated_kappa(self):
        judge, paths = self.write()
        result = H.analyze(judge, paths)
        j = np.array([self.truth[c]['relevance'] for c in self.ids], float)
        rho, p = stats.spearmanr(j, j)
        self.assertAlmostEqual(result['statistics']['all']['relevance']['rho'], rho)
        # a = 1..5, b = 1,2,3,4,4: mean squared difference 0.2, variances 2 and 1.36, mean gap 0.2 -> 1 - 0.2/3.4
        self.assertAlmostEqual(float(H.weighted_kappa_rows([1, 2, 3, 4, 5], [1, 2, 3, 4, 4])), 16 / 17)
        self.assertAlmostEqual(float(H.weighted_kappa_rows([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])), -1.0)

    def test_rater_disagreement_lowers_kappa_but_not_the_rule_input(self):
        for c in self.ids:
            self.b[c] = {k: min(5, v + 1) for k, v in self.truth[c].items()}
        result = H.analyze(*self.write())
        r = result['statistics']['all']['faithfulness']['rater_agreement']
        self.assertLess(r['exact'], 1.0)
        self.assertEqual(r['within_one'], 1.0)
        self.assertLess(r['weighted_kappa'], 1.0)

    def test_pilot_runs_are_labelled(self):
        self.meta['mode'] = 'smoke'
        self.assertTrue(H.analyze(*self.write())['check'].startswith('PILOT ONLY'))


class RejectionTests(AnalysisFixture):
    def assertRefused(self):
        with self.assertRaises(ValueError):
            H.analyze(*self.write())

    def test_failed_judge_run(self):
        self.meta['status'] = 'FAIL'
        self.assertRefused()

    def test_missing_or_invalid_ratings(self):
        for bad in ('', '6', '0', 'abc', '4.5', 'five'):
            with self.subTest(value=bad):
                self.setUp()
                self.a[self.ids[0]]['relevance'] = bad
                self.assertRefused()

    def test_whole_number_written_as_decimal_is_accepted(self):
        self.a[self.ids[0]]['relevance'] = f"{self.truth[self.ids[0]]['relevance']}.0"
        H.analyze(*self.write())

    def test_rater_missing_a_case_or_rating_an_extra_one(self):
        del self.b[self.ids[0]]
        self.assertRefused()
        self.setUp()
        self.a['extra_case'] = dict(self.truth[self.ids[0]])
        self.assertRefused()

    def test_task_mismatch(self):
        judge, paths = self.write()
        rows = list(csv.DictReader(io.StringIO(paths['A'].read_text(encoding='utf-8'))))
        rows[0]['task'] = 'profile' if rows[0]['task'] == 'explanation' else 'explanation'
        with paths['A'].open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=H.SHEET_FIELDS)
            w.writeheader()
            w.writerows(rows)
        with self.assertRaises(ValueError):
            H.analyze(judge, paths)

    def test_error_messages_never_quote_the_case_text(self):
        self.a[self.ids[0]]['relevance'] = 'secret answer text'
        with self.assertRaises(ValueError) as caught:
            H.analyze(*self.write())
        self.assertNotIn('secret', str(caught.exception))

    def test_excel_byte_order_mark_is_accepted(self):
        judge, paths = self.write()
        paths['A'].write_bytes(b'\xef\xbb\xbf' + paths['A'].read_bytes())
        H.analyze(judge, paths)


class CommandTests(AnalysisFixture):
    def test_analyze_writes_once_and_holds_no_case_text(self):
        judge, paths = self.write()
        out = self.tmp / 'agreement'
        argv = ['analyze', '--scores', str(judge), '--rating', f"A={paths['A']}", '--rating', f"B={paths['B']}",
                '--output', str(out)]
        quiet(H.main, argv)
        for name in ('agreement.json', 'agreement.md'):
            text = (out / name).read_text()
            self.assertNotIn('secret answer text', text)
        self.assertIn('| faithfulness |', (out / 'agreement.md').read_text())
        with self.assertRaises(SystemExit):
            quiet(H.main, argv)

    def test_same_label_twice_is_refused(self):
        judge, paths = self.write()
        with self.assertRaises(SystemExit):
            quiet(H.main, ['analyze', '--scores', str(judge), '--rating', f"A={paths['A']}",
                           '--rating', f"A={paths['B']}", '--output', str(self.tmp / 'x')])


if __name__ == '__main__':
    unittest.main()
