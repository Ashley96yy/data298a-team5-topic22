"""G-Eval human agreement check: blinded sheets, strict reading of ratings and judge scores, provenance checks, and
the committed decision rule."""
import contextlib
import csv
import hashlib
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
RUBRIC_SHA = hashlib.sha256(H.RUBRIC.read_bytes()).hexdigest()


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def read_csv(path):
    return list(csv.DictReader(io.StringIO(Path(path).read_text(encoding='utf-8'))))


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=H.SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)


class SheetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def sheets(self, cases=FIXTURE, raters=('A', 'B')):
        return H.make_sheets(cases, self.tmp / 'sheets', list(raters), mode='smoke')

    def rows(self, rater):
        return read_csv(self.tmp / 'sheets' / f'rater_{rater}.csv')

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
        self.assertEqual(manifest['rubric_sha256'], RUBRIC_SHA)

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
    """A case file, real sheets from make_sheets, two filled-in sheets and a judge run, in a temporary folder."""
    N_PER_TASK = 50

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.mode = 'evaluation'
        rng = np.random.default_rng(0)
        self.ids = [f'{t}_{i:02d}' for t in H.TASKS for i in range(self.N_PER_TASK)]
        self.cases = {c: {'case_id': c, 'task': c.split('_')[0], 'generator_family': 'qwen',
                          'request': f'Request for {c}', 'answer': f'secret answer text {c}',
                          'evidence': [{'product_id': 'P1', 'text': f'Evidence for {c}'}],
                          'recommended_product_ids': ['P1'] if c.startswith('explanation') else []}
                      for c in self.ids}
        self.truth = {c: {k: int(rng.integers(1, 6)) for k in CRITERIA} for c in self.ids}
        self.judge_samples = {c: [dict(self.truth[c]) for _ in range(20)] for c in self.ids}
        self.judge_means = None                                    # override saved means when set
        self.judge_hash_override = {}
        self.a = {c: dict(self.truth[c]) for c in self.ids}
        self.b = {c: dict(self.truth[c]) for c in self.ids}
        self.meta = {}

    def write(self):
        """Returns the four analyze arguments (scores, ratings, cases, manifest)."""
        cases_path = self.tmp / 'cases.jsonl'
        cases_path.write_text(''.join(json.dumps({**self.cases[c], 'synthetic': self.mode == 'smoke'}) + '\n'
                                      for c in self.ids))
        quiet(H.make_sheets, cases_path, self.tmp / 'sheets', ['A', 'B'], self.mode)
        written = {c: json.loads(line) for c, line in zip(self.ids, cases_path.read_text().splitlines())}
        ratings = {}
        for label, scores in (('A', self.a), ('B', self.b)):
            path = self.tmp / 'sheets' / f'rater_{label}.csv'
            rows = [r for r in read_csv(path) if r['case_id'] in scores]
            for extra in set(scores) - set(self.ids):
                rows.append({'row': len(rows) + 1, 'case_id': extra, **H.sheet_text(written[self.ids[0]]),
                             'comment': ''})
            for r in rows:
                r.update({k: scores[r['case_id']][k] for k in CRITERIA})
            write_csv(path, rows)
            ratings[label] = path
        run = self.tmp / 'run'
        run.mkdir()
        lines = []
        for c in self.ids:
            samples = self.judge_samples[c]
            means = (self.judge_means or {}).get(c)
            if means is None:
                try:
                    means = {k: sum(s[k] for s in samples) / 20 for k in CRITERIA}
                except (KeyError, TypeError):                      # deliberately broken samples
                    means = {k: float(v) for k, v in self.truth[c].items()}
            lines.append(json.dumps({'case_id': c, 'task': self.cases[c]['task'], 'samples': samples,
                                     'case_sha256': self.judge_hash_override.get(c, H.case_sha256(written[c])),
                                     'scores': means}))
        (run / 'scores.jsonl').write_text('\n'.join(lines) + '\n')
        meta = {'status': 'PASS', 'mode': self.mode, 'synthetic_smoke': self.mode == 'smoke',
                'cases_completed': len(self.ids), 'cases_expected': len(self.ids),
                'input_sha256': hashlib.sha256(cases_path.read_bytes()).hexdigest(),
                'protocol': {'files_sha256': {'configs/judge/rubric.txt': RUBRIC_SHA}}}
        meta.update(self.meta)
        (run / 'run_metadata.json').write_text(json.dumps(meta))
        return run / 'scores.jsonl', ratings, cases_path, self.tmp / 'sheets' / 'manifest.json'

    def analyze(self):
        return H.analyze(*self.write())

    def assertRefused(self, fragment=None):
        with self.assertRaises(ValueError) as caught:
            self.analyze()
        if fragment:
            self.assertIn(fragment, str(caught.exception))
        self.assertNotIn('secret', str(caught.exception))
        return caught.exception


class AnalyzeTests(AnalysisFixture):
    def test_perfect_agreement(self):
        result = self.analyze()
        for k in CRITERIA:
            s = result['statistics']['all'][k]
            self.assertAlmostEqual(s['rho'], 1.0)
            self.assertEqual(result['decisions'][k]['verdict'], 'reliable')
            self.assertAlmostEqual(s['rater_agreement']['weighted_kappa'], 1.0)
            self.assertEqual(s['rater_agreement']['exact'], 1.0)
        self.assertEqual(result['statistics']['explanation']['fluency']['n_cases'], self.N_PER_TASK)
        self.assertTrue(result['check'].startswith('G-Eval human agreement'))
        json.dumps(result, allow_nan=False)

    def test_reversed_judge_is_unreliable(self):
        for c in self.ids:
            self.judge_samples[c] = [{k: 6 - self.truth[c][k] for k in CRITERIA} for _ in range(20)]
        result = self.analyze()
        for k in CRITERIA:
            self.assertLess(result['statistics']['all'][k]['rho'], 0)
            self.assertEqual(result['decisions'][k], {'verdict': 'unreliable', 'reason': 'rho is not positive'})

    def test_constant_judge_is_unreliable_with_a_reason(self):
        for c in self.ids:
            self.judge_samples[c] = [{**self.truth[c], 'fluency': 5} for _ in range(20)]
        result = self.analyze()
        self.assertIsNone(result['statistics']['all']['fluency']['rho'])
        self.assertEqual(result['decisions']['fluency']['verdict'], 'unreliable')
        self.assertIn('constant scores', result['decisions']['fluency']['reason'])
        self.assertEqual(result['decisions']['faithfulness']['verdict'], 'reliable')

    def test_verdict_follows_rho_and_p(self):
        rng = np.random.default_rng(3)
        for c in self.ids:
            self.judge_samples[c] = [{**self.truth[c], 'coherence': int(rng.integers(1, 6))} for _ in range(20)]
        result = self.analyze()
        s = result['statistics']['all']['coherence']
        expected = 'reliable' if (s['rho'] > 0 and s['p_value'] < 0.05) else 'unreliable'
        self.assertEqual(result['decisions']['coherence']['verdict'], expected)

    def test_statistics_match_scipy_and_the_hand_calculated_kappa(self):
        result = self.analyze()
        j = np.array([self.truth[c]['relevance'] for c in self.ids], float)
        rho, _ = stats.spearmanr(j, j)
        self.assertAlmostEqual(result['statistics']['all']['relevance']['rho'], rho)
        # a = 1..5, b = 1,2,3,4,4: mean squared difference 0.2, variances 2 and 1.36, mean gap 0.2 -> 1 - 0.2/3.4
        self.assertAlmostEqual(float(H.weighted_kappa_rows([1, 2, 3, 4, 5], [1, 2, 3, 4, 4])), 16 / 17)
        self.assertAlmostEqual(float(H.weighted_kappa_rows([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])), -1.0)

    def test_rater_disagreement_lowers_kappa(self):
        for c in self.ids:
            self.b[c] = {k: min(5, v + 1) for k, v in self.truth[c].items()}
        r = self.analyze()['statistics']['all']['faithfulness']['rater_agreement']
        self.assertLess(r['exact'], 1.0)
        self.assertEqual(r['within_one'], 1.0)
        self.assertLess(r['weighted_kappa'], 1.0)

    def test_pilot_runs_are_labelled_and_need_not_be_50_plus_50(self):
        self.mode = 'smoke'
        self.ids = self.ids[:5] + self.ids[-5:]
        self.a = {c: self.a[c] for c in self.ids}
        self.b = {c: self.b[c] for c in self.ids}
        self.assertTrue(self.analyze()['check'].startswith('PILOT ONLY'))


class RatingSheetTests(AnalysisFixture):
    def test_missing_or_invalid_ratings(self):
        for bad in ('', '6', '0', 'abc', '4.5', 'five'):
            with self.subTest(value=bad):
                self.setUp()
                self.a[self.ids[0]]['relevance'] = bad
                self.assertRefused('whole number from 1 to 5')

    def test_whole_number_written_as_decimal_is_accepted(self):
        self.a[self.ids[0]]['relevance'] = f"{self.truth[self.ids[0]]['relevance']}.0"
        self.analyze()

    def test_rater_missing_a_case_or_rating_an_extra_one(self):
        del self.b[self.ids[0]]
        self.assertRefused('rater B rated 99 of the 100 cases')
        self.setUp()
        self.a['extra_case'] = dict(self.truth[self.ids[0]])
        self.assertRefused('rater A rated 100 of the 100 cases and 1')

    def test_changed_answer_text_in_a_sheet_is_refused(self):
        args = self.write()
        rows = read_csv(args[1]['A'])
        rows[3]['answer'] = rows[3]['answer'] + ' plus an edited claim'
        write_csv(args[1]['A'], rows)
        with self.assertRaises(ValueError) as caught:
            H.analyze(*args)
        self.assertIn('rater A line 5: answer differs from the original case', str(caught.exception))
        self.assertNotIn('secret', str(caught.exception))

    def test_every_shown_field_is_checked(self):
        for field in ('task', 'request', 'evidence', 'recommended_product_ids', 'answer'):
            with self.subTest(field=field):
                self.setUp()
                args = self.write()
                rows = read_csv(args[1]['B'])
                if field == 'task':
                    rows[0][field] = 'profile' if rows[0][field] == 'explanation' else 'explanation'
                else:
                    rows[0][field] = 'changed'
                write_csv(args[1]['B'], rows)
                with self.assertRaises(ValueError) as caught:
                    H.analyze(*args)
                self.assertIn(f'{field} differs', str(caught.exception))

    def test_whitespace_changes_from_a_spreadsheet_are_accepted(self):
        args = self.write()
        rows = read_csv(args[1]['A'])
        for r in rows:
            r['evidence'] = r['evidence'].replace('\n', '\r\n') + '  '
        write_csv(args[1]['A'], rows)
        H.analyze(*args)

    def test_excel_byte_order_mark_is_accepted(self):
        args = self.write()
        args[1]['A'].write_bytes(b'\xef\xbb\xbf' + args[1]['A'].read_bytes())
        H.analyze(*args)


class ProvenanceTests(AnalysisFixture):
    def test_case_file_not_used_for_the_sheets(self):
        args = list(self.write())
        other = self.tmp / 'other.jsonl'
        other.write_bytes(args[2].read_bytes() + b'\n')
        args[2] = other
        with self.assertRaises(ValueError) as caught:
            H.analyze(*args)
        self.assertIn('not the one the rating sheets were made from', str(caught.exception))

    def test_case_file_not_scored_by_the_judge(self):
        self.meta['input_sha256'] = '0' * 64
        self.assertRefused('not the one the judge scored')

    def test_judge_used_another_rubric(self):
        self.meta['protocol'] = {'files_sha256': {'configs/judge/rubric.txt': '0' * 64}}
        self.assertRefused('different rubrics')
        self.setUp()
        self.meta['protocol'] = {}
        self.assertRefused('different rubrics')

    def test_judge_row_for_an_altered_case(self):
        self.judge_hash_override[self.ids[7]] = '0' * 64
        self.assertRefused(f'judge case {self.ids[7]} does not match the case file')

    def test_sheets_for_other_raters(self):
        args = self.write()
        manifest = json.loads(args[3].read_text())
        manifest['raters'] = ['A', 'C']
        args[3].write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            H.analyze(*args)


class JudgeScoreTests(AnalysisFixture):
    def test_samples_outside_1_to_5_are_refused(self):
        for c in self.ids:                                          # 11..15 would otherwise give "reliable"
            self.judge_samples[c] = [{k: v + 10 for k, v in self.truth[c].items()} for _ in range(20)]
        self.assertRefused('whole-number scores from 1 to 5')

    def test_invalid_sample_values_are_refused(self):
        for bad in (0, 6, True, 4.0, '4', None):
            with self.subTest(value=bad):
                self.setUp()
                self.judge_samples[self.ids[0]][3] = {**self.truth[self.ids[0]], 'fluency': bad}
                self.assertRefused('whole-number scores from 1 to 5')

    def test_missing_or_extra_criterion_in_a_sample(self):
        sample = dict(self.truth[self.ids[0]])
        del sample['fluency']
        self.judge_samples[self.ids[0]][0] = sample
        self.assertRefused()
        self.setUp()
        self.judge_samples[self.ids[0]][0] = {**self.truth[self.ids[0]], 'overall': 3}
        self.assertRefused()

    def test_nonfinite_or_wrong_saved_means_are_refused(self):
        for bad in (float('nan'), float('inf'), '3.0', None, 9.0):
            with self.subTest(value=bad):
                self.setUp()
                means = {k: float(v) for k, v in self.truth[self.ids[0]].items()}
                means['coherence'] = bad
                self.judge_means = {self.ids[0]: means}
                self.assertRefused('saved coherence mean')

    def test_evaluation_mode_needs_50_explanations_and_50_profiles(self):
        self.ids = [c for c in self.ids if int(c.split('_')[1]) < 20]        # 20 + 20 cases
        self.a = {c: self.a[c] for c in self.ids}
        self.b = {c: self.b[c] for c in self.ids}
        self.assertRefused('50 explanations and 50 profiles')

    def test_failed_or_unlabelled_judge_runs(self):
        self.meta['status'] = 'FAIL'
        self.assertRefused('complete PASS run')
        self.setUp()
        self.meta['synthetic_smoke'] = True                         # says smoke while the mode says evaluation
        self.assertRefused('evaluation or smoke mode')
        self.setUp()
        self.meta['mode'] = 'pilot'
        self.assertRefused('evaluation or smoke mode')


class CommandTests(AnalysisFixture):
    def argv(self, args, out):
        scores, ratings, cases, manifest = args
        return ['analyze', '--scores', str(scores), '--cases', str(cases), '--sheets-manifest', str(manifest),
                '--rating', f"A={ratings['A']}", '--rating', f"B={ratings['B']}", '--output', str(out)]

    def test_analyze_writes_once_and_holds_no_case_text(self):
        out = self.tmp / 'agreement'
        argv = self.argv(self.write(), out)
        quiet(H.main, argv)
        for name in ('agreement.json', 'agreement.md'):
            self.assertNotIn('secret answer text', (out / name).read_text())
        result = json.loads((out / 'agreement.json').read_text())
        self.assertEqual(result['provenance']['rubric_sha256'], RUBRIC_SHA)
        self.assertIn('| faithfulness |', (out / 'agreement.md').read_text())
        with self.assertRaises(SystemExit):
            quiet(H.main, argv)

    def test_same_label_twice_is_refused(self):
        scores, ratings, cases, manifest = self.write()
        with self.assertRaises(SystemExit):
            quiet(H.main, ['analyze', '--scores', str(scores), '--cases', str(cases),
                           '--sheets-manifest', str(manifest), '--rating', f"A={ratings['A']}",
                           '--rating', f"A={ratings['B']}", '--output', str(self.tmp / 'x')])


if __name__ == '__main__':
    unittest.main()
