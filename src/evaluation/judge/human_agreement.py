"""Human agreement check for the G-Eval judge (docs/metrics_commitment.md, G-Eval row).

Two team members score the same cases independently, without seeing the judge's scores. For each criterion the
check reports the Spearman correlation between the judge's 20-sample mean and the mean of the two human scores,
and the agreement between the two people. A criterion whose judge scores do not correlate positively with the
human scores (Spearman rho at most 0, or p at least 0.05) is reported as unreliable.

Two steps:

    # 1. Before anyone rates: one blinded sheet per rater, from the same case file the judge scores.
    python -m src.evaluation.judge.human_agreement sheets --cases frozen_cases.jsonl \
        --output results/human_rating_sheets --raters A B

    # 2. After both sheets are filled in and the judge run has passed:
    python -m src.evaluation.judge.human_agreement analyze \
        --scores results/judge_final_attempt1/scores.jsonl --cases frozen_cases.jsonl \
        --sheets-manifest results/human_rating_sheets/manifest.json \
        --rating A=results/human_rating_sheets/rater_A.csv --rating B=results/human_rating_sheets/rater_B.csv \
        --output results/human_agreement_attempt1

Sheets hold the real requests, evidence and answers, so they belong in controlled storage, not in Git. The analysis
output holds only case counts and statistics.

Before computing anything, the analysis checks that the case file is the one both the sheets and the judge used,
that the raters' instructions and the judge used the same rubric, that every judge row matches its case, that every
judge sample is a whole number from 1 to 5, that each sheet row still shows the original case text, and, in
evaluation mode, that there are exactly 50 explanations and 50 profiles.

Decisions: the committed reliable/unreliable rule is applied per criterion on all scored cases together. The same
statistics for explanations and for profiles separately are reported next to it as a check and are not used for the
decision. Rater agreement is the quadratic-weighted Cohen's kappa on the 1 to 5 scale, with exact and within-one
agreement. Intervals are 95% percentile bootstrap intervals over cases (10,000 resamples, seed 2026).
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

from .run import CRITERIA, RUBRIC, load_config, validate_cases

SEED = 2026
N_BOOTSTRAP = 10_000
ALPHA = 0.05
TASKS = ('explanation', 'profile')
SHEET_FIELDS = ('row', 'case_id', 'task', 'request', 'evidence', 'recommended_product_ids', 'answer',
                *CRITERIA, 'comment')
_RATER = re.compile(r'[A-Za-z0-9_-]{1,20}')
_SCORE = re.compile(r'[1-5](\.0+)?')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_new(path, text):
    with Path(path).open('x', encoding='utf-8') as f:
        f.write(text)


# ----------------------------------------------------------------------------------------------------------- sheets

SHEET_TEXT_FIELDS = ('task', 'request', 'evidence', 'recommended_product_ids', 'answer')


def sheet_text(case):
    """The case content shown to a rater; the analysis rebuilds it to check the sheet was not altered."""
    return {'task': case['task'], 'request': case['request'],
            'evidence': '\n'.join(f"{e['product_id']}: {e['text']}" for e in case['evidence']),
            'recommended_product_ids': ', '.join(case['recommended_product_ids']), 'answer': case['answer']}


def _same_text(a, b):
    """Equal apart from whitespace, so a sheet saved by a spreadsheet program still matches."""
    return ' '.join(str(a).split()) == ' '.join(str(b).split())


def read_cases(data, mode):
    cases = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
    validate_cases(cases, load_config(), mode)              # evaluation mode: exactly 50 explanations and 50 profiles
    return {c['case_id']: c for c in cases}

def human_instructions(rubric_text):
    """The judge's fixed steps and anchors, so humans and the judge use the same scale."""
    start = rubric_text.index('Fixed evaluation steps:')
    steps = rubric_text[start:].replace(' Output the four scores as JSON.', '')
    return ('# Rating instructions\n\n'
            'Score every row on the four criteria, each a whole number from 1 to 5, in the columns of the same '
            'name. Rate on your own and do not discuss cases with the other rater until both sheets are '
            'finished. The sheet does not show which model wrote the text or what the judge scored, and the '
            'rows are in a different order for each rater. The comment column is optional.\n\n'
            'These are the same steps and anchors the judge uses:\n\n' + steps.strip() + '\n')


def make_sheets(cases_path, output, raters, mode='evaluation'):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output} exists; rating sheets are never overwritten')
    if len(raters) != 2 or len(set(raters)) != 2 or not all(_RATER.fullmatch(r) for r in raters):
        raise ValueError('give two different rater labels (letters, digits, - or _)')
    data = Path(cases_path).read_bytes()
    cases = sorted(read_cases(data, mode).values(), key=lambda c: c['case_id'])
    streams = np.random.SeedSequence(SEED).spawn(len(raters))
    output.mkdir(parents=True)
    orders = {}
    for rater, stream in zip(raters, streams):
        order = np.random.default_rng(stream).permutation(len(cases))
        orders[rater] = [cases[i]['case_id'] for i in order]
        with (output / f'rater_{rater}.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
            writer.writeheader()
            for row, i in enumerate(order, start=1):
                c = cases[i]                                      # generator_family is deliberately left out
                writer.writerow({'row': row, 'case_id': c['case_id'], **sheet_text(c),
                                 **{k: '' for k in CRITERIA}, 'comment': ''})
    write_new(output / 'instructions.md', human_instructions(RUBRIC.read_text()))
    manifest = {'purpose': 'blinded human rating sheets for the G-Eval agreement check',
                'cases_sha256': sha256_bytes(data), 'n_cases': len(cases),
                'n_by_task': {t: sum(c['task'] == t for c in cases) for t in TASKS},
                'mode': mode, 'raters': list(raters), 'seed': SEED,
                'order_method': 'SeedSequence(2026).spawn(2), one random order of the cases per rater',
                'rubric_sha256': sha256_bytes(RUBRIC.read_bytes()),
                'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    write_new(output / 'manifest.json', json.dumps(manifest, indent=2) + '\n')
    return manifest


# ---------------------------------------------------------------------------------------------------------- analyze

def case_sha256(case):
    """The hash the judge runner records for each case (src/evaluation/judge/run.py)."""
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()


def _valid_score(v):
    return type(v) is int and 1 <= v <= 5


def load_judge(scores_path):
    """Judge criterion means by case, from a complete PASS run. Every sample and saved mean is checked."""
    scores_path = Path(scores_path)
    data = scores_path.read_bytes()
    meta_bytes = scores_path.with_name('run_metadata.json').read_bytes()
    meta = json.loads(meta_bytes)
    rows = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
    if (meta.get('status') != 'PASS' or meta.get('cases_completed') != len(rows)
            or meta.get('cases_expected') != len(rows) or not rows):
        raise ValueError('the judge run is not a complete PASS run')
    if meta.get('mode') not in ('evaluation', 'smoke') or meta.get('synthetic_smoke') is not (meta['mode'] == 'smoke'):
        raise ValueError('the judge run must state its evaluation or smoke mode')
    judge = {}
    for r in rows:
        cid = r.get('case_id')
        if not isinstance(cid, str) or cid in judge or r.get('task') not in TASKS:
            raise ValueError('judge scores need unique case IDs and a known task')
        samples, saved = r.get('samples'), r.get('scores')
        if not isinstance(samples, list) or len(samples) != 20:
            raise ValueError(f'judge case {cid}: 20 samples are required')
        if any(not isinstance(x, dict) or set(x) != set(CRITERIA) or not all(_valid_score(x[k]) for k in CRITERIA)
               for x in samples):
            raise ValueError(f'judge case {cid}: every sample needs four whole-number scores from 1 to 5')
        if not isinstance(saved, dict) or set(saved) != set(CRITERIA):
            raise ValueError(f'judge case {cid}: saved means must cover the four criteria')
        means = {k: sum(x[k] for x in samples) / 20 for k in CRITERIA}
        for k in CRITERIA:
            v = saved[k]
            if type(v) not in (int, float) or not np.isfinite(v) or abs(v - means[k]) > 1e-9:
                raise ValueError(f'judge case {cid}: saved {k} mean is invalid or differs from its samples')
        judge[cid] = {'task': r['task'], 'case_sha256': r.get('case_sha256'), **means}
    return judge, meta, {'mode': meta['mode'], 'scores_sha256': sha256_bytes(data),
                         'run_metadata_sha256': sha256_bytes(meta_bytes)}


def load_ratings(path):
    """{case_id: {'task', criterion: int}} from one filled-in sheet. Errors name rows, never the text."""
    path = Path(path)
    data = path.read_bytes()
    reader = csv.DictReader(data.decode('utf-8-sig').splitlines(keepends=True))
    missing_columns = {'case_id', *SHEET_TEXT_FIELDS, *CRITERIA} - set(reader.fieldnames or ())
    if missing_columns:
        raise ValueError(f'{path.name} is missing columns {sorted(missing_columns)}')
    ratings, problems = {}, []
    for n, row in enumerate(reader, start=2):
        cid = (row.get('case_id') or '').strip()
        if not cid or cid in ratings:
            problems.append(f'line {n}: missing or repeated case_id')
            continue
        entry = {'task': (row.get('task') or '').strip(), 'line': n,
                 'text': {f: row.get(f) or '' for f in SHEET_TEXT_FIELDS}}
        for k in CRITERIA:
            value = (row.get(k) or '').strip()
            if not _SCORE.fullmatch(value):
                problems.append(f'line {n}: {k} must be a whole number from 1 to 5')
            else:
                entry[k] = int(float(value))
        ratings[cid] = entry
    if problems:
        shown = problems[:10] + ([f'... and {len(problems) - 10} more'] if len(problems) > 10 else [])
        raise ValueError(f'{path.name}: ' + '; '.join(shown))
    return ratings, sha256_bytes(data)


def _rank_rows(x):
    return stats.rankdata(x, axis=-1)


def _pearson_rows(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    den = np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (x * y).sum(axis=-1) / den, np.nan)


def spearman_rows(x, y):
    """Spearman rho for each row of x and y (average ranks for ties); nan where a row is constant."""
    return _pearson_rows(_rank_rows(x), _rank_rows(y))


def weighted_kappa_rows(a, b):
    """Quadratic-weighted Cohen's kappa for each row, with the marginals of that row.

    With quadratic weights, kappa = 1 - mean((a-b)^2) / (var(a) + var(b) + (mean(a)-mean(b))^2), population
    variances, which equals the confusion-matrix form. nan when the denominator is 0.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    observed = ((a - b) ** 2).mean(axis=-1)
    expected = a.var(axis=-1) + b.var(axis=-1) + (a.mean(axis=-1) - b.mean(axis=-1)) ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(expected > 0, 1 - observed / expected, np.nan)


def _interval(values):
    values = values[np.isfinite(values)]
    if len(values) < N_BOOTSTRAP * 0.99:                        # too many constant resamples to trust
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def _num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def criterion_stats(judge, rater_a, rater_b, rng_index):
    """All statistics for one criterion on one group of cases (arrays aligned by case)."""
    human = (rater_a + rater_b) / 2
    n = len(judge)
    result = {'n_cases': n}
    if n == 0:
        return {**result, 'rho': None, 'p_value': None, 'rho_interval': None,
                'undefined_reason': 'no_cases', 'rater_agreement': None}
    if n < 3 or np.ptp(judge) == 0 or np.ptp(human) == 0:
        result.update(rho=None, p_value=None, rho_interval=None,
                      undefined_reason='fewer_than_3_cases' if n < 3 else 'constant_scores')
    else:
        rho, p = stats.spearmanr(judge, human)
        result.update(rho=float(rho), p_value=float(p), undefined_reason=None,
                      rho_interval=_interval(spearman_rows(judge[rng_index], human[rng_index])))
    kappa = weighted_kappa_rows(rater_a, rater_b)
    result['rater_agreement'] = {
        'weighted_kappa': _num(kappa),
        'weighted_kappa_interval': (_interval(weighted_kappa_rows(rater_a[rng_index], rater_b[rng_index]))
                                    if np.isfinite(kappa) else None),
        'exact': float(np.mean(rater_a == rater_b)),
        'within_one': float(np.mean(np.abs(rater_a - rater_b) <= 1)),
        'rater_spearman': _num(spearman_rows(rater_a, rater_b)) if n >= 3 else None,
    }
    return result


def verdict(s):
    if s['rho'] is None:
        return 'unreliable', f"correlation undefined, {s['undefined_reason'].replace('_', ' ')}"
    if s['rho'] <= 0:
        return 'unreliable', 'rho is not positive'
    if s['p_value'] >= ALPHA:
        return 'unreliable', 'p is at least 0.05'
    return 'reliable', 'rho > 0 and p < 0.05'


def check_provenance(cases_path, manifest_path, judge, meta, raters):
    """Tie the case file, the sheets manifest, the judge run and both sheets to the same cases and rubric."""
    cases_bytes = Path(cases_path).read_bytes()
    manifest = json.loads(Path(manifest_path).read_bytes())
    cases_hash = sha256_bytes(cases_bytes)
    if manifest.get('cases_sha256') != cases_hash:
        raise ValueError('the case file is not the one the rating sheets were made from')
    if meta.get('input_sha256') != cases_hash:
        raise ValueError('the case file is not the one the judge scored')
    judge_rubric = (meta.get('protocol') or {}).get('files_sha256', {}).get('configs/judge/rubric.txt')
    if not judge_rubric or manifest.get('rubric_sha256') != judge_rubric:
        raise ValueError('the raters\' instructions and the judge used different rubrics')
    if manifest.get('mode') != meta['mode']:
        raise ValueError('the rating sheets and the judge run are in different modes')
    if sorted(manifest.get('raters', [])) != sorted(raters):
        raise ValueError(f"the sheets were made for raters {manifest.get('raters')}, not {sorted(raters)}")
    cases = read_cases(cases_bytes, meta['mode'])
    if set(judge) != set(cases):
        raise ValueError(f'the judge scored {len(set(judge) & set(cases))} of the {len(cases)} cases '
                         f'and {len(set(judge) - set(cases))} cases that are not in the case file')
    for cid, c in cases.items():
        if judge[cid]['task'] != c['task'] or judge[cid]['case_sha256'] != case_sha256(c):
            raise ValueError(f'judge case {cid} does not match the case file')
    for label, ratings in raters.items():
        if set(ratings) != set(cases):
            raise ValueError(f'rater {label} rated {len(set(ratings) & set(cases))} of the {len(cases)} cases '
                             f'and {len(set(ratings) - set(cases))} cases that are not in the case file')
        for cid, entry in ratings.items():
            expected = sheet_text(cases[cid])
            changed = [f for f in SHEET_TEXT_FIELDS if not _same_text(entry['text'][f], expected[f])]
            if changed:
                raise ValueError(f"rater {label} line {entry['line']}: {', '.join(changed)} differs from the "
                                 'original case')
    return {'cases_sha256': cases_hash, 'manifest_sha256': sha256_bytes(Path(manifest_path).read_bytes()),
            'rubric_sha256': judge_rubric}


def analyze(scores_path, rating_paths, cases_path, manifest_path):
    if len(rating_paths) != 2:
        raise ValueError('give exactly two rating sheets')
    judge, meta, judge_info = load_judge(scores_path)
    raters, hashes = {}, {}
    for label, path in rating_paths.items():
        raters[label], hashes[label] = load_ratings(path)
    provenance = check_provenance(cases_path, manifest_path, judge, meta, raters)
    a_label, b_label = list(raters)
    case_ids = sorted(judge)
    groups = {'all': case_ids, **{t: [c for c in case_ids if judge[c]['task'] == t] for t in TASKS}}
    streams = dict(zip(groups, np.random.SeedSequence(SEED).spawn(len(groups))))
    out = {}
    for group, ids in groups.items():
        rng_index = np.random.default_rng(streams[group]).integers(0, len(ids), size=(N_BOOTSTRAP, len(ids))) \
            if ids else np.zeros((N_BOOTSTRAP, 0), dtype=int)
        out[group] = {}
        for k in CRITERIA:
            j = np.array([judge[c][k] for c in ids], float)
            a = np.array([raters[a_label][c][k] for c in ids], float)
            b = np.array([raters[b_label][c][k] for c in ids], float)
            out[group][k] = criterion_stats(j, a, b, rng_index)
    decisions = {}
    for k in CRITERIA:
        label, reason = verdict(out['all'][k])
        decisions[k] = {'verdict': label, 'reason': reason}
    committed = judge_info['mode'] == 'evaluation'
    return {
        'check': 'G-Eval human agreement (docs/metrics_commitment.md)' if committed else
                 'PILOT ONLY: judge run is not in evaluation mode, so this is not the committed check',
        'judge': judge_info, 'provenance': provenance, 'raters': [a_label, b_label], 'rating_sha256': hashes,
        'rule': 'per criterion on all cases: unreliable if Spearman rho <= 0 or p >= 0.05 (two-sided)',
        'decisions': decisions, 'statistics': out,
        'method': {'human_score': 'mean of the two raters', 'judge_score': 'mean of 20 samples',
                   'rater_agreement': 'quadratic-weighted Cohen kappa, exact and within-one agreement',
                   'intervals': f'95% percentile bootstrap over cases, {N_BOOTSTRAP} resamples, seed {SEED}',
                   'groups': 'decision on all cases; explanations and profiles separately as a check only'},
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }


def _f(x, digits=3):
    return 'n/a' if x is None else f'{x:.{digits}f}'


def _p(p):
    return 'n/a' if p is None else ('< 0.0001' if p < 0.0001 else f'{p:.4f}')


def _ci(ci):
    return '' if ci is None else f' [{ci[0]:.3f}, {ci[1]:.3f}]'


def report(result):
    lines = [f"# G-Eval human agreement", '', result['check'], '',
             f"Judge scores sha256 `{result['judge']['scores_sha256']}`. Raters {', '.join(result['raters'])}.", '',
             '## Decision (all cases)', '',
             '| Criterion | n | Spearman rho [95% CI] | p | Verdict |', '|---|---:|---|---:|---|']
    for k in CRITERIA:
        s = result['statistics']['all'][k]
        lines.append(f"| {k} | {s['n_cases']} | {_f(s['rho'])}{_ci(s['rho_interval'])} | {_p(s['p_value'])} "
                     f"| {result['decisions'][k]['verdict']} ({result['decisions'][k]['reason']}) |")
    lines += ['', '## Agreement between the two raters', '',
              '| Group | Criterion | Weighted kappa [95% CI] | Exact | Within one |', '|---|---|---|---:|---:|']
    for group, by_criterion in result['statistics'].items():
        for k in CRITERIA:
            r = by_criterion[k]['rater_agreement']
            if r is None:
                continue
            lines.append(f"| {group} | {k} | {_f(r['weighted_kappa'])}{_ci(r['weighted_kappa_interval'])} "
                         f"| {r['exact']:.0%} | {r['within_one']:.0%} |")
    lines += ['', '## By task (check only, not used for the decision)', '',
              '| Task | Criterion | n | Spearman rho [95% CI] | p |', '|---|---|---:|---|---:|']
    for task in TASKS:
        for k in CRITERIA:
            s = result['statistics'][task][k]
            lines.append(f"| {task} | {k} | {s['n_cases']} | {_f(s['rho'])}{_ci(s['rho_interval'])} "
                         f"| {_p(s['p_value'])} |")
    lines += ['', f"Method: {result['method']['intervals']}. {result['method']['rater_agreement']}.", '']
    return '\n'.join(lines)


# -------------------------------------------------------------------------------------------------------------- CLI

def _rating_arg(text):
    label, sep, path = text.partition('=')
    if not sep or not _RATER.fullmatch(label) or not path:
        raise argparse.ArgumentTypeError('use LABEL=path, for example A=rater_A.csv')
    return label, path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('sheets', help='write one blinded rating sheet per rater')
    s.add_argument('--cases', required=True, help='the same JSONL the judge scores')
    s.add_argument('--output', required=True, help='new directory, outside Git')
    s.add_argument('--raters', nargs=2, default=['A', 'B'])
    s.add_argument('--mode', choices=['evaluation', 'smoke'], default='evaluation',
                   help='smoke only for synthetic practice cases')
    a = sub.add_parser('analyze', help='compare the judge with the two filled-in sheets')
    a.add_argument('--scores', required=True, help='scores.jsonl of a complete judge run')
    a.add_argument('--cases', required=True, help='the case file the judge scored and the sheets came from')
    a.add_argument('--sheets-manifest', required=True, help='manifest.json written by the sheets step')
    a.add_argument('--rating', action='append', type=_rating_arg, required=True, help='LABEL=path, twice')
    a.add_argument('--output', required=True, help='new directory')
    args = parser.parse_args(argv)
    try:
        if args.command == 'sheets':
            m = make_sheets(args.cases, args.output, args.raters, args.mode)
            print(f"wrote {m['n_cases']} cases for raters {', '.join(m['raters'])} to {args.output} "
                  '(contains case text: keep it out of Git)')
            return
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(f'{output} exists; results are never overwritten')
        labels = [label for label, _ in args.rating]
        if len(labels) != len(set(labels)):
            raise ValueError('the two rating sheets need different labels')
        result = analyze(args.scores, dict(args.rating), args.cases, args.sheets_manifest)
        output.mkdir(parents=True)
        write_new(output / 'agreement.json', json.dumps(result, indent=2, allow_nan=False) + '\n')
        write_new(output / 'agreement.md', report(result))
        for k, d in result['decisions'].items():
            print(f"{k}: {d['verdict']} ({d['reason']})")
    except (FileNotFoundError, FileExistsError, KeyError, ValueError, json.JSONDecodeError) as error:
        sys.exit(f'Not run: {error}')


if __name__ == '__main__':
    main()
