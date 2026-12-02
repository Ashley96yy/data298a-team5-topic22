#!/usr/bin/env python3
"""Prepare a verified archive of one published Airflow refresh. No AWS writes."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def prepare(repo, record, output):
    repo = Path(repo).resolve()
    record = Path(record).absolute()
    output = Path(output).absolute()
    if record.is_symlink() or record.name != 'run_status.json':
        raise ValueError('Select a regular run_status.json')
    record = record.resolve()
    key = record.parent.name
    if record != repo / 'pipeline_runs' / key / 'run_status.json':
        raise ValueError('Record must be pipeline_runs/<run-key>/run_status.json')
    snapshots = {}
    def read_json(path):
        data = path.read_bytes()
        snapshots[str(path.relative_to(repo))] = hashlib.sha256(data).hexdigest()
        return json.loads(data)
    status = read_json(record)
    if status.get('status') != 'PASS':
        raise ValueError('Published run is not PASS')
    notebooks = status.get('notebooks', [])
    if len(notebooks) != 7 or any(x.get('status') != 'PASS' for x in notebooks):
        raise ValueError('Seven successful notebook records required')
    work = repo / 'pipeline_data' / 'runs' / key
    processed = work / 'processed'
    if status.get('processed_dir') != str(processed.relative_to(repo)):
        raise ValueError('Published processed_dir does not match this run')
    roots = [record.parent, processed, work / 'reports']
    if any(not p.is_dir() or p.resolve() != p for p in roots):
        raise ValueError('Missing or linked publication, processed, or reports directory')
    files = []
    for root in roots:
        if not root.resolve().is_relative_to(repo):
            raise ValueError('Source escapes repository')
        for p in sorted(root.rglob('*')):
            if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
                raise ValueError('Linked source refused')
            if p.is_file():
                if p.name == '.env' or p.suffix in ('.pem', '.key'):
                    raise ValueError('Unexpected credential-like file')
                files.append(p)
            elif not p.is_dir():
                raise ValueError('Special file refused')
    gate = read_json(work / 'reports' / 'quality_gate.json')
    if gate.get('status') != 'PASS':
        raise ValueError('Quality gate is not PASS')
    leakage = read_json(processed / 'leakage_report.json')
    checks = leakage.get('checks', {})
    if leakage.get('all_passed') is not True or len(checks) != 12 or any(v is not True for v in checks.values()):
        raise ValueError('Leakage report must pass all twelve checks')
    manifest = read_json(processed / 'manifest.json')['processed_files']
    required = {'leakage_report.json', 'dataset_info.json', 'interactions.parquet', 'sequences.parquet', 'clients/clients.parquet'}
    if not required.issubset(manifest):
        raise ValueError('Required manifest entries missing')
    before = {str(p.relative_to(repo)): {'sha256': sha(p), 'bytes': p.stat().st_size} for p in files}
    if any(before.get(n, {}).get('sha256') != h for n, h in snapshots.items()):
        raise ValueError('Validation records changed before archival')
    for name, entry in manifest.items():
        p = processed / name
        if not p.resolve().is_relative_to(processed.resolve()) or p not in files:
            raise ValueError(f'Invalid manifest path: {name}')
        if before[str(p.relative_to(repo))] != {'sha256': entry['sha256'], 'bytes': entry['bytes']}:
            raise ValueError(f'Manifest mismatch: {name}')
    if any(output.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError('Archive destination must be outside source directories')
    metadata = {'run_key': key, 'status': 'PASS', 'skip_reviews': status.get('skip_reviews'),
                'scope': 'Refresh publication, processed tables and reports; not frozen experiment data', 'files': before}
    # Exclusive creation preserves previous archives. Failed files are removed.
    with output.open('xb') as raw:
        try:
            with tarfile.open(fileobj=raw, mode='w:gz') as tar:
                for p in files:
                    tar.add(p, arcname=str(p.relative_to(repo)), recursive=False)
                content = (json.dumps(metadata, indent=2) + '\n').encode()
                info = tarfile.TarInfo('archive_manifest.json')
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
            raw.flush()
            with tarfile.open(output, 'r:gz') as tar:
                for name, entry in before.items():
                    f = tar.extractfile(name)
                    h = hashlib.sha256()
                    count = 0
                    for block in iter(lambda: f.read(1024 * 1024), b''):
                        count += len(block)
                        h.update(block)
                    if h.hexdigest() != entry['sha256'] or count != entry['bytes']:
                        raise ValueError(f'Archive content mismatch: {name}')
            after_files = {str(p.relative_to(repo)) for root in roots for p in root.rglob('*') if p.is_file()}
            if after_files != set(before) or any(sha(repo / n) != e['sha256'] for n, e in before.items()):
                raise ValueError('Sources changed during archival')
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    result = {'status': 'PASS', 'archive': str(output), 'sha256': sha(output), 'run_key': key,
              'files': len(files), 's3_verified': False}
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.repo, args.record, args.output)
