#!/usr/bin/env bash
# Upload one prepared archive to a unique refresh prefix, then verify readback.
set -euo pipefail
archive=${1:?Usage: bash upload_refresh_archive.sh /absolute/path/refresh.tar.gz}
test -f "$archive"
account=$(aws sts get-caller-identity --query Account --output text --region us-east-2)
if [ "$account" != 282031057764 ]; then echo 'Wrong AWS account; stopped.' >&2; exit 1; fi
# A private snapshot is the only archive used after this point.
stage_dir=$(mktemp -d)
trap 'rm -rf -- "$stage_dir"' EXIT
staged_archive="$stage_dir/validated.tar.gz"
cp -- "$archive" "$staged_archive"
chmod 400 "$staged_archive"
python3 - "$staged_archive" <<'PY'
import json, sys, tarfile, hashlib
with tarfile.open(sys.argv[1], 'r:gz') as t:
    m=json.load(t.extractfile('archive_manifest.json'))
    if m['status'] != 'PASS' or not m['files']:
        raise ValueError('No verified archive manifest')
    names = t.getnames()
    if len(names) != len(set(names)) or set(names) != set(m['files']) | {'archive_manifest.json'}:
        raise ValueError('Unexpected or duplicate archive members')
    for name,e in m['files'].items():
        if not t.getmember(name).isfile():
            raise ValueError('Non-file archive member')
        f=t.extractfile(name); h=hashlib.sha256(); n=0
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b);n+=len(b)
        if h.hexdigest() != e['sha256'] or n != e['bytes']:
            raise ValueError('Archive member checksum or size mismatch: ' + name)
PY
suffix=$(python3 -c 'import uuid;print(uuid.uuid4())')
s3_uri="s3://data298-team5-artifacts-2026/refresh-runs/backup-$suffix/refresh.tar.gz"
file_hash() {
  python3 - "$1" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], 'rb') as f:
    for block in iter(lambda: f.read(1024 * 1024), b''):
        h.update(block)
print(h.hexdigest())
PY
}
local_hash=$(file_hash "$staged_archive")
aws s3 cp "$staged_archive" "$s3_uri" --region us-east-2 --only-show-errors
aws s3 cp "$s3_uri" "$stage_dir/readback.tar.gz" --region us-east-2 --only-show-errors
remote_hash=$(file_hash "$stage_dir/readback.tar.gz")
test "$local_hash" = "$remote_hash"
cmp "$staged_archive" "$stage_dir/readback.tar.gz"
receipt="$archive.$suffix.verified.json"
python3 - "$s3_uri" "$local_hash" "$receipt" <<'PY'
import datetime,json,sys
with open(sys.argv[3],'x') as f:
    json.dump({'status':'PASS','s3_uri':sys.argv[1],'archive_sha256':sys.argv[2],
      'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'verification':'S3 download SHA-256 and byte comparison match local archive'},f,indent=2)
PY
aws s3 cp "$receipt" "${s3_uri%/*}/verified.json" --region us-east-2 --only-show-errors
printf 'PASS: verified S3 archive %s\nReceipt: %s\n' "$s3_uri" "$receipt"
