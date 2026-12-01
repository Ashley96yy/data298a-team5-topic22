#!/usr/bin/env bash
# Upload one prepared archive to a unique refresh prefix, then verify readback.
set -euo pipefail
archive=${1:?Usage: bash upload_refresh_archive.sh /absolute/path/refresh.tar.gz}
test -f "$archive"
account=$(aws sts get-caller-identity --query Account --output text --region us-east-2)
if [ "$account" != 282031057764 ]; then echo 'Wrong AWS account; stopped.' >&2; exit 1; fi
python3 - "$archive" <<'PY'
import json, sys, tarfile, hashlib
with tarfile.open(sys.argv[1], 'r:gz') as t:
    m=json.load(t.extractfile('archive_manifest.json'))
    assert m['status']=='PASS' and m['files'], 'No verified archive manifest'
    assert set(t.getnames())==set(m['files'])|{'archive_manifest.json'}, 'Unexpected archive members'
    for name,e in m['files'].items():
        assert t.getmember(name).isfile(), 'Non-file archive member'
        f=t.extractfile(name); h=hashlib.sha256(); n=0
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b);n+=len(b)
        assert h.hexdigest()==e['sha256'] and n==e['bytes'], name
PY
suffix=$(python3 -c 'import uuid;print(uuid.uuid4())')
s3_uri="s3://data298-team5-artifacts-2026/refresh-runs/backup-$suffix/refresh.tar.gz"
verify_dir=$(mktemp -d)
local_hash=$(sha256sum "$archive" | cut -d ' ' -f 1)
aws s3 cp "$archive" "$s3_uri" --region us-east-2 --only-show-errors
aws s3 cp "$s3_uri" "$verify_dir/refresh.tar.gz" --region us-east-2 --only-show-errors
remote_hash=$(sha256sum "$verify_dir/refresh.tar.gz" | cut -d ' ' -f 1)
test "$local_hash" = "$remote_hash"
cmp "$archive" "$verify_dir/refresh.tar.gz"
receipt="$archive.$suffix.verified.json"
python3 - "$s3_uri" "$local_hash" "$receipt" <<'PY'
import datetime,json,sys
with open(sys.argv[3],'x') as f:
    json.dump({'status':'PASS','s3_uri':sys.argv[1],'archive_sha256':sys.argv[2],
      'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'verification':'S3 download SHA-256 and byte comparison match local archive'},f,indent=2)
PY
aws s3 cp "$receipt" "${s3_uri%/*}/verified.json" --region us-east-2 --only-show-errors
rm "$verify_dir/refresh.tar.gz"
rmdir "$verify_dir"
printf 'PASS: verified S3 archive %s\nReceipt: %s\n' "$s3_uri" "$receipt"
