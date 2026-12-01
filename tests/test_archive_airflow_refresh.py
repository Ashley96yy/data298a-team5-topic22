import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import os
import subprocess
from scripts.aws.archive_airflow_refresh import prepare

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.work = self.repo/'pipeline_data/runs/test-run'
        self.processed = self.work/'processed'
        self.record = self.repo/'pipeline_runs/test-run/run_status.json'
        self.record.parent.mkdir(parents=True)
        self.processed.mkdir(parents=True)
        (self.work/'reports').mkdir()
        data = {'leakage_report.json': json.dumps({'all_passed':True,'checks':{str(i):True for i in range(12)}}),
                'dataset_info.json':'{}','interactions.parquet':'fixture','sequences.parquet':'fixture', 'clients/clients.parquet':'fixture'}
        manifest = {}
        for name, content in data.items():
            p=self.processed/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
            manifest[name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        (self.processed/'manifest.json').write_text(json.dumps({'processed_files':manifest}))
        (self.work/'reports/quality_gate.json').write_text('{"status":"PASS"}')
        self.record.write_text(json.dumps({'status':'PASS','notebooks':[{'status':'PASS'}]*7,
            'processed_dir':'pipeline_data/runs/test-run/processed','skip_reviews':True}))
        self.out=self.repo/'archive.tar.gz'
    def run_archive(self):
        with contextlib.redirect_stdout(io.StringIO()):return prepare(self.repo,self.record,self.out)
    def test_valid_archive(self):
        result=self.run_archive();self.assertEqual(result['status'],'PASS');self.assertFalse(result['s3_verified'])
    def test_corrupt_input_refused(self):
        (self.processed/'sequences.parquet').write_text('changed')
        with self.assertRaises(ValueError):self.run_archive()
        self.assertFalse(self.out.exists())
    def test_existing_output_preserved(self):
        self.out.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):self.run_archive()
        self.assertEqual(self.out.read_bytes(),b'keep')
    def test_failed_gate_refused(self):
        (self.work/'reports/quality_gate.json').write_text('{"status":"FAIL"}')
        with self.assertRaises(ValueError):self.run_archive()
    def test_symlink_refused(self):
        (self.processed/'link').symlink_to(self.record)
        with self.assertRaises(ValueError):self.run_archive()
    def test_manifest_traversal_refused(self):
        p=self.processed/'manifest.json'; m=json.loads(p.read_text());m['processed_files']['../../escape']={'bytes':0,'sha256':'x'};p.write_text(json.dumps(m))
        with self.assertRaises(ValueError):self.run_archive()
    def test_mismatched_run_refused(self):
        d=json.loads(self.record.read_text());d['processed_dir']='pipeline_data/runs/another/processed';self.record.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_archive()
    def upload(self, corrupt=False):
        self.run_archive()
        bindir=self.repo/'bin';bindir.mkdir()
        fake=bindir/'aws'
        fake.write_text("""#!/usr/bin/env python3
import os,sys,shutil
from pathlib import Path
a=sys.argv[1:]
if a[:2]==['sts','get-caller-identity']:
 print('282031057764');sys.exit(0)
assert a[:2]==['s3','cp']
def path(s):
 return Path(os.environ['FAKE_S3'])/s.removeprefix('s3://') if s.startswith('s3://') else Path(s)
src,dst=path(a[2]),path(a[3]);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
if a[2].startswith('s3://') and os.environ.get('CORRUPT')=='1':dst.write_bytes(b'corrupted readback')
""")
        fake.chmod(0o755)
        env=dict(os.environ, PATH=str(bindir)+os.pathsep+os.environ['PATH'], FAKE_S3=str(self.repo/'s3'), TMPDIR=str(self.repo), CORRUPT='1' if corrupt else '0')
        script=Path(__file__).resolve().parents[1]/'scripts/aws/upload_refresh_archive.sh'
        return subprocess.run(['bash',str(script),str(self.out)],env=env,capture_output=True,text=True)
    def test_upload_verified_receipt(self):
        result=self.upload();self.assertEqual(result.returncode,0,result.stderr)
        receipts=list((self.repo/'s3').rglob('verified.json'));self.assertEqual(len(receipts),1)
        self.assertEqual(json.loads(receipts[0].read_text())['status'],'PASS')
    def test_upload_corrupt_readback_no_receipt(self):
        result=self.upload(corrupt=True);self.assertNotEqual(result.returncode,0)
        self.assertFalse(list((self.repo/'s3').rglob('verified.json')))
if __name__=='__main__':unittest.main()
