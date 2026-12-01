# Complete the existing Airflow refresh backup

Prepared for Abhinita Sanabada on November 30 2026. The prior run already succeeded. This procedure archives that run; it does not trigger another ETL run or replace the frozen experiment.

## Access and inspect

Use the existing EC2 instance i-0cb4f5779d3c5a3ee in us-east-2, account 282031057764, via Session Manager, or refresh credentials for that account. Do not share keys in chat. If stopped, start that existing instance for this backup session. Keep the DAG paused.

In Session Manager:

```bash
cd "$HOME/data298-deployment/repo"
aws sts get-caller-identity --region us-east-2
find pipeline_runs -mindepth 2 -maxdepth 2 -name run_status.json -print
sudo docker compose --env-file .env -f orchestration/compose.yaml ps
```

Inspect each candidate run_status.json using `python3 -m json.tool PATH`. Select the publication with seven PASS notebook records, execution around November 25 03:24–03:33 UTC, and the documented refresh identity. The run's logical date is 2025-01-01, not its execution date. Do not pick a run solely because it is newest. If more than one matches, resolve the identity before continuing.

If scheduler is running, verify the DAG is paused and no run is active:

```bash
sudo docker compose --env-file .env -f orchestration/compose.yaml exec -T airflow-scheduler airflow dags list --output table
sudo docker compose --env-file .env -f orchestration/compose.yaml exec -T airflow-scheduler airflow dags list-runs --dag-id recsys_data_pipeline --output table
```

The archive does not require Airflow services to run. If the stack is stopped, leave it stopped. If a run is active, wait for it to finish before archival/shutdown.

## Prepare and upload

Use the helpers under `scripts/aws/` from this branch or its exact reviewed commit. Fetch the commit and export only the two helpers to a separate directory; do not switch the deployed checkout or pull unrelated changes. Select the exact observed record path below; replace RUN_KEY with its directory name.

```bash
python3 "$HOME/airflow-backup-tools/archive_airflow_refresh.py" \
  --repo "$HOME/data298-deployment/repo" \
  --record "$HOME/data298-deployment/repo/pipeline_runs/RUN_KEY/run_status.json" \
  --output "$HOME/airflow-refresh-backup.tar.gz"
bash "$HOME/airflow-backup-tools/upload_refresh_archive.sh" "$HOME/airflow-refresh-backup.tar.gz"
```

Choose a new local archive filename for a retry. The preparation helper requires PASS publication and quality reports, twelve successful leakage checks, seven successful notebook records, and matching manifest byte counts and SHA-256 hashes. It includes only the selected publication, processed data and reports. It excludes raw downloads, executed notebooks, Docker volumes and the repository .env. It rejects symlinks, unsafe paths and source changes detected during archival, and verifies archive members before printing PASS.

The upload helper checks the AWS account, validates archive contents, uploads to a unique refresh-runs/backup-UUID/ prefix, downloads it again, compares SHA-256 and bytes, and records a verification receipt. It never writes the frozen/ or warehouse/ prefixes. An interrupted upload can leave an incomplete prefix: require verified.json and a matching archive hash before consuming it. Local checks do not prove cloud permissions or cloud success.

## Finish and record evidence

Keep the local archive and receipt until the team accepts the backup. Attach the S3 URI, archive SHA-256, receipt timestamp, run key, task-state evidence and final Stopped confirmation to DAT-89. S3 data is controlled team storage; do not upload the archive to GitHub.

If the stack is running and no run is active:

```bash
sudo docker compose --env-file .env -f orchestration/compose.yaml exec -T airflow-scheduler airflow dags pause recsys_data_pipeline --yes
sudo docker compose --env-file .env -f orchestration/compose.yaml down
```

Do not use down -v. Stop the EC2 instance through its console and wait for Stopped. Do not terminate it. If the stack was already stopped, no Compose startup is needed.

After verified archival, DAT-89 can be closed if its remaining acceptance criteria are satisfied. DAT-91 still requires final-report completion.

## Sources

- [Merged deployment runbook](https://github.com/Ashley96yy/data298a-team5-topic22/blob/main/docs/deployment/aws_airflow.md)
- [Publication and quality-gate implementation](https://github.com/Ashley96yy/data298a-team5-topic22/blob/main/pipeline/airflow_tasks.py)
- [Deployment PR 28](https://github.com/Ashley96yy/data298a-team5-topic22/pull/28)

## Local verification

```bash
python3 -m unittest tests.test_archive_airflow_refresh -v
bash -n scripts/aws/upload_refresh_archive.sh
```

Synthetic tests verify archive creation, corrupt inputs, failed quality gates, run-path mismatches, symlinks, path traversal and preservation of existing archives. Two additional tests exercise the upload script with a fake AWS CLI: a successful readback produces a verification receipt; a corrupted readback fails without publishing a receipt. Real AWS upload/readback has not been executed by these tests.
