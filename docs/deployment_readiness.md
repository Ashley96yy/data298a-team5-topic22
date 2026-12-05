# Deployment evidence and serving acceptance

Written by: Abhinita Sanabada

Status updated December 4, 2026 (Pacific time).

The EC2-hosted distilled Model 1 demo passed functional checks and an independent
hosted recheck by Ashley (Yuyao Ding) on December 4. The existing successful
Airflow refresh was archived to S3 and downloaded again with matching SHA-256
and bytes. These results supersede the November 25 pending-deployment notes.
No ETL, training, or benchmark evaluation was rerun for this acceptance.

## AWS pipeline and archive

- Frozen data: 22 files verified against manifest SHA-256
  `e4b7801c0d9ea27d0b39a6af253ac154d6f4a7181d8a7c1dc31d651a050af0e5`.
- DuckDB: 13 source tables and 42 quality checks; warehouse files were uploaded
  to `s3://data298-team5-artifacts-2026/warehouse/aws_run_001/` and downloaded
  for byte comparison. See [the warehouse runbook](../scripts/aws/README.md).
- Airflow: the existing run `20250101T000000Z-f7967ea9acc385e0` completed
  November 25, 03:24–03:33 UTC. All nine tasks succeeded; the saved record and
  hosted monitor showed seven notebook steps and 12 leakage checks passing.
  See [the run record](deployment/aws_airflow.md).
- Refresh scope: `skip_reviews=true`; this metadata/ratings refresh remains
  separate from the approved frozen model experiment.
- December 4 archive: 68 files. The uploader reported PASS after S3 download,
  SHA-256 verification and byte comparison. The receipt timestamp is
  `2026-12-04T21:33:08.710492+00:00` (1:33 PM Pacific).

Archive URI:

```text
s3://data298-team5-artifacts-2026/refresh-runs/backup-045269f6-dc78-45f6-b9ec-d5be09474107/refresh.tar.gz
```

Archive SHA-256:

```text
2fb21c4aca8d45f0d745b7055838200b514a810d4a6935d89d2ab159873793eb
```

The operator's receipt was saved on EC2 as
`/home/ssm-user/airflow-refresh-backup-20261204.tar.gz.045269f6-dc78-45f6-b9ec-d5be09474107.verified.json`.
Its verification field states: “S3 download SHA-256 and byte comparison match local archive”.
The receipt screenshot is reproduced in Appendix D of T5.A7.docx. This is real
AWS readback evidence, separate from the helper's synthetic tests and from its
pre-upload `s3_verified:false` output.

[DAT-89 completion](https://linear.app/data298ateam5/issue/DAT-89/deploy-the-pipeline-on-aws#comment-65353eb5)
and [DAT-120](https://linear.app/data298ateam5/issue/DAT-120/fix-review-findings-on-pr-37-airflow-refresh-archive)
record this completed scope.

## Hosted Model 1 acceptance

- Deployed code: `ad76ca945bde05790196a22b77b0c012e8f7c9a0`.
- Runtime: Python 3.11, CPU PyTorch 2.8.0, Docker, Streamlit on port 8501.
- Checkpoint: `distilled_text_e5_s43/best.pt`, SHA-256
  `fb02f5390d02f0ecc003c560783f5452af393865be2bc0249eeb558750f24f5b`.
- Docker image: `sha256:d066038ec081b778a52c099513ee9dc421ad2b3d83fb3a63b427285e418d5c62`.
- Operator checks: ten recommendations for a four-item history; adding a product
  updated the ranking and excluded the selected product; five/ten result counts
  worked; clearing history selected the popularity fallback.
- Independent hosted recheck: Ashley confirmed ten recommendations, history
  increasing from five to six after adding an item, updated rankings excluding
  that item, and the empty-history popularity fallback. The Pipeline Monitor
  showed the November 25 run PASS, seven notebook steps, 12 leakage checks and
  501,399 interactions.

Evidence: [operator acceptance](https://linear.app/data298ateam5/issue/DAT-90/complete-model-1-integration-and-serving#comment-06fc80b0)
and [Ashley’s independent acceptance](https://linear.app/data298ateam5/issue/DAT-90/complete-model-1-integration-and-serving#comment-a525e273).

The latest address observed during the December 4 access check was
`http://18.220.11.87:8501`. This is a historical, on-demand EC2 address, not a
permanent endpoint. Access is restricted by source IP and the address can change
after a stop/start. Request the current address and access from Abhinita before
reviewing. These functional checks do not establish latency or ranking accuracy.

### Serving scope

DAT-90 covers the verified distilled Model 1 student from PR #38 and item-text
fusion from PR #17. Qwen-generated profiles are training-time inputs; serving
restores the trained student checkpoint and does not call a live Qwen endpoint.
The earlier Qwen-endpoint wording is superseded for this ticket. The multi-agent
prototype remains design-only for 298A; live agent/LLM serving is not claimed.

### Shutdown and scheduling limits

Airflow Compose showed no running services during the December 4 archival
session. The November 25 record documents a paused DAG and stopped instance at
that time. A new final EC2 stopped-state capture after the December 4 hosted
recheck has not been independently verified here. Recurring scheduling and a
forced-failure alert test are not established by this acceptance record.

For current Model 1 provisioning see [the demo instructions](demo.md). The
following historical Model 0 instructions remain for reproducibility.

## Historical Model 0 local setup (November 10)

The paths below are relative to the repository root of the prepared local
checkout; a fresh Git clone does not contain these ignored artifacts.

- `data/processed/items.parquet`: matches the frozen manifest.
- `app/artifacts/`: item display table, popularity counts, Markov transitions,
  200 example training histories and an artifact manifest with hashes.
- `app/model/model0_seed42.pt`: the original winning checkpoint, SHA-256
  `54ca6cba54f956af7b6189c5c0b98cf30d55e6412f412f7b92b184d89cbd89e9`.

These directories are ignored by Git. Generated artifacts contain product data
and example user histories; the team’s artifact/access decision is still pending.
No artifacts, histories or weights were uploaded to GitHub by this preparation.

## Run the prepared demo locally

From the project folder:

```sh
source .venv/bin/activate
export SASREC_CHECKPOINT="$PWD/app/model/model0_seed42.pt"
export SASREC_CHECKPOINT_SHA256=54ca6cba54f956af7b6189c5c0b98cf30d55e6412f412f7b92b184d89cbd89e9
python -m streamlit run app/Recommendations.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit. Select `sasrec`, load a real example
user, and verify that ten live recommendations appear. An empty history uses
popularity even when SASRec is selected. Check the pipeline-monitor page as a
separate view. Stop the local server with Ctrl+C.

## Rebuild on another machine

Use Python 3.11 and a reviewed checkout. Install `app/requirements-sasrec.txt`
for the trained SASRec demo; `app/requirements.txt` alone serves only the baseline
models and does not install PyTorch.

```sh
python -m pip install -r app/requirements-sasrec.txt
python -m src.serving.recommend --processed data/processed --out app/artifacts
```

The builder needs the original `manifest.json`, `items.parquet` and
`sequences.parquet`. Transfer the verified checkpoint separately. Use both
SASREC environment variables above; the adapter verifies checkpoint and artifact
hashes and the frozen-data identity before registering the model.

For a host that supports an explicit start command, set its working directory to
the repository root and use:

```sh
python -m streamlit run app/Recommendations.py --server.address 0.0.0.0 --server.port "${PORT:-8501}"
```

The artifacts must exist at `app/artifacts/` when the app starts. The model path
is configurable through `SASREC_CHECKPOINT`. A host that automatically discovers
requirements needs its install behavior checked: selecting the baseline-only
requirements file will not prepare SASRec. Host-specific artifact delivery and
access must be configured for the chosen demo host. The existing EC2 pipeline
deployment does not install or publish this Streamlit service automatically.

## Verification evidence

[Local verification record](project_notes/demo_readiness_20261110/verification.json)
records the tested versions, input/output hashes and test scope.
[Existing-test output](project_notes/demo_readiness_20261110/test_results.txt)
records all 30 passing tests. Python was 3.11.14 and PyTorch 2.8.0 on this local
machine; that differs from the historical Colab training environment, which is
retained in the training records. These are November 10 results; the tests and
benchmark inference were not rerun for the November 25 documentation update.
