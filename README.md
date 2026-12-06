# DATA 298A Team 5, Topic 22: Personalization and Recommendation Under Privacy Constraints

San José State University, DATA 298A (Fall 2026). Team: Yuyao Ding, Disha Rawat, Abhinita Sanabada, Sneha Tumkur Narendra, Ruchika Chaurasia.

This repository holds the code, frozen-data checks, run records and evaluation results for the first half of a two-semester project. The question for 298A is whether
LLM-written user knowledge, used only at training time, improves a compact sequential recommender, and how much of that gain survives proper controls.
The privacy models (federated, on-device, differentially private) are planned for DATA 298B.

## Status (December 2026)

| Part | State |
|---|---|
| Frozen dataset, leakage checks, SHA-256 manifest | Done |
| Model 0: SASRec baseline, grid search, three-seed test evaluation, reference baselines | Done |
| Model 1: SASRec with LLM-profile distillation and item-text fusion, controls, significance tests | Done |
| Exploratory arms: UMAP reduction, item-text-only SASRec | Done (post hoc; exploratory paired tests reported below) |
| Airflow pipeline, DuckDB warehouse, EC2 validation | Done; existing refresh archived to S3 with verified download, SHA-256 and byte comparison on Dec 4 (see `docs/deployment_readiness.md`) |
| Basic guardrails and adversarial tests | Done |
| Streamlit demo | EC2-hosted distilled Model 1 accepted on Dec 4, including Ashley’s independent browser recheck; access is on demand |
| Multi-agent prototype | Design only (see Section 4.2 of the final report, T5.A7.docx, submitted on Canvas) |
| Models 2, 3, 4, four-LLM comparison, full guardrails | DATA 298B |

## Data

Amazon Reviews 2023, Skin Care subset: 56,017 users, 25,903 items, 501,399 interactions, one frozen train, validation and test split.
Manifest SHA-256: `e4b7801c0d9ea27d0b39a6af253ac154d6f4a7181d8a7c1dc31d651a050af0e5`. Every training and evaluation script checks its inputs against this manifest.
The data, checkpoints and per-user ranks are not in Git; the access details are in Appendix A of the final report (T5.A7.docx, submitted on Canvas).

## Main results (test split, NDCG@10, mean over seeds 42, 43, 44)

| Model | NDCG@10 |
|---|---|
| Popularity, last-item Markov, item-kNN (reference baselines) | 0.0131, 0.0274, 0.0204 |
| Model 0: SASRec | 0.0381 ± 0.0003 |
| Shuffled-profile control | 0.0376 ± 0.0008 |
| No-LLM centroid control | 0.0458 ± 0.0003 |
| Distillation from LLM profiles (e5 encoder), no item text | 0.0460 ± 0.0001 |
| Distillation from LLM profiles (MiniLM encoder), no item text | 0.0461 ± 0.0003 |
| **Model 1: distillation plus item text** | **0.0464 ± 0.0002** |
| Item text only, no distillation (exploratory) | 0.0427 ± 0.0002 |
| Model 1 with UMAP instead of PCA (exploratory) | 0.0410 ± 0.0004 |

Model 1 against Model 0: +0.0083 NDCG@10, 95% CI [+0.0075, +0.0090], Holm-adjusted p = 0.0007 (committed paired test).
The reading of the controls is narrower than the headline: most of the gain comes from distilling toward a smooth, user-specific target, including a no-LLM centroid target.
Exploratory post-hoc tests (`docs/project_notes/model1_final_20261202/significance_posthoc/` and `significance_posthoc2/`; Holm within each set; not confirmatory) find no detectable LLM-specific increment (+0.0002, Holm p = 0.51) and a small item-text increment (+0.0004, Holm p = 0.038). The second set finds the UMAP variant 0.0054 below Model 1 (Holm p = 0.0002) and the item-text-only arm 0.0045 above Model 0 (Holm p = 0.0002). Which arm is called "Model 1" was recorded after the
test split was scored (see the amendment log in `docs/metrics_commitment.md`), so all arms are reported together.
Full tables: `docs/project_notes/model1_final_20261202/`, `.../model1_umap_20261203/`, `.../model1_item_text_only_20261204/`.

## Repository layout

```text
src/data/         dataset loading, item-text embeddings, profile file format, centroid profiles
src/baselines/    popularity, last-item Markov and item-kNN reference baselines
src/models/       SASRec, TextSASRec, distillation module, PCA and UMAP reducers
src/training/     Model 0 grid search, Model 1 training, item-text-only training
src/evaluation/   multi-seed test evaluation, significance tests, cold start, failure study, G-Eval judge tools
src/serving/      recommender and pipeline monitor used by the demo
src/guardrails/   request validation and output rules
src/retrieval/    product search index for the prototype design
src/warehouse/    DuckDB warehouse loader and quality checks
app/              Streamlit demo (recommender page, pipeline monitor)
orchestration/    Airflow and Docker Compose pipeline (see orchestration/README.md)
pipeline/         headless runner for the seven data-preparation notebooks
notebooks/        data preparation (01-07) and model experiments (08 onwards)
configs/          frozen training and evaluation configuration
docs/             specifications, metrics commitment, run records, literature
tests/            unit tests
```

## Setup

Python 3.11.13 is pinned in `.python-version`; the final runs were produced with Python 3.11.18 and torch 2.8.0.

```sh
pip install -r requirements.txt
pip install -r app/requirements-sasrec.txt     # Streamlit demo; needed by the app tests
pip install -r src/warehouse/requirements.txt  # DuckDB warehouse; needed by the warehouse tests
pip install -r requirements-item-text.txt   # optional: encoder dependencies for item-text embeddings
pip install -r requirements-umap.txt        # optional: only for --reducer umap
python -m unittest discover tests           # 443 tests; 2 skipped when the frozen dataset is present (more skip without it, and without the optional requirements)
```

## Reproducing the results

Training and scoring scripts refuse runs that differ from the frozen data, the team configuration or the committed protocol. Model selection uses validation NDCG@10 only;
the test split is scored once per seed.

Run these commands from the repository root after installing dependencies and placing the approved frozen dataset in `data/processed/`. The example uses `cpu`; use `cuda` or `mps` only on a compatible machine. Output directories must be new.

```sh
# Model 0: create seed_42, seed_43 and seed_44, then score them.
python -B -m src.evaluation.multi_seed train --runs-dir results/model0_reproduction --seeds 42 43 44 \
    --config configs/config.json --grid-index 7 --optimizer Adam --device cpu
python -B -m src.evaluation.multi_seed evaluate --device cpu --config configs/config.json \
    --grid-index 7 --label "Model 0" \
    --run-dirs results/model0_reproduction/seed_42 results/model0_reproduction/seed_43 results/model0_reproduction/seed_44 \
    --output-dir results/model0_reproduction_test

# Generate the baseline ranks consumed by the comparison command.
python -B -m src.evaluation.significance baselines --processed data/processed \
    --output results/significance_reproduction/baseline_ranks
```

For the comparison below, first download the three completed `distilled_text_e5` seed runs from the team's shared Drive (`298A/model1_results`) into `results/model1_results/distilled_text_e5_s42`, `results/model1_results/distilled_text_e5_s43` and `results/model1_results/distilled_text_e5_s44`. Each directory must include its matching `test_evaluation.json` and `test_ranks.npz`; the large rank artifacts are not in Git. These are existing scored runs, not outputs of the Model 0 commands above. Each `--model` takes three **comma-separated** directories.

```sh
python -B -m src.evaluation.significance compare \
    --model "Model 0=results/model0_reproduction/seed_42,results/model0_reproduction/seed_43,results/model0_reproduction/seed_44" \
    --model "Model 1=results/model1_results/distilled_text_e5_s42,results/model1_results/distilled_text_e5_s43,results/model1_results/distilled_text_e5_s44" \
    --baseline-ranks results/significance_reproduction/baseline_ranks \
    --output results/significance_reproduction/comparison
```

This example produces a new CPU Model 0 reproduction; it does not overwrite or replace the official Colab results. To reproduce the published comparison exactly, use the official Model 0 seed records and matching rank files from the team artifacts instead of newly trained runs.

Model 1 training (profiles, distillation schedule, item-text fusion, UMAP option) is described in `docs/model1_training.md` and `docs/item_text_fusion.md`;
the settings of each reported run (seed, alpha, beta, E1, targets) are in the run records under `docs/project_notes/`. The Model 1 run kit is kept outside Git, so its record shows the training command in outline only.
Official Model 0 ran on a Colab GPU; all Model 1 runs and the Mac Model 0 sensitivity check ran on a MacBook (MPS). LLM profiles for all 56,017 users were generated on an RTX 4090
with Qwen3.5-9B.

## Demo and pipeline

- Local demo: see `docs/demo.md` (Streamlit app with live recommendations and a pipeline monitor).
- Data pipeline: seven notebooks as ordered Airflow tasks with quality gates; see `orchestration/README.md`.
- Deployment status: [December 4 S3 readback and hosted acceptance evidence](docs/deployment_readiness.md), including the archive receipt and Ashley’s independent recheck.

## Key documents

| Document | Contents |
|---|---|
| `docs/metrics_commitment.md` | Metrics and tests committed before the runs, and the dated amendment log |
| `docs/model1_spec.md` | Model 1 specification, leakage rules, ablation ladder |
| `docs/baselines/` | Reference baseline results |
| `docs/project_notes/` | One folder per experiment: README, run summaries, test tables |
| `docs/literature/` | Literature survey and benchmark notes |
| `ProjectReport/` | An earlier draft of the final report; the submitted version is T5.A7.docx on Canvas |

## Limitations

One dataset, one split, three seeds. Cold-start and failure analysis were run for Model 0 only. Several comparisons between Model 1 arms are post hoc; their paired tests are exploratory, not confirmatory.
The multi-agent prototype and Models 2 to 4 are designs only. The existing refresh archive has verified S3 readback, and the hosted Model 1 demo passed independent acceptance. Recurring scheduling and a forced-failure alert test are not established; the EC2 demo is on demand, not an always-on service.
