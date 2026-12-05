# Profile and retrieval artifact review — December 4, 2026

Reviewer: Abhinita Sanabada. Scope: DAT-91 documentation and artifact review.

## Profile artifacts

Reviewed the committed outputs in
`notebooks/model_experiments/18_model1_profile_audit_fullRun.ipynb` and the
pilot/full-run records. The full audit records 39 passing checks, one warning
and zero failures for 56,017 profiles. It reports 94/94 listed checksum matches,
56,017 matching reconstructed training-input hashes, and no user's own held-out
validation/test items in that user's profile input. MiniLM and E5-large arrays
have dimensions 56,017 × 384 and 56,017 × 1,024 respectively.

The warning covers 33 profiles containing reasoning/meta text. The audit also
flags 43 possible sensitive-term profiles for manual review. These records do
not establish that all generated text is semantically clean or safe. The pilot
record reports 37 passing checks and no warnings/failures for 200 profiles.

## Product retrieval artifacts

Reviewed `docs/project_notes/README_product_search_index.md`. It documents a
25,903-product frozen catalog and the 384-dimensional MiniLM index under the
shared Drive path `298A/retrieval_index/item_index_minilm_v1/`, including
`embeddings.npy`, `items.parquet`, `index_meta.json` and `build_report.json`.
Saved checks report 50/50 brute-force/filter checks passing. Self-title retrieval
has 85.6% rank-one and 98.4% top-ten matches; these are index sanity checks,
not recommendation Recall@K or an independent relevance benchmark.

Retained limitations: 36% missing prices, 236 duplicate-text products, 78 products
without level-two categories, and truncation at 256 tokens.

## Local validation and limits

Ran `python -B -m unittest tests.test_profile_file tests.test_item_index -q`
using the project's existing virtual environment: **21 tests passed**.
This reviewed committed audit evidence and exercised loaders/retrieval behavior;
it did not freshly download or rehash every shared Drive artifact. No ETL,
training or benchmark evaluation was rerun.

The report's existing profile audit results remain intact. Deployment statements
were reconciled with the real S3 readback receipt and Ashley's independent
hosted acceptance, documented in `docs/deployment_readiness.md`. The updated
report is saved as `T5.A7.docx` in Abhinita's Downloads folder. A shared team
location and final whole-team submission approval are separate from this local
report consolidation.
