# Demo app

Two pages: recommendations (pick products or load a real user, see live top-k) and a pipeline monitor (reads the newest
pipeline run record). Full description, deployment notes and limits: `docs/demo.md`.

```sh
pip install -r app/requirements.txt
python -m src.serving.recommend --processed data/processed --out app/artifacts   # about 3 MB
streamlit run app/Recommendations.py
python -m unittest tests.test_recommend tests.test_monitor tests.test_pipeline tests.test_app
```

For optional trained SASRec inference, install `app/requirements-sasrec.txt` and
set `SASREC_CHECKPOINT` plus `SASREC_CHECKPOINT_SHA256` before starting Streamlit.
See `docs/demo.md` for frozen-artifact checks and the exact setup. Model weights
and generated artifacts stay outside Git.

For the distilled Model 1 student, set `MODEL1_CHECKPOINT` and
`MODEL1_CHECKPOINT_SHA256`. Plain and item-text students are supported; both use
verified frozen-data artifacts. `DEMO_ARTIFACTS` optionally selects a private
artifact directory. See `docs/demo.md` for the DAT-90 acceptance checklist.

Every request goes through the basic guardrails (`src/guardrails/basic.py`). To add item-text retrieval, set
`ITEM_INDEX_DIR` to a verified `item_index_minilm_v1` folder; text queries need `requirements-item-text.txt`.
The multi-agent controller is a design only and is not part of the app.
