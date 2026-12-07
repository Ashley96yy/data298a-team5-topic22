# Optional Model 1 three-agent demo

This branch adds a separate Streamlit page. The original Recommendations page,
training, frozen data, reports and infrastructure configuration are unchanged.
Merging or deploying this branch is a separate action.

## Architecture

Request and explicit filters → Qwen preference extraction → Python catalog
retrieval and Model 1 scoring → Qwen recommendation → Qwen critic → deterministic
validation → result. A rejection permits one recommendation revision and one
final critic check (three calls normally, at most five). Python is the controller,
not a fourth agent. Qwen is the language backend, not the trained Model 1 scorer.

The original Agent Demo page retrieves with literal title/brand filters from the frozen
catalog. The separate Studio additionally supports the MiniLM vector index, as
described below. Neither page queries DuckDB directly. It does not implement
Models 2–4. Reasons are exact catalog fields selected by the recommendation agent;
source identifiers refer to catalog rows, not verified external citations.
Ingredient, medical and current-price requirements cannot be verified. Unknown
prices are excluded when a budget applies. Failed validation returns no result.

## Configure and run

Use the same verified artifacts, checkpoint and Python dependencies as the
existing Model 1 demo. Set these variables in the server environment; never
commit real credentials:

```bash
export DEMO_ARTIFACTS=/path/to/demo-artifacts
export MODEL1_CHECKPOINT=/path/to/best.pt
export MODEL1_CHECKPOINT_SHA256=your_verified_checkpoint_sha256
export AGENT_BASE_URL=https://your-gpu-endpoint/v1
export AGENT_MODEL=Qwen/Qwen3.5-9B
export AGENT_DISABLE_THINKING=true
# Set AGENT_API_KEY securely in the server environment if the endpoint requires it.
python3 -m streamlit run app/Recommendations.py
```

Open **Agent Demo** in the sidebar, load an example history, enter a simple
catalog-supported request, choose filters, consent to the external call and run.
Raw history and user identifiers are not sent to Qwen; request text and candidate
catalog facts are. Review traces before sharing them.

The endpoint must provide `/models` and OpenAI-compatible `/chat/completions`,
JSON object responses and the configured served model name. Thinking is disabled
via `chat_template_kwargs`; set AGENT_DISABLE_THINKING=false if your server does
not accept that extension and disable thinking at the server instead. Remote
endpoints require HTTPS; localhost HTTP is allowed for a local server/tunnel.
The repository identifies Qwen3.5-9B for offline generation but does not supply a
verified live URL. This branch does not start a GPU endpoint or modify EC2.

## Verification and demo acceptance

```bash
python3 -m unittest tests.test_agent_workflow tests.test_agent_endpoint -v
```

Unit tests use explicit fixtures, not real LLM responses. Production has no mock
mode. Live acceptance still requires real artifacts and a reachable Qwen server:

1. Confirm the ordinary Recommendations page still serves Model 1.
2. Run a supported request with a budget; check unseen IDs, catalog prices,
   source IDs, Model 1 scores and three actual calls in the trace.
3. Try an impossible budget and unsupported ingredient requirement; expect no match.
4. Verify an endpoint failure publishes no recommendations.
5. Save a reviewed trace; record model/server revision and latency for the demo.

A critic verdict is a model judgment, not proof of factual completeness. Request
interpretation remains model-dependent; deterministic checks enforce the selected
catalog IDs, explicit UI filters and available evidence fields.

## Standalone colorful studio (recommended)

`agent_app/Studio.py` is a separate application, not a replacement for the
original page. `scripts/run_agent_studio.sh` starts it on localhost port **8502**
with a light green/lavender theme. Port **8501** and the original container stay
untouched. Model 1 and index files are read-only inputs. History and results use
separate session keys. Changing a request, history, filter or consent clears stale
results. No fake products or generated responses are used in production.

The studio supports the existing MiniLM `ItemIndex`. Set `AGENT_INDEX_DIR` to its
folder containing `index_meta.json`, `items.parquet` and `embeddings.npy`. Loading
checks index checksums and matches IDs, titles, brands, categories and prices to
the Model 1 catalog. The index's pinned encoder encodes the request; up to 100
semantic hits are shortlisted, filtered and reranked by Model 1; at most 24 reach
the agents. Semantic similarity is not proof of preference satisfaction: the
critic still reviews the original request. Without AGENT_INDEX_DIR, the UI labels
retrieval as catalog text search. A configured but invalid index fails rather
than silently reverting. DuckDB remains the project's warehouse; this demo does
not need to query it to use the exported, verified item index.

For an isolated EC2 deployment, use a NEW checkout and NEW container:

```bash
git clone --branch abhinita/model1-three-agent-demo --single-branch \
  https://github.com/Ashley96yy/data298a-team5-topic22.git \
  "$HOME/data298-agent-studio"
cd "$HOME/data298-agent-studio"
sudo docker build -f agent_app/Dockerfile -t team5-agent-studio:demo .
```

Create a private environment file outside the repository, with permissions 600:

```text
DEMO_ARTIFACTS=/artifacts
MODEL1_CHECKPOINT=/models/distilled_text_e5_s43/best.pt
MODEL1_CHECKPOINT_SHA256=fb02f5390d02f0ecc003c560783f5452af393865be2bc0249eeb558750f24f5b
AGENT_BASE_URL=https://YOUR-ACTUAL-ENDPOINT/v1
AGENT_MODEL=Qwen/Qwen3.5-9B
AGENT_API_KEY=YOUR-KEY-IF-REQUIRED
AGENT_INDEX_DIR=/index
```

Replace placeholders; omit AGENT_API_KEY for an endpoint that needs no key.
Omit AGENT_INDEX_DIR and its mount to use catalog text search. The checkpoint
hash above is the previously verified project checkpoint, not an arbitrary file.
Confirm all host directories exist before launching; use the actual index path:

```bash
sudo docker run -d --name team5-agent-studio \
  -p 8502:8502 --env-file "$HOME/agent-studio.env" \
  --mount type=bind,src="$HOME/data298-deployment/demo-artifacts",dst=/artifacts,readonly \
  --mount type=bind,src="$HOME/data298-deployment/models",dst=/models,readonly \
  --mount type=bind,src=/ABSOLUTE/PATH/TO/VERIFIED/INDEX,dst=/index,readonly \
  team5-agent-studio:demo
```

Confirm artifact locations on your instance; this command deliberately uses a
new container name. Allow inbound TCP 8502 only from demo viewers' public IPs.
Open `http://CURRENT-EC2-IP:8502`. Use a remote HTTPS Qwen endpoint: localhost
inside this container is the container itself. Model weights/encoder downloads
and this additional process need RAM/disk headroom; check availability before
running alongside the existing app. The container image and real artifacts have
not been exercised on EC2 by the local fixture tests.

Stop only the separate app if needed:

```bash
sudo docker stop team5-agent-studio
```

UI and retrieval checks:

```bash
python3 -m unittest tests.test_agent_workflow tests.test_agent_endpoint \
  tests.test_agent_vectors tests.test_agent_studio tests.test_item_index -v
```

UI tests inject fixtures in the test process only. They validate UI interactions,
not a live Model 1 checkpoint, downloaded MiniLM encoder or real Qwen response.


## Starting the missing Qwen backend

The saved Model 1 checkpoint supports the original demo without a live LLM.
The three agent calls require a separate running Qwen server. GitHub contains
its model ID and revision, but does not itself host that server.

Use an available Linux NVIDIA GPU host with at least 24 GB VRAM and sufficient
free disk for the model weights and serving environment (reserve 40 GB or more).
Capacity must be tested on the chosen GPU; this launcher has not yet been run
on GPU hardware. Do not install this stack on the 8 GB demo CPU instance.

On the GPU host, from this branch checkout:

```bash
uv venv --python 3.11 .venv-qwen
source .venv-qwen/bin/activate
uv pip install 'vllm>=0.17.0' --torch-backend auto
bash scripts/serve_qwen_demo.sh
```

The launcher pins the project model revision, disables thinking, limits context
to 8192 tokens and concurrency to one, and listens only on loopback. Keep that
terminal running. Record the installed vLLM version after a successful smoke test.
Reference: https://recipes.vllm.ai/Qwen/Qwen3.5-9B

From the Mac, create an SSH tunnel using your actual GPU host and login:

```bash
ssh -N -L 8000:127.0.0.1:8000 YOUR_GPU_SSH_LOGIN
```

In a separate Mac terminal, in this repository and the existing app environment:

```bash
export AGENT_BASE_URL=http://127.0.0.1:8000/v1
export AGENT_MODEL=Qwen/Qwen3.5-9B
python scripts/check_agent_endpoint.py
```

The check sends a tiny synthetic request, not user history or catalog data.
After it passes, restart only the separate Studio process with these environment
variables plus its existing artifact/checkpoint/index settings. Then use an
example history and a simple catalog request such as "Find a moisturizer under
$25". Confirm the trace includes Preference, Recommendation and Critic calls,
and inspect the final products, budget and evidence. A successful connection
check alone does not establish end-to-end agent acceptance.

Do not open the Qwen port publicly. For a later AWS app deployment, use an
accessible authenticated HTTPS endpoint or a separately configured secure tunnel.
The Mac-local tunnel URL cannot be copied into an AWS container unchanged.
