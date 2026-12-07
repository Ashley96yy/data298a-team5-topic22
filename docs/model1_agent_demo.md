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

This minimal demo retrieves with literal title/brand filters from the frozen
catalog. It does not use DuckDB or the MiniLM vector index. It does not implement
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
