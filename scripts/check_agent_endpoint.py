"""Check real endpoint discovery and JSON generation, without sending project data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.workflow import AgentError, ChatEndpoint

if __name__ == "__main__":
    try:
        endpoint = ChatEndpoint.from_env()
        endpoint.verify()
        response = endpoint("connection_check", 'Return exactly {"ready": true}.', {})
        if response != {"ready": True}:
            raise AgentError("Model responded, but the JSON instruction check did not pass.")
    except AgentError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
    print("PASS: served model found and real JSON generation succeeded.")
    print("Next: run a recommendation in Studio to verify all three agents.")
