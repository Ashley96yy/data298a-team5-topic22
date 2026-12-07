#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir/agent_app"
exec "${PYTHON_BIN:-python3}" -m streamlit run Studio.py \
  --server.port "${AGENT_STUDIO_PORT:-8502}" \
  --server.address "${AGENT_STUDIO_ADDRESS:-127.0.0.1}" \
  --theme.base light --theme.primaryColor '#278a77' \
  --theme.backgroundColor '#fbfcf9' --theme.secondaryBackgroundColor '#eef5f0' \
  --theme.textColor '#193c37' --browser.gatherUsageStats false
