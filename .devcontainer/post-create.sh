#!/usr/bin/env bash
set -euo pipefail

# Every extra: the CLI, the sandboxes, Azure, A2A, embeddings, tracing.
echo "Syncing Python dependencies..."
uv sync --all-extras
