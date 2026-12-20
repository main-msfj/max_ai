#!/usr/bin/env bash
set -euo pipefail

# Every extra: the CLI, the sandboxes, Azure, A2A, embeddings, tracing.
echo "Syncing Python dependencies..."
uv sync --all-extras

# The coding assistants. A failed install is said and the rest goes on.
export CODEX_NON_INTERACTIVE=1
if ! curl -fsSL https://chatgpt.com/codex/install.sh | bash; then
    echo "post-create.sh: Failed to install codex, continue without it"
fi

if ! curl -fsSL https://claude.ai/install.sh | bash; then
    echo "post-create.sh: Failed to install claude, continue without it"
fi
