#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/sync_to_server.sh <user@host:/remote/path> [rsync options]

Examples:
  bash scripts/sync_to_server.sh user@server:/data/AIreviewer
  bash scripts/sync_to_server.sh user@server:/data/AIreviewer --dry-run
  bash scripts/sync_to_server.sh user@server:/data/AIreviewer --delete

Behavior:
  - Syncs the current repository to the remote training machine.
  - Excludes git metadata, outputs, caches, local models, and large checkpoints.
  - Passes any extra arguments directly to rsync.
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

DESTINATION="$1"
shift

RSYNC_ARGS=(
  -avP
  --exclude=.git
  --exclude=__pycache__
  --exclude=.venv
  --exclude=venv
  --exclude=env
  --exclude=.pytest_cache
  --exclude=.mypy_cache
  --exclude=.ruff_cache
  --exclude=.streamlit
  --exclude=.vscode
  --exclude=outputs
  --exclude=wandb
  --exclude=logs
  --exclude=checkpoints
  --exclude=local_models
  --exclude='*.pt'
  --exclude='*.bin'
  --exclude='*.safetensors'
  --exclude='*.log'
)

echo "Syncing repository:"
echo "  from: ${ROOT_DIR}/"
echo "  to:   ${DESTINATION}/"

rsync "${RSYNC_ARGS[@]}" "$@" "${ROOT_DIR}/" "${DESTINATION}/"
