#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"

CHUNK_ID="${1:-${WQ_CHUNK_ID:-${WQ_BATCH_CHUNK:-0001}}}"

echo "============================================================"
echo "WorldQuant generation_two batch chunk"
echo "Time: $(date)"
echo "Root: $ROOT"
echo "Chunk: $CHUNK_ID"
echo "Mode: headless"
echo "GUI/tkinter: not used"
echo "============================================================"

exec bash generation_two/scripts/run_batch_chunk_headless.sh "$@"
