#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"

if [[ $# -gt 0 && "${1:-}" != --* ]]; then
  CHUNK_ID="$1"
  shift
else
  CHUNK_ID="${WQ_CHUNK_ID:-${WQ_BATCH_CHUNK:-0001}}"
fi

export PYTHONUNBUFFERED=1
export WQ_BATCH_CHUNK="$CHUNK_ID"
export WQ_CHUNK_ID="$CHUNK_ID"
export WQ_SIM_MAX_WORKERS="${WQ_SIM_MAX_WORKERS:-2}"
export WQ_BRAIN_MAX_CONCURRENT="${WQ_BRAIN_MAX_CONCURRENT:-2}"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi

echo "============================================================"
echo "WorldQuant generation_two headless batch chunk"
echo "Time: $(date)"
echo "Root: $ROOT"
echo "Chunk: $CHUNK_ID"
echo "Python: $($PY --version)"
echo "WQ_SIM_MAX_WORKERS=$WQ_SIM_MAX_WORKERS"
echo "WQ_BRAIN_MAX_CONCURRENT=$WQ_BRAIN_MAX_CONCURRENT"
echo "GUI/tkinter: not used"
echo "============================================================"

"$PY" -u generation_two/scripts/run_batch_chunk_headless.py "$CHUNK_ID" "$@"

EXIT_CODE=$?

echo "============================================================"
echo "WorldQuant headless batch chunk finished"
echo "Chunk: $CHUNK_ID"
echo "Exit code: $EXIT_CODE"
echo "Time: $(date)"
echo "============================================================"

exit "$EXIT_CODE"
