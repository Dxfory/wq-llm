#!/usr/bin/env bash
set -Eeuo pipefail

CHUNK_ID="${1:-}"

if [[ -z "$CHUNK_ID" ]]; then
  echo "[ERROR] Missing chunk id."
  echo "Usage: bash generation_two/scripts/run_batch_chunk_safe.sh 0001"
  exit 2
fi

ROOT="/mnt/c/Users/acer/Desktop/WQ/worldquant-miner-master"
cd "$ROOT"

echo "============================================================"
echo "🚀 WorldQuant batch chunk runner"
echo "Time: $(date)"
echo "Root: $ROOT"
echo "Chunk: $CHUNK_ID"
echo "============================================================"

# Prefer project venv if it exists.
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
  PIP="$ROOT/.venv/bin/pip"
else
  PY="python3"
  PIP="python3 -m pip"
fi

echo "[INFO] Python: $($PY --version)"
echo "[INFO] Checking dependency: requests"

if ! "$PY" - <<'PYCODE'
import requests
print("requests OK:", requests.__version__)
PYCODE
then
  echo "[WARN] requests missing. Installing requests..."
  $PIP install requests
fi

echo "[INFO] Checking original batch script..."

if [[ ! -f "$ROOT/generation_two/scripts/run_batch_chunk.sh" ]]; then
  echo "[ERROR] Missing original script:"
  echo "$ROOT/generation_two/scripts/run_batch_chunk.sh"
  exit 3
fi

echo "[INFO] Starting original batch script..."
echo "Command: bash generation_two/scripts/run_batch_chunk.sh $CHUNK_ID"
echo "============================================================"

bash generation_two/scripts/run_batch_chunk.sh "$CHUNK_ID"

EXIT_CODE=$?

echo "============================================================"
echo "✅ WorldQuant batch chunk finished"
echo "Chunk: $CHUNK_ID"
echo "Exit code: $EXIT_CODE"
echo "Time: $(date)"
echo "============================================================"

exit "$EXIT_CODE"
