#!/usr/bin/env bash
set -Eeuo pipefail

CHUNK_ID="${1:-}"
ROOT="/mnt/c/Users/acer/Desktop/WQ/worldquant-miner-master"

usage() {
  echo "Usage: bash generation_two/scripts/run_alpha_factory_chunk_safe.sh 0001"
}

if [[ -z "$CHUNK_ID" ]]; then
  echo "[ERROR] Missing chunk id."
  usage
  exit 2
fi

if [[ ! "$CHUNK_ID" =~ ^[0-9]{4}$ ]]; then
  echo "[ERROR] Invalid chunk id: $CHUNK_ID"
  echo "[ERROR] Chunk id must be exactly 4 digits, for example: 0001"
  usage
  exit 2
fi

cd "$ROOT"

export PYTHONPATH=.
export WQ_CREDENTIALS_PATH="$ROOT/generation_two/credential.txt"

QUEUE="generation_two/alpha_factory/data/simulation_chunks/alpha_factory_queue_chunk_${CHUNK_ID}.jsonl"
POLICY="generation_two/memory/controlled_simulation_policy.json"
OUT="generation_two/alpha_factory/data/simulation_results_chunk_${CHUNK_ID}.jsonl"
SUMMARY_OUT="generation_two/alpha_factory/reports/simulation_run_summary_chunk_${CHUNK_ID}.md"
RUNNER="generation_two/tools/run_controlled_simulation_queue.py"

echo "============================================================"
echo "WorldQuant Alpha Factory controlled simulation chunk runner"
echo "Time: $(date)"
echo "Root: $ROOT"
echo "Chunk: $CHUNK_ID"
echo "Queue: $QUEUE"
echo "Output: $OUT"
echo "Summary: $SUMMARY_OUT"
echo "Submit Alpha: disabled"
echo "============================================================"

if [[ ! -f "$WQ_CREDENTIALS_PATH" ]]; then
  echo "[ERROR] Missing credential file at expected path."
  exit 3
fi

if [[ ! -f "$QUEUE" ]]; then
  echo "[ERROR] Missing Alpha Factory simulation chunk:"
  echo "$QUEUE"
  exit 4
fi

if [[ ! -f "$POLICY" ]]; then
  echo "[ERROR] Missing controlled simulation policy:"
  echo "$POLICY"
  exit 5
fi

if [[ ! -f "$RUNNER" ]]; then
  echo "[ERROR] Missing controlled simulation runner:"
  echo "$RUNNER"
  exit 6
fi

echo "[INFO] Starting controlled simulation queue."
echo "[INFO] This uses the sidecar runner only; no GUI, Step5, Step6, mining wrapper, DB write, or Submit Alpha endpoint."
echo "Command:"
echo "python3 $RUNNER \\"
echo "  --queue $QUEUE \\"
echo "  --policy $POLICY \\"
echo "  --out $OUT \\"
echo "  --summary-out $SUMMARY_OUT \\"
echo "  --max-items 5 \\"
echo "  --execute \\"
echo "  --seed 42"
echo "============================================================"

set +e
python3 "$RUNNER" \
  --queue "$QUEUE" \
  --policy "$POLICY" \
  --out "$OUT" \
  --summary-out "$SUMMARY_OUT" \
  --max-items 5 \
  --execute \
  --seed 42
EXIT_CODE=$?
set -e

echo "============================================================"
echo "Alpha Factory chunk finished"
echo "Chunk: $CHUNK_ID"
echo "Exit code: $EXIT_CODE"
echo "Time: $(date)"

if [[ -f "$SUMMARY_OUT" ]]; then
  echo "================================================------------"
  echo "Run summary:"
  sed -n '1,220p' "$SUMMARY_OUT"
else
  echo "[WARN] Summary file was not written: $SUMMARY_OUT"
fi

echo "============================================================"
exit "$EXIT_CODE"
