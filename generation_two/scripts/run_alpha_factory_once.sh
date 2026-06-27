#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/mnt/c/Users/acer/Desktop/WQ/worldquant-miner-master"
CHUNK="${1:-}"

usage() {
  echo "Usage: bash generation_two/scripts/run_alpha_factory_once.sh 0001"
}

if [[ -z "$CHUNK" ]]; then
  echo "[ERROR] Missing chunk id."
  usage
  exit 2
fi

if [[ ! "$CHUNK" =~ ^[0-9]{4}$ ]]; then
  echo "[ERROR] Invalid chunk id: $CHUNK"
  echo "[ERROR] Chunk id must be exactly 4 digits, for example: 0001"
  usage
  exit 2
fi

cd "$ROOT"

export PYTHONPATH=.
export WQ_CREDENTIALS_PATH=/mnt/c/Users/acer/Desktop/WQ/worldquant-miner-master/generation_two/credential.txt

QUEUE="generation_two/alpha_factory/data/simulation_chunks/alpha_factory_queue_chunk_${CHUNK}.jsonl"
POLICY="generation_two/memory/controlled_simulation_policy.json"
RESULTS="generation_two/alpha_factory/data/simulation_results_chunk_${CHUNK}.jsonl"
SUMMARY="generation_two/alpha_factory/reports/simulation_run_summary_chunk_${CHUNK}.md"
VALIDATED_POOL_SUMMARY="generation_two/alpha_factory/reports/validated_pool_summary.md"
SUBMIT_SHORTLIST="generation_two/alpha_factory/data/submit_shortlist.csv"
SUBMIT_SHORTLIST_REPORT="generation_two/alpha_factory/reports/submit_shortlist.md"

RUNNER="generation_two/tools/run_controlled_simulation_queue.py"
IMPORTER="generation_two/alpha_factory/scripts/import_simulation_results.py"
POOL_UPDATER="generation_two/alpha_factory/scripts/update_validated_pool.py"
SHORTLIST_BUILDER="generation_two/alpha_factory/scripts/build_submit_shortlist.py"

if [[ ! -f "$WQ_CREDENTIALS_PATH" ]]; then
  echo "[ERROR] Missing credential file: $WQ_CREDENTIALS_PATH"
  exit 3
fi

if [[ ! -f "$QUEUE" ]]; then
  echo "[ERROR] Missing Alpha Factory chunk file: $QUEUE"
  exit 4
fi

if [[ ! -f "$POLICY" ]]; then
  echo "[ERROR] Missing controlled simulation policy: $POLICY"
  exit 5
fi

for required_script in "$RUNNER" "$IMPORTER" "$POOL_UPDATER" "$SHORTLIST_BUILDER"; do
  if [[ ! -f "$required_script" ]]; then
    echo "[ERROR] Missing required script: $required_script"
    exit 6
  fi
done

echo "Alpha Factory chunk execution"
echo "Root: $ROOT"
echo "Chunk: $CHUNK"
echo "Submit Alpha: disabled"
echo "Submit Alpha endpoint: never called by this wrapper"
echo "GUI/Step5/Step6/mining wrappers: not used"
echo "DB writes: disabled"
echo

python3 "$RUNNER" \
  --queue "$QUEUE" \
  --policy "$POLICY" \
  --out "$RESULTS" \
  --summary-out "$SUMMARY" \
  --max-items 5 \
  --execute \
  --seed 42

python3 "$IMPORTER" "$RESULTS"
python3 "$POOL_UPDATER"
python3 "$SHORTLIST_BUILDER"

echo
echo "Alpha Factory chunk execution complete."
echo "Simulation summary path: $SUMMARY"
echo "Simulation results path: $RESULTS"
echo "Validated pool summary path: $VALIDATED_POOL_SUMMARY"
echo "Submit shortlist path: $SUBMIT_SHORTLIST"
echo "Submit shortlist report path: $SUBMIT_SHORTLIST_REPORT"
echo "Submit Alpha: disabled"
