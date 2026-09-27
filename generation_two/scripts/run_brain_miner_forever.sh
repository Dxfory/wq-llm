#!/usr/bin/env bash
# Keep the BRAIN miner running: restart after crashes or finished runs, stop on Ctrl-C.
#
#   HOURS=24 CONCURRENCY=6 generation_two/scripts/run_brain_miner_forever.sh --region USA --universe TOP3000
#   RUN_ARGS="--group-sharpe 0.8" generation_two/scripts/run_brain_miner_forever.sh --universe TOP1000 \
#       --data-dir generation_two/brain_miner/data/usa_top1000
set -u
cd "$(dirname "$0")/../.."

HOURS="${HOURS:-24}"
CONCURRENCY="${CONCURRENCY:-6}"
RUN_ARGS="${RUN_ARGS:-}"

while true; do
  # shellcheck disable=SC2086
  python3 generation_two/scripts/brain_miner.py "$@" run --hours "$HOURS" --concurrency "$CONCURRENCY" --no-idle-exit $RUN_ARGS
  code=$?
  if [ "$code" -eq 130 ]; then
    echo "miner stopped by signal"
    break
  fi
  echo "miner exited with code $code; restarting in 60s (Ctrl-C to stop)"
  sleep 60 || break
done
