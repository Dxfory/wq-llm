# Alpha Factory v0.1

Alpha Factory is an isolated sidecar for building a verifiable factor library
and manual-review candidate screening workflow.

It writes only under `generation_two/alpha_factory/` and does not modify GUI,
Step4, Step5, Step6, storage, schema, old database behavior, Hermes config, or
runtime generation behavior. It does not call the WorldQuant API and it does not
Submit Alpha.

## Pipeline

1. `scripts/import_existing_results.py`
   - reads known local JSON/JSONL evidence if present
   - writes `data/raw_candidate_pool.jsonl`
   - writes `data/rejected_memory.jsonl`
2. `scripts/import_simulation_results.py`
   - normalizes Alpha Factory, old runner, and optional manual CSV result files
   - writes `data/simulation_results.jsonl`
   - updates `data/validated_factor_pool.jsonl`, `data/rejected_memory.jsonl`,
     `data/submit_shortlist.csv`, and related reports by default
   - keeps `auto_submit_allowed=false`; shortlist rows are manual-review only
3. `scripts/build_validated_pool.py`
   - builds `data/validated_factor_pool.jsonl`
   - includes promising high-turnover factors for research value
4. `scripts/build_evolution_plan.py`
   - writes `data/evolution_plan.jsonl`
   - targets high turnover, weak fitness, negative Sharpe, and final timeouts
5. `scripts/build_submit_shortlist.py`
   - writes `data/submit_shortlist.csv`
   - manual review only, always `auto_submit_allowed=false`

## Safety Rules

- Timeout zeros are treated as missing metrics.
- First stale timeouts are `pending_timeout` / `timeout_retry`; repeated stale
  timeouts are `timeout_final`.
- Completed rows are rejected as `reject_completed_worse` only when both Sharpe
  and Fitness are negative.
- Final timeout rows are marked `do_not_retry_now`.
- Submit shortlist is not an automation queue.
- Thresholds live in `config/thresholds.yaml`; the default submit `min_sharpe`
  is `1.58` and should be adjusted against current Brain checks before manual
  review.
