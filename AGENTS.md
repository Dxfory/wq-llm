# AGENTS.md

## Project Scope

This repository contains the Generation Two WorldQuant alpha mining workflow.

Active code directory:

```text
generation_two/
```

Documentation and reference material may live under:

```text
docs/
research_refs/
```

Codex may read `docs/` and `research_refs/` for context.

External projects under `research_refs/` are reference-only:

- do not import them into production code
- do not make tests depend on them
- do not modify them unless explicitly requested
- do not copy toy seeds as real WorldQuant alpha seeds

---

## Core Mission

Generation Two should evolve from a template generator into a result-aware, research-driven WorldQuant alpha mining system.

The target workflow is:

```text
safe generation
→ simulation / submission
→ result storage
→ pattern diagnosis
→ elite seed pool
→ seed family dedup
→ feedback parsing
→ RA quality scoring
→ settings planning
→ research state report
→ memory-aware generation policy
→ small controlled generation integration
→ correlation / robustness analysis
→ SuperAlpha preparation
```

The system must improve alpha quality through evidence and controlled feedback, not through larger random formula enumeration.

Do not optimize only for aggregate Sharpe.

Long-term evaluation should consider:

```text
Sharpe
Fitness
Returns
Drawdown
Return / Drawdown
Margin
Turnover
Long / Short balance
yearly stability
2018–2022 robustness
2022 robustness
operator complexity
economic interpretability
black-box model field risk
self-correlation proxy
real self-correlation when available
production correlation when available
submission checks
SuperAlpha readiness
```

---

## Primary Workflow: brain_miner Engine

Since 2026-09 the primary mining workflow is the standalone engine in:

```text
generation_two/brain_miner/
```

It replaces random and LLM-index generation with a typed, staged, result-driven search that talks to BRAIN directly. See `generation_two/brain_miner/README.md`.

Evidence behind the switch:

- all 13 submitted alphas on the account came from `ts_op(winsorize(ts_backfill(field, 120), std=4), d)` and `group_op(..., densify(group))` templates
- the legacy generator produced no submittable alpha after its operator blacklist removed `group_*`, `ts_backfill`, `bucket`, `trade_when`, `vec_*` and lookbacks above 60
- alphas that pass IS checks mostly fail on PROD_CORRELATION (crowded ideas), so dataset choice must account for crowding

Rules for the engine:

- Expressions are gated by `brain_miner/typesys.py` (live operator signatures, field types, lookback range, required keywords), not by the legacy operator blacklist. Every REGULAR-scope operator in `brain_miner/resources/operators_live.json` is allowed when it type-checks.
- COMBO-scope operators (`self_corr`, `reduce_*`, `combo_a`, `generate_stats`) must never appear in REGULAR alphas.
- Negative-Sharpe alphas may be sign-flipped, except in regions whose simulated PnL includes trading costs (currently CHN).
- The engine never submits automatically. `submit` requires `--confirm`.
- Credentials come from `WQ_BRAIN_EMAIL` / `WQ_BRAIN_PASSWORD` or a file outside the repository. Never write them into the repository.
- Runtime state lives in `generation_two/brain_miner/data/`, which is gitignored. Do not commit it.
- Engine changes must keep `generation_two/tests/test_brain_miner_*.py` passing. These tests use fake HTTP sessions only.
- The legacy rules below (Phase A/B/C gates, operator blacklist, sidecar-only roadmap) still apply to legacy generation paths: Step4/Step5/Step6, template lab and alpha_factory. They do not apply to `generation_two/brain_miner/`.

How to run it, on any machine, after `grok login --device-auth`:

```bash
python generation_two/scripts/brain_miner.py doctor
python generation_two/scripts/brain_miner.py start
```

- `doctor` checks Python, timezone data, BRAIN credentials, lane budgets against the daily simulation cap, the hypothesis library, and a live grok CLI health check.
- `start` launches every lane. Defaults are USA TOP3000 (daily budget 2400, concurrency 5) and USA TOP1000 (600, concurrency 3), overridable with `miner.local.json` copied from `miner.example.json`. One Ctrl-C drains in-flight simulations; a second exits immediately. Unfinished simulations resume from their saved URLs.
- LLM calls use the logged-in `grok` CLI and the SuperGrok / Heavy subscription. `start` defaults effort to `xhigh` and parallel calls to 6 when those environment variables are unset. Field annotation uses `medium`, the critic uses `high`, and the memo uses `medium`.
- If `grok` is missing or the health check fails, `start` keeps the systematic search and skips the agent team.
- Agent outputs use origins `llm`, `llm_evolve`, and `llm_rescue`. They pass the same typesys gate, dedup, field budgets, and crowding rules as templates.
- A SELF_CORRELATION rescue includes the correlated submitted alphas and a Sharpe target of 1.1 times the strongest blocking peer.
- `auto` prefers the grok CLI. `WQ_LLM_BACKEND=openai` plus `WQ_LLM_BASE_URL` / `WQ_LLM_API_KEY` / `WQ_LLM_MODEL` is the API-key fallback.

---

## Current Development Stage

The initial research sidecar pipeline has been implemented or is being completed:

```text
Step 1  Pattern Diagnosis Tool
Step 1.1 Field Family Classifier Refinement
Step 2  Seed Family Dedup + Elite Seed Pool
Step 3  A-B Parent Sampler
Step 4  A-B Hybrid Planner
Step 5  Submission Check Parser
Step 5.1 PASS/PENDING Parser Fix
Step 6  RA Quality Gate / Overfitting Risk Score
Step 7  Settings Evolution Planner
Step 8  SA Readiness Analyzer
```

The next strategic milestone is not more random generation.

The next milestone is:

```text
Unified Research State Report
→ Unified Field Family Classifier
→ Memory-Aware Generation Policy
→ Controlled Generation Integration
→ Settings Variant Runner
→ Correlation Proxy
→ Yearly / Recent-Year Robustness Analyzer
→ Safe A-B Expression Resolver
→ SuperAlpha Experiment Preparation
```

The sidecar pipeline is frozen. New work goes to the brain_miner engine (see "Primary Workflow" above and "Immediate Next Task" below).

Do not directly connect all memory files to legacy generation.

---

## Task Isolation Rules

Implement exactly one requested task at a time.

Do not opportunistically refactor unrelated modules.

When a task is sidecar-only, it must not change:

```text
Step4 generation behavior
Step5 simulation behavior
Step6 mining behavior
GUI behavior
storage schema
existing database files
```

When a task may affect generation, it must:

- be behind explicit feature flags
- preserve flags-off behavior
- include tests proving flags-off legacy behavior
- fail safely and fall back to existing deterministic behavior

Prefer adding small modules over modifying working core modules.

---

## Protected Files and Assets

Do not modify these unless the current task explicitly allows it:

```text
generation_two/core/template_validator.py
generation_two/core/compiler_knowledge.json
generation_two/storage/backtest_storage.py
generation_two/core/simulator_tester.py
generation_two/gui/
generation_two/wqg2/
generation_two_backup_before_codex/
generation_two_backtests.db
```

Never modify, delete, print, or commit:

```text
*.db
*.sqlite
*.sqlite3
credentials
tokens
cookies
sessions
.env
kaggle.json
cache folders
__pycache__
*.pyc
logs
```

Never send raw database dumps, credentials, cookies, session URLs, or platform tokens to any external model or API.

---

## Database Safety Rules

Research and planning tools must read databases safely.

Do not modify the existing `backtest_results` schema unless explicitly requested.

Prefer sidecar files over schema changes.

If persistence is needed, use:

```text
generation_two/memory/
generation_two/reports/
```

Tests must use temporary databases or temporary files.

Real database files must not be modified during tests.

All tools must handle:

```text
missing database
empty database
missing optional columns
malformed rows
malformed JSON
missing expression/template
missing alpha_id
```

---

## Core Safety Gates for Expressions

Any expression that may be submitted, simulated, stored as simulation-ready, or generated by a runtime path must pass these rules:

```text
no unreplaced OPERATOR* placeholders
no unreplaced DATA_FIELD* placeholders unless intentionally valid
no unknown operators
no guessed ts_* operators
no malformed unary calls such as log(x, n), sqrt(x, n), abs(x, n)
no binary missing-input calls such as add(x), subtract(x), greater(x)
no unsafe event input fields
no generic vector/group/reduce leakage
no unapproved Phase C time-series operators
```

Never emit or reintroduce unsafe operators unless explicitly approved:

```text
self_corr
ts_backfill
bucket
trade_when
reduce_*
group_*
vec_*
power
signed_power
quantile
unknown operators
guessed ts_* operators
```

Explicit approval: inside `generation_two/brain_miner/`, `ts_backfill`, `bucket`, `trade_when`, `group_*`, `vec_*`, `power`, `signed_power` and `quantile` are approved whenever they pass `typesys` validation. `self_corr` and `reduce_*` stay forbidden in REGULAR alphas because they are COMBO-scope operators.

Heavy operators are:

```text
ts_corr
ts_covariance
ts_regression
```

Heavy operators must remain controlled and low share unless historical evidence supports them.

---

## Feature Flag Rules

All new generation-affecting features must be disabled by default.

Current and planned feature flags include:

```text
WQ_SELF_LEARNING=0
WQ_ALPHA_MEMORY_BANK=0
WQ_RESULT_AWARE_GENERATION=0
WQ_MUTATION_ENGINE=0
WQ_CRITIC_REPAIRER=0
WQ_EXPERIMENT_PLANNER=0
WQ_DB_SCHEMA_V2=0
WQ_ECONOMIC_ALPHA_LIBRARY=0
WQ_ALPHA_QUALITY_GATE=0
WQ_EVOLUTIONARY_SEARCH=0
WQ_AB_HYBRID_SHARE=0
WQ_PATTERN_DIAGNOSIS=0
WQ_SA_READINESS=0
WQ_MEMORY_AWARE_GENERATION=0
WQ_GENERATION_POLICY=0
WQ_SETTINGS_VARIANT_RUNNER=0
WQ_CORRELATION_PROXY=0
WQ_YEARLY_ROBUSTNESS=0
```

When unset or set to `0`, legacy behavior must remain unchanged.

Feature-flagged integrations must include tests for both:

```text
flags off
flags on
```

---

## Memory and Report Files

Research memory files may include:

```text
generation_two/memory/pattern_diagnosis_latest.json
generation_two/memory/elite_seed_pool.jsonl
generation_two/memory/family_memory.jsonl
generation_two/memory/ab_pair_plan.jsonl
generation_two/memory/ab_hybrid_candidates.jsonl
generation_two/memory/failure_feedback.jsonl
generation_two/memory/ra_quality_scores.jsonl
generation_two/memory/settings_evolution_plan.jsonl
generation_two/memory/combo_candidates.jsonl
generation_two/memory/generation_policy.json
generation_two/memory/settings_variant_run_plan.jsonl
generation_two/memory/field_family_classifier_audit.json
```

Research reports may include:

```text
generation_two/reports/sa_readiness_report.json
generation_two/reports/research_state_report.json
generation_two/reports/research_state_summary.md
generation_two/reports/correlation_proxy_report.json
generation_two/reports/yearly_robustness_report.json
generation_two/reports/self_correlation_summary.json
```

Rules:

- write machine-readable JSON / JSONL / Markdown
- skip malformed records safely
- deduplicate by alpha_id, expression hash, structure family, or record hash when available
- never store credentials or session URLs
- never store raw full DB dumps
- generated sidecar files must not change legacy generation behavior unless an explicit feature flag enables their use

---

## Documentation and Research References

Before WorldQuant alpha research tasks, Codex should read:

```text
docs/research/worldquant_research_principles.md
docs/research/evolutionary_alpha_miner_review.md
docs/research/worldquant_project_roadmap.md
```

External reference projects should live under:

```text
research_refs/
```

They are architecture references only.

Do not import external reference projects into runtime code.

---

## Economic Research Rules

Do not rely on random formula enumeration.

Every generated or promoted alpha should ideally have:

```text
field family
economic thesis
expected direction
preferred operators
known risks
common failure modes
```

A good RA should not be promoted only because of aggregate IS Sharpe.

Consider:

```text
PnL smoothness
yearly stability
recent-year stability
2022 robustness
fitness
returns
drawdown
return/drawdown
turnover reasonableness
long/short balance
operator count
nested depth
field-family risk
black-box model risk
submission feedback
correlation proxy
```

Black-box model fields are not banned, but should receive extra risk review. Examples:

```text
model
mdl
qes
sinc
score
predict
```

Avoid overly complex expressions.

Early-stage generation should prefer:

```text
2–5 operators
```

Mature expressions may use:

```text
4–10 operators
```

Very deep trees should be penalized.

---

## Field Family Policy

A unified field-family classifier should be introduced and reused across modules.

Target module:

```text
generation_two/core/field_family_classifier.py
```

All modules should eventually use it instead of maintaining separate classifiers:

```text
diagnose_alpha_patterns.py
seed_family.py
ra_quality_gate.py
settings_evolution.py
sa_readiness_report.py
generation_policy.py
```

Core families include:

```text
analyst_quarterly_forecast
analyst_yearly_forecast
analyst_balance_sheet_forecast
analyst_normal_forecast
earnings_surprise
quality_profitability
value_valuation
growth
financial_strength
risk_credit_score
innovation_score
annual_fundamental
actual_value_fundamental
price_volume
model_qes_score
unknown
```

Do not invent fields.

Only classify and use fields already available in the workflow.

---

## Seed Family and Elite Pool Rules

Deduplicate by structure, not exact string only.

Example:

```text
ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20)
ts_rank(anl10_cpsfq2_smart_ests_v1_2377, 20)
ts_rank(anl10_cpsfq1_consensus_2351, 20)
```

These may belong to:

```text
ts_rank(ANALYST_QUARTERLY_FORECAST_FIELD, LB_20)
```

Seed family keys should:

- preserve operator structure
- replace concrete fields with field-family tokens
- bucket lookbacks
- avoid collapsing all numbers into `N`
- keep meaningful lookback differences

Elite seed selection should consider:

```text
Sharpe
Fitness
Returns
Drawdown
Margin
Turnover
Long / Short balance
field family
operator count
nested depth
feedback labels
quality_score
risk_score
structure family uniqueness
```

Conservative thresholds:

```text
bootstrap seed: sharpe >= 0.4
official candidate: sharpe >= 0.7
strong seed: sharpe >= 1.0
```

Weak positive seeds should not dominate mutation or hybrid planning.

---

## A-B Hybrid Rules

A-B hybrid must preserve A as the main signal.

```text
A = main signal carrier
B = weak gate / risk filter / regime condition / data-source perturbation / correlation breaker
```

A-B planning should remain safe.

Do not directly emit final expressions until a Safe A-B Expression Resolver exists.

Early safe modes:

```text
settings_variant
weak_gate planning
mild_modifier planning
correlation_breaker planning
```

A first Safe A-B Expression Resolver may only allow very conservative templates, such as:

```text
rank(A) + 0.03 * rank(B)
rank(A) + 0.05 * rank(B)
rank(A) + 0.10 * rank(B)
```

Do not open these early:

```text
trade_when
complex if_else
group_neutralize
A * B
multi-layer hybrid
deep nesting
```

A-B hybrid integration into generation must be behind:

```text
WQ_EVOLUTIONARY_SEARCH=1
```

and low share initially:

```text
WQ_AB_HYBRID_SHARE=0.05
```

---

## Settings Evolution Rules

Settings evolution must be planning-only first.

Settings dimensions may include:

```text
neutralization: MARKET / SECTOR / INDUSTRY / SUBINDUSTRY / STATISTICAL / FAST_FACTORS
decay: 0 / 2 / 4 / 5 / 8 / 10
truncation: 0.01 / 0.03 / 0.05 / 0.08 / 0.10
pasteurization: On / Off
```

Do not run all settings plans automatically.

A future Settings Variant Runner must select only a small high-priority batch:

```text
priority = high
quality_score reasonable
risk_score manageable
not malformed
not unknown_operator
not severe submit_failed
max 10–20 variants per first experiment
```

Settings results must be compared against the original alpha.

---

## Feedback and Quality Rules

Submission feedback must classify only meaningful failures or warnings.

Structured checks with these results should be emitted:

```text
FAIL
ERROR
WARNING
```

These should not be emitted as failure feedback by default:

```text
PASS
PENDING
UNKNOWN
null
missing result
```

RA Quality Gate should classify records into:

```text
reject
observe
mutate_light
mutate_heavy
elite_seed_candidate
```

Strong negative Sharpe may be an inverse candidate only when:

```text
sharpe <= -1.0
expression is syntactically valid
not malformed
not unknown_operator
not event-field rejected
not severe submit_failed
```

Do not blindly reverse all negative alphas.

---

## Correlation and SuperAlpha Rules

Structural diversity is not real correlation.

Until real alpha return series are available, use correlation proxy:

```text
structure_family_similarity
field_family_similarity
operator_similarity
lookback_similarity
settings_similarity
```

When real alpha returns become available, build:

```text
self-correlation matrix
correlation summary
low-correlation candidate pool
```

SuperAlpha preparation should remain analysis-only first.

A SuperAlpha should have:

```text
at least 10 RA
at most 1000 RA
diverse structure families
diverse field families
manageable risk
low self-correlation proxy
low severe failure rate
```

Initial combo policies:

```text
equal_weight
quality_weight
inverse_risk_weight
inverse_volatility_placeholder
```

Do not fake inverse volatility without real return series.

The valid WorldQuant concept is:

```text
stat = generate_stats(alpha);
1 / ts_std_dev(stat.returns, 252)
```

---

## Upcoming Development Roadmap

Follow this order.

### Phase A: Finish Current Research Closure

```text
1. SA Readiness Analyzer v1
```

Outputs:

```text
generation_two/reports/sa_readiness_report.json
generation_two/memory/combo_candidates.jsonl
```

### Phase B: Unify Research View

```text
2. Unified Research State Report v1
3. Unified Field Family Classifier v1
```

Outputs:

```text
generation_two/reports/research_state_report.json
generation_two/reports/research_state_summary.md
generation_two/core/field_family_classifier.py
```

### Phase C: Build Policy Before Integration

```text
4. Memory-Aware Generation Policy v1
```

Output:

```text
generation_two/memory/generation_policy.json
```

This policy should recommend:

```text
increase_operators
reduce_operators
increase_field_families
reduce_field_families
max_heavy_operator_share
mutation_share_recommendation
ab_hybrid_share_recommendation
risk_warnings
```

This policy must not affect generation yet.

### Phase D: Small Controlled Generation Integration

```text
5. Controlled Generation Integration v1
```

Initial safe allocation:

```text
85% existing stable generation
10% elite seed / quality-guided mutation
5% A-B hybrid / settings variant
```

Feature flags:

```text
WQ_MEMORY_AWARE_GENERATION=1
WQ_ALPHA_QUALITY_GATE=1
WQ_EVOLUTIONARY_SEARCH=1
WQ_AB_HYBRID_SHARE=0.05
WQ_MUTATION_SHARE=0.10
```

Flags-off behavior must remain unchanged.

### Phase E: Small Experimental Runners

```text
6. Settings Variant Runner v1
7. Experiment Lineage Tracker v1
8. A/B Test Reporter v1
```

Do not run large batches.

Start with:

```text
10–20 settings variants
30–50 flag-off templates
30–50 flag-on templates
```

### Phase F: Robustness and Correlation

```text
9. Correlation Proxy Report v1
10. Yearly / Recent-Year Robustness Analyzer v1
11. PnL Shape / Stability Analyzer v1
```

### Phase G: Advanced Evolution

```text
12. Safe A-B Expression Resolver v1
13. Inverse Candidate Validator v1
14. Alpha Pool Manager v1
15. SuperAlpha Experiment Preparation v1
```

Do not skip directly to advanced evolution before Phase B and Phase C are complete.

---

## Immediate Next Task

The running system is `brain_miner`. After grok CLI login:

```bash
python generation_two/scripts/brain_miner.py doctor
python generation_two/scripts/brain_miner.py start
```

`start` is the whole loop: both lanes, systematic search, the Grok agent team, submit checks, the daily-budget pause, and crash restart. It does not submit.

```text
1. Keep that continuous run healthy across the daily simulation limit
2. Compare llm / llm_evolve / llm_rescue results with the systematic baseline by near-pass rate per simulation
3. Submit only with `submit <alpha_id> --confirm` after a person reviews the alpha
```

Legacy sidecar tasks (research state report, field family classifier, generation policy, A-B hybrid planning, SuperAlpha readiness) stay frozen until the engine has produced 10–20 submitted alphas.

Validation for engine changes:

```bash
python -m pytest generation_two/tests/test_brain_miner_*.py -q
```

---

## Validation Commands

For Python source changes, prefer compiling project code only:

```bash
python -m compileall generation_two/core generation_two/tools generation_two/tests
python -m pytest generation_two/tests -q
```

Do not compile the virtual environment under:

```text
generation_two/wqg2/
```

For focused changes, also run the relevant focused tests, for example:

```bash
python -m pytest generation_two/tests/test_sa_readiness_report.py -q
python -m pytest generation_two/tests/test_build_research_state_report.py -q
```

Do not claim success if validation was not run for Python changes.

For documentation-only changes such as `AGENTS.md`, Python validation is not required, but the agent must confirm only documentation was modified.

---

## Reporting Requirements

Every Codex task must end with:

```text
changed files
exact behavior changes
generated artifacts
validation commands and results
confirmation that only allowed files were modified
confirmation that real database files were not modified
confirmation that Step4/Step5/Step6/GUI/storage/schema were not modified
flags-off legacy behavior status
remaining warnings or limitations
```

Do not claim legacy behavior is preserved unless:

```text
the task is sidecar-only
or flags-off behavior was tested
or no runtime path was changed
```

---

## Code Style Rules

Prefer:

```text
small modules
pure functions
deterministic output when seed is provided
structured JSON / JSONL outputs
safe fallbacks
explicit rejection reasons
standard library when possible
```

Avoid:

```text
large unrelated refactors
hidden global state
non-deterministic tests
circular imports
new heavy dependencies
runtime side effects
silent DB writes
```

If `seed` is provided, outputs must be deterministic, including timestamps such as `created_at` and `generated_at`.

When `seed` is not provided, real current UTC timestamps are acceptable.

---

## Operational Rules

Stable daily simulation concurrency should usually remain:

```text
WQ_GENERATION_SLOT_COUNT=4
WQ_UI_SLOT_COUNT=4
WQ_SIM_MAX_WORKERS=4
WQ_BRAIN_MAX_CONCURRENT=4
```

If these appear, reduce concurrency or retry later:

```text
429
CONCURRENT_SIMULATION_LIMIT_EXCEEDED
repeated submit failures
API rate limit
```

Do not run overnight immediately after core changes.

Before larger runs, verify:

```text
full tests pass
unknown operator count is zero
placeholder errors are zero
self_corr emissions are zero
event-field rejections are low
failed submit rate is acceptable
simulation timeout is not exploding
DB backup exists
```

Run experiments in small batches:

```text
30–50 templates
20–30 attempted simulations
one variable changed at a time
```

---

## Safety Reminder

The system must become a research-driven alpha miner, not a larger random formula machine.

Preserve the working pipeline first.

Improve intelligence only through:

```text
diagnosis
evidence
sidecar planning
small controlled integration
A/B testing
feedback loops
```

Do not let new modules compromise:

```text
operator safety
field safety
database safety
credential safety
Step4 stability
Step5 stability
Step6 stability
GUI stability
legacy behavior
```

A slow safe system is better than a fast broken system.