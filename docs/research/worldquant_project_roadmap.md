# Updated WorldQuant Project Roadmap

## 0. Current Status

Current project already has:

- WorldQuant Brain submission and polling
- Step4 generation
- Step5 simulation
- database persistence
- result-aware memory
- Economic Alpha Library integration
- basic GUI workflow

Recent results show the system runs, but quality is still weak:

```text
positive_ratio around 0.40
avg_sharpe negative
ts_min / ts_max / heavy operators too frequent
```

Therefore, the next priority is not more random generation. The priority is research feedback.

## 1. Target Architecture

```text
Economic RA Discovery
→ Pattern Diagnosis
→ Elite Seed Pool
→ Seed Family Dedup
→ A-B Hybrid Planner
→ Submission Check Parser
→ Settings Evolution
→ SA Readiness
```

## 2. Phase 1: Analysis Layer

### 2.1 Pattern Diagnosis Tool

Files:

```text
generation_two/tools/diagnose_alpha_patterns.py
generation_two/tests/test_diagnose_alpha_patterns.py
```

Output:

```text
generation_two/memory/pattern_diagnosis_latest.json
```

Analyze:

- total rows
- positive count
- negative count
- avg Sharpe
- best/worst Sharpe
- operator performance
- lookback performance
- field family performance
- top/bottom alpha records
- candidate bad patterns
- recommendations

### 2.2 Fundamental Field Profiler

Files:

```text
generation_two/core/fundamental_field_profiler.py
generation_two/tests/test_fundamental_field_profiler.py
```

Classify fields into:

- analyst_revision
- earnings_surprise
- quality_profitability
- value_valuation
- growth
- financial_strength
- risk_stability
- sentiment_innovation
- price_volume
- model_score
- unknown

## 3. Phase 2: Seed Management

### 3.1 Seed Family Dedup

Files:

```text
generation_two/core/seed_family.py
generation_two/tests/test_seed_family.py
```

Responsibilities:

- parse operators
- parse fields
- parse lookbacks
- infer field family
- compute structure family key
- bucket lookbacks
- deduplicate seed families

### 3.2 Elite Seed Pool Builder

Files:

```text
generation_two/tools/build_elite_seed_pool.py
generation_two/tests/test_build_elite_seed_pool.py
```

Output:

```text
generation_two/memory/elite_seed_pool.jsonl
generation_two/memory/family_memory.jsonl
```

Default thresholds:

- bootstrap: sharpe >= 0.4
- official elite: sharpe >= 0.7
- or fitness >= 0.5
- or quality_tag in elite/excellent/spectacular

Do not modify database.

## 4. Phase 3: Evolutionary Search

### 4.1 A-B Parent Sampler

Files:

```text
generation_two/core/ab_parent_sampler.py
generation_two/tests/test_ab_parent_sampler.py
```

Input:

```text
generation_two/memory/elite_seed_pool.jsonl
```

Output:

```text
generation_two/memory/ab_pair_plan.jsonl
```

Rules:

- A and B must be from different seed families where possible.
- A should be stronger seed.
- B should be heterogeneous.
- B is not the main signal.
- B is a weak gate / regime condition / risk filter / correlation breaker.

### 4.2 A-B Hybrid Planner

Files:

```text
generation_two/core/ab_hybrid_planner.py
generation_two/tools/plan_ab_hybrids.py
generation_two/tests/test_ab_hybrid_planner.py
```

Output:

```text
generation_two/memory/ab_hybrid_candidates.jsonl
```

First version should be planning-only. Do not directly submit to WorldQuant.

## 5. Phase 4: Feedback Layer

### 5.1 Submission Check Parser

Files:

```text
generation_two/core/feedback_classifier.py
generation_two/tools/parse_submission_checks.py
generation_two/tests/test_feedback_classifier.py
```

Failure labels:

- low_sharpe
- low_fitness
- high_self_correlation
- high_production_correlation
- high_turnover
- weight_concentration
- low_subuniverse
- runtime_timeout
- submit_failed

### 5.2 Feedback Memory

Output:

```text
generation_two/memory/failure_feedback.jsonl
```

Each failed alpha should record:

- expression
- failure type
- suspected cause
- recommended fix

## 6. Phase 5: Settings Evolution

Search settings:

- neutralization
- decay
- truncation
- pasteurization
- universe/region where applicable

Do not only mutate expression.

Settings can reduce correlation and improve submitability.

## 7. Phase 6: SA Preparation

Files:

```text
generation_two/tools/sa_readiness_report.py
generation_two/tools/build_combo_candidates.py
generation_two/core/sa_weighting_policy.py
generation_two/tests/test_sa_weighting_policy.py
```

Output:

```text
generation_two/reports/sa_readiness_report.json
generation_two/memory/combo_candidates.jsonl
```

SA rules:

- at least 10 RA
- at most 1000 RA
- equal-weight baseline
- inverse-volatility weighting:

```text
stat = generate_stats(alpha);
1 / ts_std_dev(stat.returns, 252)
```

## 8. Recommended Immediate Order

Do not directly integrate A-B hybrid into generation.

Do this order:

1. save research docs and AGENTS addendum
2. build Pattern Diagnosis Tool
3. build Seed Family + Elite Seed Pool
4. build A-B Parent Sampler
5. build A-B Hybrid Planner planning-only
6. build Submission Check Parser
7. later integrate to Step4 with feature flag

## 9. Feature Flags

Future generation integration should be behind feature flags:

```cmd
set WQ_EVOLUTIONARY_SEARCH=1
set WQ_AB_HYBRID_SHARE=0.10
set WQ_ELITE_SEED_POOL_PATH=generation_two/memory/elite_seed_pool.jsonl
```

All features must be disabled by default.
