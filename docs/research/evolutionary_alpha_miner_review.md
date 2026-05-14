# Evolutionary Alpha Miner Review

This document summarizes what can be learned from the external project `Evolutionary-Alpha-Miner`.

## 1. Actual Contents of the External Project

The repo is a small research prototype. Main files:

```text
README.md
ROADMAP.md
requirements.txt
examples/toy_demo.py
```

The key demo is in:

```text
examples/toy_demo.py
```

The project includes:

1. synthetic seed pool
2. expression normalization and family hashing
3. diverse A-B parent sampling
4. candidate hybrid generation
5. fake evaluator
6. end-to-end toy demo

It does not include:

- real WorldQuant alphas
- real seed expressions
- real alpha ids
- real API
- real backtest results
- private account/session information

Therefore, it does not provide directly usable high-quality seeds. Its value is the search framework.

## 2. Main Difference From Current Project

Current project:

```text
field/economic-hypothesis-driven generation
```

External project:

```text
seed-driven evolutionary search
```

Best combined direction:

```text
Economic Library discovers new RA seeds.
Evolutionary Miner evolves good seeds into low-correlation variants.
```

## 3. Components Worth Migrating

### 3.1 Seed Data Structure

Toy version:

```python
Seed(seed_id, tag, expression, family_hash, score)
```

Project version should become:

```text
SeedRecord:
- source_row_id
- alpha_id
- expression/template
- region
- universe
- neutralization
- decay
- truncation
- sharpe
- fitness
- returns
- turnover
- drawdown
- margin
- long_count
- short_count
- field_family
- operators
- fields
- lookbacks
- structure_family_key
- quality_score
```

Save implementation to:

```text
generation_two/core/seed_family.py
```

### 3.2 Expression Normalization / Family Hashing

Toy idea:

```text
normalize expression
hash normalized form
```

Do not directly replace all numbers with `N`.

WorldQuant version should:

1. lowercase and strip spaces
2. parse operators
3. replace concrete fields with field-family tokens
4. bucket lookbacks
5. preserve operator structure

Example:

```text
ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 20)
```

becomes:

```text
ts_rank(ANALYST_REVISION_FIELD, LB_20)
```

### 3.3 Diverse A-B Parent Sampling

Borrow the idea:

- A and B should come from different seed families.
- prioritize heterogeneous tag pairs.
- limit repeated parent usage.
- use seed quality score as sampling weight.

Save implementation to:

```text
generation_two/core/ab_parent_sampler.py
```

Input:

```text
generation_two/memory/elite_seed_pool.jsonl
```

Output:

```text
generation_two/memory/ab_pair_plan.jsonl
```

### 3.4 A-B Hybrid Generation

Toy hybrid types:

- weak_gate_hybrid
- regime_hybrid
- mild_corr_breaker
- dataset_substitution

Migrate in levels:

Level 1: safe light hybrid planning only

```text
rank(A) + 0.05 * rank(B)
A * (1 + 0.05 * rank(B))
rank(A) * rank(B)
```

Level 2: controlled conditional

```text
if_else(rank(B) > 0.5, A, 0.5 * A)
```

Level 3: trade_when only after safety gates

```text
trade_when(condition, A, -1)
```

Save implementation to:

```text
generation_two/core/ab_hybrid_planner.py
generation_two/tools/plan_ab_hybrids.py
```

At first, generate plans only. Do not directly submit.

### 3.5 Feedback Classifier

The toy evaluator is fake, but its categories are useful.

Project categories should include:

- landed
- strong_not_landed
- low_sharpe
- low_fitness
- high_self_correlation
- high_production_correlation
- high_turnover
- weight_concentration
- low_subuniverse
- runtime_timeout
- submit_failed

Save implementation to:

```text
generation_two/core/feedback_classifier.py
generation_two/tools/parse_submission_checks.py
```

## 4. Things Not to Directly Borrow

Do not directly use:

- synthetic seed expressions
- fake scores
- fake evaluator
- toy field names
- toy tag weights
- unrestricted trade_when / group_neutralize / if_else

These are research examples, not production-ready WorldQuant logic.

## 5. How to Store the External Project

Save the external repo as reference only:

```text
research_refs/Evolutionary-Alpha-Miner/
```

Do not import it in production code.

Do not put it under `generation_two/core`.

Do not let tests import it.

It should remain a reference project for Codex to read.

## 6. Migration Priorities

Priority 1:

```text
Pattern Diagnosis Tool
Seed Family Dedup
Elite Seed Pool Builder
```

Priority 2:

```text
A-B Parent Sampler
A-B Hybrid Planner
```

Priority 3:

```text
Submission Check Parser
Feedback Memory
Settings Evolution
```

Priority 4:

```text
SA Readiness Analyzer
Combo Candidate Builder
Inverse Volatility Weighting
```

## 7. Final Evaluation

The external project is valuable as a framework, not as a source of ready-made alpha seeds.

Most useful idea:

```text
Do not generate blindly.
Start from seeds.
Deduplicate by structure.
Pair heterogeneous parents.
Use B as weak correlation breaker.
Use feedback to guide evolution.
```
