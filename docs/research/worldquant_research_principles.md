# WorldQuant Research Principles

This document consolidates the research rules discussed for the user's WorldQuant project.

## 1. Core Direction

The project must move from:

```text
random formula generator
```

to:

```text
RA discovery + low-correlation evolution + SA preparation system
```

A good system should not only generate valid expressions; it should produce economically meaningful, stable, low-correlation, submission-ready alpha candidates.

## 2. Regular Alpha Quality Standard

A high-quality Regular Alpha should satisfy as many of the following as possible:

1. PnL should be smooth and upward-sloping.
2. PnL should not rely on only one or two strong years.
3. Yearly performance should be evenly distributed.
4. Recent years, especially 2018–2022 and 2022, should remain robust.
5. Yearly Sharpe and yearly Fitness should preferably be above 1 in important recent years.
6. Returns should be meaningful; very low-return alphas should be penalized.
7. Return should exceed drawdown; preferably `return / drawdown > 1.1`.
8. Turnover should be reasonable.
9. Extremely low turnover should not be used to create misleadingly high margin.
10. Long and short counts should be reasonably balanced.
11. The alpha should satisfy as many RA submission requirements as possible.
12. PnL should not be dominated by one regime or one time period.

## 3. Stability Tests

A candidate should be stress-tested where possible:

- neutralization sweep
- decay sweep
- truncation sweep
- rank-wrapper test
- sign-wrapper test
- yearly stability
- recent-year stability
- 2022 robustness
- Sharpe trend check

A signal that collapses under small settings changes is likely not robust.

## 4. Correlation Control

An alpha is an investment idea. Similar expressions often represent similar ideas.

Important correlation concepts:

- production correlation: similarity to platform production pool
- self-correlation: similarity within the user's own alpha pool

Guidelines:

- target self-correlation below 0.4 when possible
- below 0.5 is acceptable but should not be a long-term target
- deduplicate by seed family, not only exact expression string
- use neutralization, decay, truncation, output distribution changes, and A-B hybrid correlation breakers to reduce correlation

## 5. Overfitting Control

A system that repeatedly tries many operators can force good IS results.

Main overfitting risks:

- excessive operator nesting
- too many operators
- complex multi-layer transformations
- excessive use of black-box model fields
- repeated search around the same field and operator family
- optimizing only aggregate IS Sharpe
- ignoring OS / recent-year stability

Operator-count rule:

- early stage: prefer 2–5 operators
- mature stage: 4–10 operators is reasonable
- avoid very deep expression trees

Black-box model fields such as model/qes/sinc-style fields should be treated as higher overfitting risk.

## 6. Preferred Operator Policy

Prioritize:

```text
ts_delta
ts_rank
ts_zscore
ts_mean
rank
zscore
group_rank
group_zscore
group_neutralize
```

Use with control:

```text
ts_std_dev
ts_sum
ts_arg_min
ts_arg_max
normalize
scale
winsorize
log
divide
subtract
multiply
```

Use at low share or after evidence:

```text
ts_min
ts_max
ts_corr
ts_covariance
ts_regression
trade_when
if_else
group_backfill
```

Avoid opening too early:

```text
self_corr
ts_backfill
bucket
reduce_*
vec_*
power
signed_power
quantile
unknown operators
guessed ts_* operators
```

## 7. Economic Field Families

Main field families:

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

Examples:

- smart_ests, consensus, forecast, estimate -> analyst_revision
- pred_surps, surprise, eps -> earnings_surprise
- roe, roa, margin, profit, ebit, ebitda, cashflow -> quality_profitability
- book, bvps, value, valuation, yield -> value_valuation
- growth, sales_growth, revenue_growth -> growth
- debt, leverage, liquidity, current_ratio -> financial_strength
- volatility, risk, beta, uncertainty -> risk_stability
- sentiment, innovation, score, qes, sinc, model -> sentiment_innovation/model_score
- close, open, high, low, volume, vwap, return -> price_volume

## 8. A-B Hybrid Principle

A-B hybrid should not destroy the main signal.

- A = main signal carrier
- B = weak gate, regime condition, risk filter, data-source perturbation, or correlation breaker

Avoid aggressive:

```text
A + B
A * B
```

unless explicitly tested.

Prefer:

```text
preserve A
use B to modify trading sample, risk exposure, output distribution, or correlation
```

## 9. SuperAlpha Principles

SuperAlpha is a combination of Regular Alphas.

Basic rules:

- at least 10 RA
- at most 1000 RA
- first baseline: equal-weight combo
- advanced weighting: use `generate_stats(alpha)`

Low-volatility weighting idea:

```text
stat = generate_stats(alpha);
1 / ts_std_dev(stat.returns, 252)
```

This gives higher weight to smoother RA and lower weight to volatile RA.

SA evaluation should include:

- recent performance
- 2022 robustness
- OS/IS decay
- self-correlation
- production correlation
- Sharpe
- Fitness
- Turnover
- long/short balance
- portfolio improvement

Good SA target ideas:

- stable
- not decaying
- IS Sharpe / Fitness above 5
- production correlation below 0.5
- OS should remain meaningful after decay

## 10. Project Principle

The system should not ask only:

```text
Can this alpha run?
```

It should ask:

```text
Is this alpha economically meaningful?
Is it robust?
Is it low-correlation?
Is it simple enough?
Is it suitable for elite seed pool?
Is it useful for future SA construction?
```
