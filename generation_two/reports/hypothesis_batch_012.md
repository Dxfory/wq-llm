# Hypothesis Batch 012

- hypothesis_id: usa_d1_check_gap_v1
- runnable simulations: 3
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false
- parent yield alpha: 88jJnGQz
- parent reversal alpha: P02zpNrW

## Why these three

The 60-day earnings-yield z-score is the strongest measured book: Sharpe 1.12, Fitness 0.51, return/drawdown 0.58. The alpha page shows WARNING on LOW_SHARPE (1.12 vs 1.58), LOW_FITNESS (0.51 vs 1.0), LOW_2Y_SHARPE (0.42 vs 1.58), and CLUSTER_TEST (1.14 vs 1.58). Turnover, weight, sub-universe, and pyramid PASS. The yearly path is strong in 2016–2017 and 2019–2021, and weak in 2022 (0.57) and 2023 (0.35).

The five-day return rank is Sharpe −1.32 with legal turnover and a balanced book. Yearly Sharpe is negative in 2022 (−1.83) and 2023 (−2.18), so the reversed sign is the reversal test. The sign is not flipped in place.

## Probes

- `yield_z60_rank_wrapper`: `rank(ts_zscore(earnings_yield_smartest_fy1, 60))`
  - hypothesis: Cross-sectional rank of the 60-day earnings-yield z-score improves return over drawdown without giving back the Sharpe.
- `five_day_reversal`: `rank(-ts_mean(returns, 5))`
  - hypothesis: The measured five-day return is an inverse. Recent years are the negative leg, so the reversed sign is the reversal test.
- `yield_z20`: `ts_zscore(earnings_yield_smartest_fy1, 20)`
  - hypothesis: A 20-day earnings-yield deviation responds to 2022-2023, where the 60-day window faded.

## Shared settings

- USA, TOP3000, delay 1, INDUSTRY, decay 0, truncation 0.08, pasteurization On

## Gates

- Rank wrapper must first clear the absolute gate, then keep Sharpe >= 1.02, Fitness >= 0.40, and return/drawdown >= 0.68. A full candidate still needs return/drawdown >= 1.1.
- The other two rows use the family gate: Sharpe >= 0.70, Fitness >= 0.25, returns >= 0.03, turnover strictly between 1% and 70%, return/drawdown >= 1.1, both sides positive.
- Sharpe <= -1.0 with balanced legal turnover stops for confirmation and does not flip the sign.
- No decay, neutralization, or submission follows this wave.
- Submit Alpha stays off.
