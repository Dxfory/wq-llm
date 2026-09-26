# Hypothesis Batch 018

- hypothesis_id: usa_d1_carrier_v1
- runnable simulations: 3
- concurrency: 1
- cooldown: 5 seconds
- auto_submit_allowed: false

## Why these three

The one-input hump `d5bzYl1Y` cut the statistical reversal from Sharpe 1.92 to 0.40. That line is closed.

The 50-day moving-average reversal `RRbz969o` is Sharpe 1.16 and Fitness 0.35. Return/drawdown is 0.88. Closed.

The 52-week-high continuation `O0NzRlo7` is Sharpe -0.69. It is not an inverse. Closed.

The statistical five-day reversal still has the only LOW_SHARPE pass with a close cluster, 1.43 versus 1.58. Fitness is 0.67 and LOW_2Y_SHARPE is 1.46. The own-history P/E already passes Fitness and two-year Sharpe.

## Probes

- `reversal_pe_blend`: `rank(-ts_mean(returns, 5)) + 0.10 * rank(-diff_current_vs_hist_pe_ratio)`
  - neutralization: STATISTICAL
  - hypothesis: The reversal carries Sharpe and cluster. A 0.10 own-history P/E rank adds the 2022-2023 leg.
- `five_day_ts_rank_reversal`: `rank(-ts_rank(returns, 5))`
  - neutralization: STATISTICAL
  - hypothesis: Replacing the five-day mean with a five-day rank keeps the reversal and reduces outlier-driven turnover.
- `shareholder_yield_level`: `rank(total_yield_with_buybacks)`
  - neutralization: INDUSTRY
  - hypothesis: Dividend yield plus net buyback yield is a slow shareholder-yield level with almost no existing alphas.

## Settings

- USA, TOP3000, delay 1, decay 0, truncation 0.08, pasteurization On
- Neutralization is STATISTICAL on the first two rows and INDUSTRY on the third

## Gates

- The blend and the ts_rank swap must keep Sharpe strictly above 1.58 and raise Fitness by at least 0.05 from 0.67.
- The shareholder-yield row uses the absolute gate and return/drawdown >= 1.1.
- The weight stays 0.10. No decay, second operator swap, or submission follows.
- Submit Alpha stays off.
