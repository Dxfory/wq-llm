# QuantML Controlled Mining Launch Pack

## Summary

- generated_at: 1970-01-01T00:00:00+00:00
- selected_count: 20
- queue_count: 20
- first_execute_batch_size: 10
- Submit Alpha: disabled
- Mode: controlled simulation queue plus manual run sheet

## Selected Template Distribution

- quantml_high_win_A: 4
- quantml_high_win_B: 3
- quantml_high_win_C: 3
- quantml_high_win_D: 3
- quantml_high_win_E: 4
- quantml_high_win_F: 3

## How To Start

- Dry run: python generation_two/tools/run_controlled_simulation_queue.py --queue generation_two/memory/quantml_controlled_simulation_queue.jsonl --policy generation_two/memory/quantml_controlled_simulation_policy.json --max-items 10 --seed 42
- Execute small batch: python generation_two/tools/run_controlled_simulation_queue.py --queue generation_two/memory/quantml_controlled_simulation_queue.jsonl --policy generation_two/memory/quantml_controlled_simulation_policy.json --out generation_two/memory/quantml_controlled_simulation_results.jsonl --summary-out generation_two/reports/quantml_controlled_simulation_run_summary.md --execute --max-items 10

## Tasks

### Task 1: quantml_high_win_A_adapted_0001

- template: quantml_high_win_A
- priority_score: 84.0
- expression:

```text
rank(ts_rank(operating_income / equity, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=SUBINDUSTRY, decay=0, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 2: quantml_high_win_E_adapted_0001

- template: quantml_high_win_E
- priority_score: 84.0
- expression:

```text
0.5 * rank(-(close / open - 1)) + 0.5 * rank(ts_rank(operating_income / equity, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=12, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 3: quantml_high_win_B_adapted_0001

- template: quantml_high_win_B
- priority_score: 77.6
- expression:

```text
rank(ts_rank(est_eps / close, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=2, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 4: quantml_high_win_C_adapted_0001

- template: quantml_high_win_C
- priority_score: 76.0
- expression:

```text
rank(ts_rank(cashflow_efficiency_rank_derivative / equity, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=0, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 5: quantml_high_win_D_adapted_0001

- template: quantml_high_win_D
- priority_score: 75.2
- expression:

```text
0.5 * rank(ts_rank(operating_income / equity, 126)) + 0.5 * rank(ts_rank(est_eps / close, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=SUBINDUSTRY, decay=4, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 6: quantml_high_win_F_adapted_0001

- template: quantml_high_win_F
- priority_score: 60.4
- expression:

```text
rank(ts_rank(operating_income / sales * sales / assets, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=4, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 7: quantml_high_win_A_adapted_0002

- template: quantml_high_win_A
- priority_score: 84.0
- expression:

```text
rank(ts_rank(earnings_per_share_estimate_count / book_value_per_share_min_guidance_qtr, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=SUBINDUSTRY, decay=0, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 8: quantml_high_win_E_adapted_0002

- template: quantml_high_win_E
- priority_score: 84.0
- expression:

```text
0.5 * rank(-(close / open - 1)) + 0.5 * rank(ts_rank(earnings_per_share_estimate_count / book_value_per_share_min_guidance_qtr, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=12, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 9: quantml_high_win_B_adapted_0002

- template: quantml_high_win_B
- priority_score: 77.6
- expression:

```text
rank(ts_rank(analyst_revision_rank_derivative / close, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=2, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 10: quantml_high_win_C_adapted_0002

- template: quantml_high_win_C
- priority_score: 76.0
- expression:

```text
rank(ts_rank(free_cash_flow_per_share_max_guidance / book_value_per_share_min_guidance_qtr, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=0, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 11: quantml_high_win_D_adapted_0002

- template: quantml_high_win_D
- priority_score: 75.2
- expression:

```text
0.5 * rank(ts_rank(earnings_per_share_estimate_count / book_value_per_share_min_guidance_qtr, 126)) + 0.5 * rank(ts_rank(analyst_revision_rank_derivative / close, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=SUBINDUSTRY, decay=4, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 12: quantml_high_win_F_adapted_0002

- template: quantml_high_win_F
- priority_score: 60.4
- expression:

```text
rank(ts_rank(earnings_per_share_estimate_count / sales_estimate_count * sales_estimate_count / assets_curr, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=4, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 13: quantml_high_win_A_adapted_0003

- template: quantml_high_win_A
- priority_score: 84.0
- expression:

```text
rank(ts_rank(earnings_certainty_rank_derivative / book_value_per_share_2, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=SUBINDUSTRY, decay=0, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 14: quantml_high_win_E_adapted_0003

- template: quantml_high_win_E
- priority_score: 84.0
- expression:

```text
0.5 * rank(-(close / open - 1)) + 0.5 * rank(ts_rank(earnings_certainty_rank_derivative / book_value_per_share_2, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=12, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 15: quantml_high_win_B_adapted_0003

- template: quantml_high_win_B
- priority_score: 77.6
- expression:

```text
rank(ts_rank(eps_max_guidance_quarterly / close, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=2, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 16: quantml_high_win_C_adapted_0003

- template: quantml_high_win_C
- priority_score: 76.0
- expression:

```text
rank(ts_rank(cashflow_per_share_max_guidance_quarterly / book_value_per_share_2, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=0, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 17: quantml_high_win_D_adapted_0003

- template: quantml_high_win_D
- priority_score: 75.2
- expression:

```text
0.5 * rank(ts_rank(earnings_certainty_rank_derivative / book_value_per_share_2, 126)) + 0.5 * rank(ts_rank(eps_max_guidance_quarterly / close, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=SUBINDUSTRY, decay=4, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 18: quantml_high_win_F_adapted_0003

- template: quantml_high_win_F
- priority_score: 60.4
- expression:

```text
rank(ts_rank(earnings_certainty_rank_derivative / sales_estimate_count_quarterly * sales_estimate_count_quarterly / max_total_assets_guidance_2, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=4, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 19: quantml_high_win_A_adapted_0004

- template: quantml_high_win_A
- priority_score: 84.0
- expression:

```text
rank(ts_rank(cashflow_efficiency_rank_derivative / book_value_per_share_reported_value, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=SUBINDUSTRY, decay=0, pasteurization=On, truncation=0.08
- submit_alpha: NO

### Task 20: quantml_high_win_E_adapted_0004

- template: quantml_high_win_E
- priority_score: 84.0
- expression:

```text
0.5 * rank(-(close / open - 1)) + 0.5 * rank(ts_rank(cashflow_efficiency_rank_derivative / book_value_per_share_reported_value, 126))
```

- settings: region=USA, universe=TOP3000, delay=1, neutralization=INDUSTRY, decay=12, pasteurization=On, truncation=0.08
- submit_alpha: NO

## Warnings

- No external API call was made by this launch-pack builder.
- No database was read or modified.
- Submit Alpha is disabled in policy and queue records.
- Step4, Step5, Step6, GUI, storage schema, and real database files are not modified.
- QuantML candidates still need local simulation evidence before Step4 integration.
