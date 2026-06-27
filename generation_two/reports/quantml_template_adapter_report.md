# QuantML Template Adapter Report

## Summary

- generated_at: 1970-01-01T00:00:00+00:00
- adapter_version: quantml_template_adapter_v1
- source_project: QuantML-Research/wq-alpha-research
- prototype_count: 6
- external_field_count: 290
- field_mapping_candidate_count: 70
- adapted_candidate_count: 50
- high_priority_candidate_count: 25
- sidecar_only: True
- auto_submit_allowed: False
- auto_simulate_allowed: False

## Slot Candidate Distribution

- ANALYST_EPS_FIELD: 40
- ASSETS_FIELD: 7
- FCF_FIELD: 3
- PRICE_CLOSE_FIELD: 1
- PRICE_OPEN_FIELD: 1
- PROFIT_FIELD: 11
- SALES_FIELD: 7

## Missing Slot Distribution

- EQUITY_FIELD: 4

## Candidate Template Distribution

- quantml_high_win_B: 25
- quantml_high_win_F: 25

## Top Candidates

- quantml_high_win_B_adapted_0001: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_aeps_best_cur_fiscal_qtr_period / close, 126))
- quantml_high_win_B_adapted_0002: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_aeps_best_crncy_iso / close, 126))
- quantml_high_win_B_adapted_0003: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_aeps_best_eeps_cur_yr / close, 126))
- quantml_high_win_B_adapted_0004: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_aeps_expected_report_dt / close, 126))
- quantml_high_win_B_adapted_0005: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_analyst_best_eeps_nxt_yr / close, 126))
- quantml_high_win_B_adapted_0006: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_aeps_expected_report_time / close, 126))
- quantml_high_win_B_adapted_0007: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_aeps_best_eeps_nxt_yr / close, 126))
- quantml_high_win_B_adapted_0008: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_analyst_best_cur_fiscal_qtr_period / close, 126))
- quantml_high_win_B_adapted_0009: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(mdl211_delta_epsy_y1_predict / close, 126))
- quantml_high_win_B_adapted_0010: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(mdl211_delta_epsq_q1_predict / close, 126))
- quantml_high_win_B_adapted_0011: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_aeps_best_cur_fiscal_year_period / close, 126))
- quantml_high_win_B_adapted_0012: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(mdl211_delta_epsq_q1_madp / close, 126))
- quantml_high_win_B_adapted_0013: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_analyst_best_eeps_cur_yr / close, 126))
- quantml_high_win_B_adapted_0014: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_analyst_expected_report_dt / close, 126))
- quantml_high_win_B_adapted_0015: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_analyst_best_crncy_iso / close, 126))
- quantml_high_win_B_adapted_0016: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_analyst_expected_report_time / close, 126))
- quantml_high_win_B_adapted_0017: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(anl69_analyst_best_cur_fiscal_year_period / close, 126))
- quantml_high_win_B_adapted_0018: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(mdl211_delta_epsq_q3_predict / close, 126))
- quantml_high_win_B_adapted_0019: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(mdl211_delta_epsq_q2_predict / close, 126))
- quantml_high_win_B_adapted_0020: score=77.6, template=quantml_high_win_B, expr=rank(ts_rank(mdl211_delta_epsq_q4_predict / close, 126))

## Learning Flow Hooks

- quantml_template_prototypes.jsonl stores immutable external high-win template archetypes.
- quantml_field_library_index.jsonl stores the external field universe for search and slot scoring.
- quantml_field_mapping_candidates.jsonl lets future learning promote fields by observed results.
- quantml_adapted_template_candidates.jsonl is planned-only evidence for controlled manual simulation.

## Warnings

- No automatic simulation or submission was performed.
- External templates remain reference-derived and must be validated by local results before generation integration.
- Full 4367-field expansion should be filtered by slot, family, coverage, alpha_count, and observed result evidence.
- Do not enable Step4 generation consumption until explicit feature flags and flags-off tests exist.
