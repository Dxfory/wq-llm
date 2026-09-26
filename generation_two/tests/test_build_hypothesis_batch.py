import json
from pathlib import Path
import random
import subprocess
import sys

from generation_two.tools.build_hypothesis_batch import (
    ALLOWED_OPERATORS,
    BATCH_ID,
    CATALOG_LIMIT,
    CONSULTANT_SCREEN,
    FIELD,
    LOCKED_SETTINGS,
    LOOKBACKS,
    OPERATOR,
    PRIMARY_IMPROVEMENT,
    REPLICATION_REFERENCE,
    REPLICATION_TOLERANCE,
    RUNNER_EFFECTIVE_SETTINGS,
    SECONDARY_STABILITY,
    WAVE1_LIMIT,
    build_hypothesis_batch,
    judge_hypothesis_results,
    judge_primary_lookback,
    judge_secondary_lookback,
    screen_expression,
    write_bundle,
)
from generation_two.tools.run_controlled_simulation_queue import (
    map_simulation_settings,
    run_controlled_simulation_queue,
    validate_queue_row,
)


REPLICATION_EXPRESSION = "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20)"


def test_protocol_is_one_variable_and_replication_only():
    bundle = build_hypothesis_batch(seed=1)
    wave1 = bundle["wave1"]
    held = bundle["held"]

    assert bundle["card"]["hypothesis_id"] == "analyst_q1_cps_lookback_v2"
    assert bundle["card"]["catalog_count"] == CATALOG_LIMIT == 3
    assert len(wave1) == WAVE1_LIMIT == 1
    assert len(held) == 2
    assert wave1[0]["role"] == "replication"
    assert wave1[0]["expression"] == REPLICATION_EXPRESSION
    assert wave1[0]["lookback"] == 20
    assert [row["expression"] for row in held] == [
        "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66)",
        "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 126)",
    ]
    assert [row["status"] for row in held] == [
        "held_until_replication_passes",
        "held_until_primary_lookback_improves",
    ]
    assert bundle["card"]["replication_reference"]["sharpe"] == 0.58
    assert bundle["card"]["replication_reference"]["fitness"] == 0.13
    assert bundle["card"]["replication_reference"]["returns"] == 0.0207
    assert bundle["card"]["replication_reference"]["turnover"] == 0.4118
    assert bundle["card"]["replication_tolerance"] == {"sharpe": 0.10, "fitness": 0.05, "returns": 0.01, "turnover": 0.08}
    assert bundle["card"]["primary_improvement"]["min_fitness_delta"] == 0.05
    assert bundle["card"]["primary_improvement"]["min_sharpe_delta"] == -0.05
    assert bundle["card"]["primary_improvement"]["min_turnover_drop"] == 0.05
    assert bundle["card"]["secondary_stability"]["min_fitness_delta"] == 0.0
    assert bundle["card"]["consultant_screen"]["sharpe_gt"] == 1.58
    assert bundle["card"]["consultant_screen"]["turnover_gt"] == 0.01
    assert bundle["card"]["consultant_screen"]["turnover_lt"] == 0.70
    assert bundle["policy"]["max_batch_size"] == 1
    assert bundle["policy"]["max_concurrent_simulations"] == 1
    for row in wave1 + held:
        assert row["auto_submit_allowed"] is False
        assert row["submitted_alpha"] is False
        assert row["settings"] == LOCKED_SETTINGS
        assert row["settings"]["neutralization"] == "INDUSTRY"
        assert row["settings"]["decay"] == 0
        assert screen_expression(row["expression"]) == []
        assert set(_operators(row["expression"])) <= ALLOWED_OPERATORS
        assert FIELD in row["expression"]
        assert "rank(" not in row["expression"]


def test_runner_sends_the_settings_named_on_the_card():
    bundle = build_hypothesis_batch(seed=1)
    mapped = map_simulation_settings(bundle["wave1"][0]["settings"])
    assert mapped.region == "USA"
    assert mapped.universe == "TOP3000"
    assert mapped.delay == 1
    assert mapped.neutralization == "INDUSTRY"
    assert mapped.decay == 0
    assert mapped.truncation == 0.08
    assert mapped.pasteurization == "ON"
    assert mapped.nanHandling == RUNNER_EFFECTIVE_SETTINGS["nanHandling"] == "OFF"
    assert mapped.unitHandling == "VERIFY"
    assert mapped.maxTrade == "OFF"
    assert mapped.testPeriod == "P5Y0M0D"
    assert bundle["card"]["runner_effective_settings"]["testPeriod"] == "P5Y0M0D"
    assert bundle["card"]["runner_effective_settings"]["nanHandling"] == "OFF"


def test_wave1_row_passes_existing_runner_safety_gate():
    bundle = build_hypothesis_batch(seed=1)
    assert validate_queue_row(bundle["wave1"][0]) == []


def test_dry_run_plans_one_replication_and_does_not_submit(tmp_path):
    bundle = build_hypothesis_batch(seed=1)
    queue_path = tmp_path / "queue.jsonl"
    policy_path = tmp_path / "policy.json"
    queue_path.write_text(json.dumps(bundle["wave1"][0]) + "\n", encoding="utf-8")
    policy_path.write_text(json.dumps(bundle["policy"]), encoding="utf-8")

    results, summary = run_controlled_simulation_queue(
        queue_path=queue_path,
        policy_path=policy_path,
        execute=False,
        seed=1,
    )

    assert summary["mode"] == "dry_run"
    assert summary["planned"] == 1
    assert summary["executed"] == 0
    assert summary["safety_refusals"] == {}
    assert results[0]["simulation_status"] == "dry_run_planned"
    assert results[0]["submitted_alpha"] is False
    assert results[0]["expression"] == REPLICATION_EXPRESSION


def test_held_rows_are_not_in_the_runnable_queue():
    bundle = build_hypothesis_batch(seed=1)
    runnable = {row["expression"] for row in bundle["wave1"]}
    held = {row["expression"] for row in bundle["held"]}
    assert runnable == {REPLICATION_EXPRESSION}
    assert runnable.isdisjoint(held)
    assert held == {
        "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66)",
        "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 126)",
    }


def test_screen_rejects_contaminated_rank_and_other_lookbacks():
    rejected = [
        "abs(and(anl10_cpsfq1_smart_ests_v1_2357, 10))",
        "ts_zscore(fnd44_cashflow_accruals, 20)",
        "ts_backfill(anl10_cpsfq1_smart_ests_v1_2357, 20)",
        "rank(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20))",
        "ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 66)",
        "ts_zscore(anl10_cpsfq1_smart_ests_v0_2372, 20)",
        "ts_zscore(anl10_cpsfq1_pred_surps_v2_2364, 66)",
        "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 10)",
        "ts_zscore(close, 20)",
        "winsorize(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20), std=4)",
        "ts_zscore(<field>, 20)",
        "ts_zscore(DATA_FIELD1, 20)",
        "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20",
        "quantile(anl10_cpsfq1_smart_ests_v1_2357)",
        "",
    ]
    for expression in rejected:
        assert screen_expression(expression), expression
    for lookback in LOOKBACKS:
        assert screen_expression(f"{OPERATOR}({FIELD}, {lookback})") == []


def test_fuzz_does_not_accept_random_operator_soup():
    vocabulary = [
        "abs",
        "and",
        "bucket",
        "close",
        "group_rank",
        "power",
        "quantile",
        "rank",
        "trade_when",
        "ts_backfill",
        "ts_delta",
        "ts_max",
        "ts_rank",
        "ts_scale",
        "ts_zscore",
        "vec_sum",
        "winsorize",
        "anl10_cpsfq1_smart_ests_v1_2357",
        "fnd44_cashflow_accruals",
        "20",
        "66",
        "126",
    ]
    rng = random.Random(1)
    accepted = []
    for _ in range(400):
        chunks = [rng.choice(vocabulary) for _ in range(rng.randint(1, 6))]
        expression = "(" * rng.randint(0, 2) + " ".join(chunks) + ")" * rng.randint(0, 2)
        if not screen_expression(expression):
            accepted.append(expression)
    assert accepted == []


def test_seed_makes_queue_bytes_stable(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write(first, seed=7)
    _write(second, seed=7)
    for name in ("card.json", "queue.jsonl", "policy.json", "summary.md"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_judge_dry_run_is_not_replication():
    bundle = build_hypothesis_batch(seed=1)
    row = bundle["wave1"][0]
    verdict = judge_hypothesis_results(
        [
            {
                "queue_id": row["queue_id"],
                "role": row["role"],
                "expression": row["expression"],
                "simulation_status": "dry_run_planned",
                "sharpe": 0.58,
                "fitness": 0.13,
                "returns": 0.0207,
                "turnover": 0.4118,
            }
        ]
    )
    assert verdict["verdict"] == "not_simulated"
    assert verdict["wave2_allowed"] is False
    assert verdict["submit_allowed"] is False


def test_exact_reference_opens_only_the_next_lookback():
    verdict = judge_hypothesis_results([_replication_record()])
    assert verdict["verdict"] == "replication_passed"
    assert verdict["wave2_allowed"] is True
    assert verdict["submit_allowed"] is False
    assert verdict["consultant_screen_pass"] is False


def test_tolerance_boundary_is_inclusive_and_frozen():
    on_boundary = _replication_record(
        sharpe=0.58 + REPLICATION_TOLERANCE["sharpe"],
        fitness=0.13 - REPLICATION_TOLERANCE["fitness"],
        returns=0.0207 + REPLICATION_TOLERANCE["returns"],
        turnover=0.4118 - REPLICATION_TOLERANCE["turnover"],
    )
    outside = _replication_record(sharpe=0.58 + REPLICATION_TOLERANCE["sharpe"] + 0.01)
    assert judge_hypothesis_results([on_boundary])["verdict"] == "replication_passed"
    missed = judge_hypothesis_results([outside])
    assert missed["verdict"] == "replication_failed"
    assert missed["wave2_allowed"] is False
    assert missed["submit_allowed"] is False


def test_consultant_screen_does_not_release_a_different_alpha():
    record = _replication_record(sharpe=1.70, fitness=1.20, returns=0.08, turnover=0.12)
    verdict = judge_hypothesis_results([record])
    assert verdict["verdict"] == "replication_failed"
    assert verdict["consultant_screen_pass"] is True
    assert verdict["wave2_allowed"] is False
    assert verdict["submit_allowed"] is False
    assert CONSULTANT_SCREEN["sharpe_gt"] == 1.58


def test_invalid_replication_field_stops_before_any_pass():
    verdict = judge_hypothesis_results(
        [
            {
                "queue_id": f"{BATCH_ID}_0001",
                "role": "replication",
                "expression": REPLICATION_EXPRESSION,
                "simulation_status": "simulation_failed",
                "error_message": "Attempted to use unknown variable",
                "sharpe": 0.58,
                "fitness": 0.13,
                "returns": 0.0207,
                "turnover": 0.4118,
            }
        ]
    )
    assert verdict["verdict"] == "field_unavailable"
    assert verdict["wave2_allowed"] is False


def test_rate_limit_does_not_count_as_replication_failure():
    verdict = judge_hypothesis_results(
        [
            {
                "queue_id": f"{BATCH_ID}_0001",
                "role": "replication",
                "simulation_status": "simulation_failed",
                "error_message": "429 CONCURRENT_SIMULATION_LIMIT_EXCEEDED",
            }
        ]
    )
    assert verdict["verdict"] == "simulation_incomplete"
    assert verdict["wave2_allowed"] is False
    assert verdict["submit_allowed"] is False


def test_missing_metric_is_unreadable():
    record = _replication_record()
    record["fitness"] = None
    verdict = judge_hypothesis_results([record])
    assert verdict["verdict"] == "replication_unreadable"
    assert verdict["wave2_allowed"] is False


def test_primary_gate_uses_deltas_against_the_new_baseline():
    baseline = _replication_record()
    improved = {
        "expression": "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66)",
        "lookback": 66,
        "simulation_status": "simulation_succeeded",
        "sharpe": 0.58 + PRIMARY_IMPROVEMENT["min_sharpe_delta"],
        "fitness": 0.13 + PRIMARY_IMPROVEMENT["min_fitness_delta"],
        "returns": 0.02,
        "turnover": 0.4118 - PRIMARY_IMPROVEMENT["min_turnover_drop"],
    }
    short_of_fitness = dict(improved)
    short_of_fitness["fitness"] = 0.13 + PRIMARY_IMPROVEMENT["min_fitness_delta"] - 0.01
    improved_verdict = judge_primary_lookback(baseline, improved)
    assert improved_verdict["verdict"] == "primary_improved"
    assert improved_verdict["consultant_screen_pass"] is False
    assert improved_verdict["submit_allowed"] is False
    consultant_probe = dict(improved)
    consultant_probe.update({"sharpe": 1.70, "fitness": 1.20, "returns": 0.08, "turnover": 0.20})
    consultant_verdict = judge_primary_lookback(baseline, consultant_probe)
    assert consultant_verdict["consultant_screen_pass"] is True
    assert consultant_verdict["submit_allowed"] is False
    missed = judge_primary_lookback(baseline, short_of_fitness)
    assert missed["verdict"] == "primary_no_improvement"
    assert missed["submit_allowed"] is False
    assert judge_primary_lookback(baseline, {**improved, "simulation_status": "simulation_failed", "error_message": "429"})[
        "verdict"
    ] == "simulation_incomplete"


def test_secondary_is_stability_and_does_not_submit():
    baseline = _replication_record()
    stable = {
        "expression": "ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 126)",
        "lookback": 126,
        "simulation_status": "simulation_succeeded",
        "sharpe": 0.58 + SECONDARY_STABILITY["min_sharpe_delta"],
        "fitness": 0.13 + SECONDARY_STABILITY["min_fitness_delta"],
        "returns": 0.01,
        "turnover": 0.4118 - SECONDARY_STABILITY["min_turnover_drop"],
    }
    reversed_fitness = dict(stable)
    reversed_fitness["fitness"] = 0.12
    assert judge_secondary_lookback(baseline, stable, "primary_improved")["verdict"] == "lookback_effect_supported"
    assert judge_secondary_lookback(baseline, reversed_fitness, "primary_improved")["verdict"] == "primary_improved_secondary_unstable"
    assert judge_secondary_lookback(baseline, stable, "primary_no_improvement")["verdict"] == "primary_not_improved"
    assert judge_secondary_lookback(baseline, stable, "primary_improved")["submit_allowed"] is False


def test_primary_does_not_run_on_an_unreplicated_baseline():
    baseline = _replication_record(sharpe=1.7, fitness=1.2, returns=0.08, turnover=0.12)
    probe = {
        "lookback": 66,
        "simulation_status": "simulation_succeeded",
        "sharpe": 1.7,
        "fitness": 1.3,
        "returns": 0.08,
        "turnover": 0.05,
    }
    verdict = judge_primary_lookback(baseline, probe)
    assert verdict["verdict"] == "baseline_not_replicated"
    assert verdict["submit_allowed"] is False


def test_nested_expression_stays_outside_the_catalog():
    expression = "ts_zscore(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20), 66)"
    assert "expression_outside_frozen_catalog" in screen_expression(expression)


def test_judge_skips_non_dicts_and_empty_input():
    assert judge_hypothesis_results([])["verdict"] == "not_simulated"
    assert judge_hypothesis_results(["bad", None, 3])["rows_read"] == 0


def test_cli_writes_one_runnable_row(tmp_path):
    card = tmp_path / "card.json"
    queue = tmp_path / "queue.jsonl"
    policy = tmp_path / "policy.json"
    summary = tmp_path / "summary.md"
    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_hypothesis_batch.py",
            "--card",
            str(card),
            "--queue",
            str(queue),
            "--policy",
            str(policy),
            "--summary",
            str(summary),
            "--seed",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(card.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines()]
    assert payload["policy"]["auto_submit_allowed"] is False
    assert payload["policy"]["max_batch_size"] == 1
    assert len(rows) == 1
    assert rows[0]["expression"] == REPLICATION_EXPRESSION
    assert "Submit Alpha: disabled" in completed.stdout
    assert "Runnable simulations: 1" in completed.stdout
    source = Path("generation_two/tools/build_hypothesis_batch.py").read_text(encoding="utf-8")
    assert "simulator_tester" not in source
    assert "backtest_storage" not in source
    assert "credential" not in source


def _replication_record(**overrides):
    record = {
        "queue_id": f"{BATCH_ID}_0001",
        "role": "replication",
        "expression": REPLICATION_REFERENCE["expression"],
        "lookback": 20,
        "simulation_status": "simulation_succeeded",
        "sharpe": REPLICATION_REFERENCE["sharpe"],
        "fitness": REPLICATION_REFERENCE["fitness"],
        "returns": REPLICATION_REFERENCE["returns"],
        "turnover": REPLICATION_REFERENCE["turnover"],
    }
    record.update(overrides)
    return record


def _operators(expression: str) -> list[str]:
    import re

    return re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression)


def _write(directory: Path, seed: int) -> None:
    directory.mkdir()
    bundle = build_hypothesis_batch(seed=seed)
    write_bundle(
        bundle,
        {
            "card": directory / "card.json",
            "queue": directory / "queue.jsonl",
            "policy": directory / "policy.json",
            "summary": directory / "summary.md",
        },
    )
