import json
from pathlib import Path
import random
import subprocess
import sys

from generation_two.tools.build_hypothesis_batch import (
    ALLOWED_OPERATORS,
    BATCH_ID,
    CATALOG_LIMIT,
    FIELDS,
    LOCKED_SETTINGS,
    WAVE1_LIMIT,
    build_hypothesis_batch,
    judge_hypothesis_results,
    screen_expression,
    write_bundle,
)
from generation_two.tools.run_controlled_simulation_queue import (
    run_controlled_simulation_queue,
    validate_queue_row,
)


def test_catalog_is_frozen_sign_preserving_and_within_runner_caps():
    bundle = build_hypothesis_batch(seed=1)
    wave1 = bundle["wave1"]
    held = bundle["held"]

    assert bundle["card"]["catalog_count"] == CATALOG_LIMIT
    assert len(wave1) == WAVE1_LIMIT
    assert len(held) == CATALOG_LIMIT - WAVE1_LIMIT
    assert wave1[0]["role"] == "smoke"
    assert wave1[0]["expression"] == "rank(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66))"
    assert {row["settings"]["region"] for row in wave1} == {"USA"}
    assert {row["settings"]["universe"] for row in wave1} == {"TOP3000"}
    assert {row["settings"]["delay"] for row in wave1} == {1}
    assert {row["settings"]["neutralization"] for row in wave1} == {"SUBINDUSTRY"}
    assert {row["settings"]["decay"] for row in wave1} == {6}
    expressions = [row["expression"] for row in wave1 + held]
    assert len(expressions) == len(set(expressions))
    for row in wave1 + held:
        assert row["auto_submit_allowed"] is False
        assert row["submitted_alpha"] is False
        assert row["settings"] == LOCKED_SETTINGS
        assert screen_expression(row["expression"]) == []
        assert set(_operators(row["expression"])) <= ALLOWED_OPERATORS
        assert any(field in row["expression"] for field in FIELDS)


def test_wave1_rows_pass_existing_runner_safety_gate():
    bundle = build_hypothesis_batch(seed=1)
    for row in bundle["wave1"]:
        assert validate_queue_row(row) == []


def test_dry_run_plans_wave1_and_does_not_submit(tmp_path):
    bundle = build_hypothesis_batch(seed=1)
    queue_path = tmp_path / "queue.jsonl"
    policy_path = tmp_path / "policy.json"
    queue_path.write_text("".join(json.dumps(row) + "\n" for row in bundle["wave1"]), encoding="utf-8")
    policy_path.write_text(json.dumps(bundle["policy"]), encoding="utf-8")

    results, summary = run_controlled_simulation_queue(
        queue_path=queue_path,
        policy_path=policy_path,
        execute=False,
        seed=1,
    )

    assert summary["mode"] == "dry_run"
    assert summary["planned"] == WAVE1_LIMIT
    assert summary["executed"] == 0
    assert summary["safety_refusals"] == {}
    assert all(row["simulation_status"] == "dry_run_planned" for row in results)
    assert all(row["submitted_alpha"] is False for row in results)
    assert all(row["auto_submit_allowed"] is False for row in results)


def test_held_rows_are_not_in_the_runnable_queue():
    bundle = build_hypothesis_batch(seed=1)
    runnable_ids = {row["queue_id"] for row in bundle["wave1"]}
    held_ids = {row["queue_id"] for row in bundle["held"]}
    assert runnable_ids.isdisjoint(held_ids)
    assert all(row["wave"] == 2 and row["status"] == "held_until_wave_1_passes" for row in bundle["held"])


def test_screen_rejects_contaminated_and_forbidden_forms():
    rejected = [
        "abs(and(anl10_cpsfq1_smart_ests_v1_2357, 10))",
        "rank(ts_mean(fnd44_cashflow_accruals, 66))",
        "rank(ts_backfill(anl10_cpsfq1_smart_ests_v1_2357, 66))",
        "group_rank(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66), densify(market))",
        "vec_sum(anl10_cpsfq1_smart_ests_v1_2357)",
        "rank(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 20))",
        "rank(ts_zscore(close, 66))",
        "rank(ts_min(anl10_cpsfq1_smart_ests_v1_2357, 66))",
        "winsorize(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66), std=4)",
        "rank(ts_zscore(<field>, 66))",
        "rank(ts_zscore(DATA_FIELD1, 66))",
        "rank(ts_zscore(anl10_cpsfq1_smart_ests_v1_2357, 66)",
        "quantile(anl10_cpsfq1_smart_ests_v1_2357)",
        "",
    ]
    for expression in rejected:
        assert screen_expression(expression), expression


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
        "ts_scale",
        "vec_sum",
        "winsorize",
        "anl10_cpsfq1_smart_ests_v1_2357",
        "fnd44_cashflow_accruals",
        "66",
        "10",
        "252",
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


def test_judge_dry_run_is_not_a_promotion():
    bundle = build_hypothesis_batch(seed=1)
    records = [
        {
            "queue_id": row["queue_id"],
            "role": row["role"],
            "simulation_status": "dry_run_planned",
            "sharpe": 2.0,
            "fitness": 2.0,
            "turnover": 0.1,
        }
        for row in bundle["wave1"]
    ]
    verdict = judge_hypothesis_results(records)
    assert verdict["verdict"] == "not_simulated"
    assert verdict["submit_allowed"] is False
    assert verdict["wave2_allowed"] is False


def test_judge_promotion_requires_full_bar_and_blocks_submit():
    passing = {
        "queue_id": f"{BATCH_ID}_0002",
        "simulation_status": "simulation_succeeded",
        "sharpe": 1.25,
        "fitness": 1.0,
        "turnover": 0.40,
    }
    weak = {
        "queue_id": f"{BATCH_ID}_0003",
        "simulation_status": "simulation_succeeded",
        "sharpe": 1.8,
        "fitness": 1.4,
        "turnover": 0.01,
    }
    verdict = judge_hypothesis_results([passing, weak, {"simulation_status": "simulation_succeeded", "sharpe": "bad"}])
    assert verdict["verdict"] == "continue_this_hypothesis"
    assert verdict["promotion_pass_ids"] == [f"{BATCH_ID}_0002"]
    assert verdict["submit_allowed"] is False
    assert verdict["auto_submit_allowed"] is False
    assert verdict["wave2_allowed"] is True


def test_judge_invalid_smoke_field_stops_the_hypothesis():
    records = [
        {
            "queue_id": f"{BATCH_ID}_0001",
            "role": "smoke",
            "simulation_status": "simulation_failed",
            "error_message": "Attempted to use unknown variable",
            "sharpe": 3,
            "fitness": 3,
            "turnover": 0.1,
        },
        {
            "queue_id": f"{BATCH_ID}_0002",
            "simulation_status": "simulation_succeeded",
            "sharpe": 1.6,
            "fitness": 1.2,
            "turnover": 0.2,
        },
    ]
    verdict = judge_hypothesis_results(records)
    assert verdict["verdict"] == "field_unavailable"
    assert verdict["wave2_allowed"] is False
    assert verdict["submit_allowed"] is False


def test_rate_limit_blocks_wave2_even_if_another_row_passes():
    verdict = judge_hypothesis_results(
        [
            {
                "queue_id": f"{BATCH_ID}_0002",
                "simulation_status": "simulation_succeeded",
                "sharpe": 1.4,
                "fitness": 1.1,
                "turnover": 0.2,
            },
            {
                "queue_id": f"{BATCH_ID}_0003",
                "simulation_status": "simulation_failed",
                "error_message": "429 CONCURRENT_SIMULATION_LIMIT_EXCEEDED",
            },
        ]
    )
    assert verdict["verdict"] == "simulation_incomplete"
    assert verdict["promotion_pass_ids"] == [f"{BATCH_ID}_0002"]
    assert verdict["wave2_allowed"] is False
    assert verdict["submit_allowed"] is False


def test_judge_infrastructure_failure_does_not_kill_the_hypothesis():
    verdict = judge_hypothesis_results(
        [
            {
                "queue_id": f"{BATCH_ID}_0001",
                "simulation_status": "simulation_failed",
                "error_message": "429 CONCURRENT_SIMULATION_LIMIT_EXCEEDED",
            }
        ]
    )
    assert verdict["verdict"] == "simulation_incomplete"
    assert verdict["wave2_allowed"] is False
    assert verdict["submit_allowed"] is False


def test_nested_allowed_operators_stay_outside_the_frozen_catalog():
    expression = "rank(ts_zscore(rank(ts_rank(anl10_cpsfq1_smart_ests_v1_2357, 66)), 126))"
    assert "expression_outside_frozen_catalog" in screen_expression(expression)


def test_judge_kill_when_simulations_miss_the_bar():
    verdict = judge_hypothesis_results(
        [
            {
                "queue_id": f"{BATCH_ID}_0001",
                "simulation_status": "simulation_succeeded",
                "sharpe": 0.8,
                "fitness": 0.2,
                "turnover": 0.2,
            }
        ]
    )
    assert verdict["verdict"] == "kill_hypothesis"
    assert verdict["wave2_allowed"] is False


def test_judge_skips_non_dicts_and_empty_input():
    assert judge_hypothesis_results([])["verdict"] == "not_simulated"
    assert judge_hypothesis_results(["bad", None, 3])["rows_read"] == 0


def test_cli_writes_sidecar_files_without_touching_runner_defaults(tmp_path):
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
    assert payload["policy"]["max_concurrent_simulations"] == 2
    assert len(rows) == WAVE1_LIMIT
    assert "Submit Alpha: disabled" in completed.stdout
    source = Path("generation_two/tools/build_hypothesis_batch.py").read_text(encoding="utf-8")
    assert "simulator_tester" not in source
    assert "backtest_storage" not in source
    assert "credential" not in source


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
