import inspect
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import build_template_lab_candidates as template_lab_cli
import template_lab
from template_lab import (
    TemplateLabConfig,
    build_template_lab_candidates,
    load_seed_templates,
    load_template_scorecard,
    mutate_template,
    render_template_candidate,
)


SEED_POOL = ROOT / "generation_two" / "config" / "template_seed_pool.jsonl"


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _small_scorecard(rows):
    return {row["template_id"]: row for row in rows}


def test_seed_pool_loads():
    seeds = load_seed_templates(SEED_POOL)
    assert 30 <= len(seeds) <= 50
    assert all(seed.template_id for seed in seeds)
    assert all("FIELD" in seed.template_expression for seed in seeds)


def test_deterministic_candidate_generation_with_fixed_seed():
    seeds = load_seed_templates(SEED_POOL)
    config = TemplateLabConfig(max_candidates=25, seed=123)
    first = build_template_lab_candidates(seeds, {}, config)["candidates"]
    second = build_template_lab_candidates(seeds, {}, config)["candidates"]
    assert first == second


def test_candidate_schema_contains_required_fields():
    seeds = load_seed_templates(SEED_POOL)
    candidate = build_template_lab_candidates(seeds, {}, TemplateLabConfig(max_candidates=1, seed=7))["candidates"][0]
    required = {
        "candidate_id",
        "template_id",
        "template_signature",
        "expression",
        "economic_theme",
        "economic_rationale",
        "generation_mode",
        "field_family",
        "operator_family",
        "lookback_values",
        "region",
        "universe",
        "delay",
        "neutralization",
        "decay",
        "truncation",
        "source_template_score",
        "source_template_status",
        "source_confidence_score",
        "dedup_key",
        "created_at_utc",
    }
    assert required <= set(candidate)
    assert candidate["submit_alpha_allowed"] is False
    assert candidate["auto_submit_allowed"] is False


def test_generation_shares_are_approximately_respected():
    seeds = load_seed_templates(SEED_POOL)
    result = build_template_lab_candidates(
        seeds,
        {},
        TemplateLabConfig(max_candidates=100, seed=42, exploit_share=0.60, mutation_share=0.25, exploration_share=0.15),
    )
    counts = Counter(row["generation_mode"] for row in result["candidates"])
    assert 50 <= counts["exploit"] <= 70
    assert 15 <= counts["mutation"] <= 35
    assert 8 <= counts["exploration"] <= 25


def test_insufficient_evidence_scorecard_does_not_punish_template():
    seeds = load_seed_templates(SEED_POOL)
    target = seeds[0]
    scorecard = _small_scorecard(
        [
            {
                "template_id": target.template_id,
                "template_signature": "ignored",
                "template_status": "insufficient_evidence",
                "template_score": 10.0,
                "confidence_score": 0.0,
            }
        ]
    )
    result = build_template_lab_candidates([target], scorecard, TemplateLabConfig(max_candidates=5, seed=1))
    assert len(result["candidates"]) == 5
    assert all(row["template_id"] == target.template_id for row in result["candidates"])
    assert all(row["source_template_status"] == "insufficient_evidence" for row in result["candidates"])


def test_retired_templates_excluded_by_default():
    seeds = load_seed_templates(SEED_POOL)
    retired = seeds[0]
    active = seeds[1]
    scorecard = _small_scorecard(
        [
            {"template_id": retired.template_id, "template_status": "retired", "template_score": 99.0, "confidence_score": 1.0},
            {"template_id": active.template_id, "template_status": "active", "template_score": 60.0, "confidence_score": 0.5},
        ]
    )
    result = build_template_lab_candidates([retired, active], scorecard, TemplateLabConfig(max_candidates=10, seed=2))
    assert {row["template_id"] for row in result["candidates"]} == {active.template_id}


def test_dedup_works_for_repeated_single_seed():
    seeds = load_seed_templates(SEED_POOL)
    result = build_template_lab_candidates([seeds[0]], {}, TemplateLabConfig(max_candidates=50, seed=3))
    dedup_keys = [row["dedup_key"] for row in result["candidates"]]
    assert len(dedup_keys) == len(set(dedup_keys))
    assert result["summary"]["dedup_skipped_count"] >= 0


def test_mutation_preserves_valid_placeholder_rendering():
    seeds = load_seed_templates(SEED_POOL)
    rng = __import__("random").Random(42)
    seed = seeds[0]
    mutation = mutate_template(seed, rng, generation_mode="mutation")
    candidate = render_template_candidate(seed, mutation, generation_mode="mutation", scorecard={}, sequence=1)
    assert candidate is not None
    assert "FIELD" not in candidate.expression
    assert "LOOKBACK" not in candidate.expression
    assert candidate.expression.count("(") == candidate.expression.count(")")
    assert candidate.lookback_values


def test_cli_dry_run_writes_no_files(tmp_path):
    out_candidates = tmp_path / "candidates.jsonl"
    report = tmp_path / "report.md"
    result = template_lab_cli.build_outputs(
        seed_pool=SEED_POOL,
        scorecard=tmp_path / "missing_scorecard.jsonl",
        out_candidates=out_candidates,
        summary_out=report,
        max_candidates=12,
        seed=42,
        dry_run=True,
    )
    assert result["summary"]["candidates_generated"] == 12
    assert not out_candidates.exists()
    assert not report.exists()


def test_cli_real_run_writes_temp_sidecar_files(tmp_path):
    out_candidates = tmp_path / "candidates.jsonl"
    report = tmp_path / "report.md"
    template_lab_cli.build_outputs(
        seed_pool=SEED_POOL,
        scorecard=tmp_path / "missing_scorecard.jsonl",
        out_candidates=out_candidates,
        summary_out=report,
        max_candidates=10,
        seed=42,
    )
    rows = _read_jsonl(out_candidates)
    assert len(rows) == 10
    assert "WorldQuant API" in report.read_text(encoding="utf-8")


def test_scorecard_loader_indexes_template_id(tmp_path):
    path = tmp_path / "scorecard.jsonl"
    _write_jsonl(path, [{"template_id": "tpl_a", "template_signature": "sig_a", "template_score": 75}])
    loaded = load_template_scorecard(path)
    assert loaded["tpl_a"]["template_score"] == 75
    assert loaded["sig_a"]["template_score"] == 75


def test_no_worldquant_api_gui_templategenerator_ollama_openai_imports():
    sources = [
        inspect.getsource(template_lab),
        Path(template_lab_cli.__file__).read_text(encoding="utf-8"),
    ]
    for source in sources:
        import_lines = [line for line in source.splitlines() if line.startswith("import ") or line.startswith("from ")]
        imports = "\n".join(import_lines).lower()
        assert "templategenerator" not in imports
        assert "template_generator" not in imports
        assert "ollama" not in imports
        assert "openai" not in imports
        assert "gui" not in imports
        assert "requests" not in imports
        assert "sqlite3" not in imports
        assert "api.worldquantbrain.com" not in source


def test_no_submit_alpha_endpoint_string():
    sources = [
        inspect.getsource(template_lab),
        Path(template_lab_cli.__file__).read_text(encoding="utf-8"),
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    for source in sources:
        for token in forbidden:
            assert token not in source
