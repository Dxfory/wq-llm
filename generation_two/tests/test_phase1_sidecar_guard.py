import json
import subprocess
import sys
from pathlib import Path

from generation_two.tools.phase1_sidecar_guard import (
    evaluate_changed_paths,
    evaluate_command,
    evaluate_stage_manifest,
)


def test_changed_path_guard_allows_phase1_sidecar_files():
    report = evaluate_changed_paths(
        [
            "generation_two/tools/phase1_sidecar_guard.py",
            "generation_two/reports/semantic_alpha_validation_summary.md",
            "docs/superpowers/plans/phase1_sidecar.md",
        ]
    )

    assert report["status"] == "pass"
    assert report["blocked_paths"] == []
    assert "generation_two/tools/phase1_sidecar_guard.py" in report["allowed_paths"]


def test_changed_path_guard_blocks_protected_runtime_and_database_files():
    report = evaluate_changed_paths(
        [
            "generation_two/gui/app.py",
            "generation_two/storage/backtest_storage.py",
            "generation_two/core/template_validator.py",
            "generation_two_backtests.db",
        ]
    )

    assert report["status"] == "blocked"
    blocked = {item["path"]: item["reason"] for item in report["blocked_paths"]}
    assert blocked["generation_two/gui/app.py"] == "protected_runtime_path"
    assert blocked["generation_two/storage/backtest_storage.py"] == "protected_runtime_path"
    assert blocked["generation_two/core/template_validator.py"] == "protected_runtime_path"
    assert blocked["generation_two_backtests.db"] == "database_file"


def test_command_guard_blocks_live_execution_and_external_access():
    blocked_commands = [
        "python generation_two/tools/run_controlled_simulation_queue.py --execute",
        "python generation_two/tools/submit_alpha.py --submit",
        "Invoke-RestMethod https://example.com",
        "python -c \"open('generation_two_backtests.db').read()\"",
        "type credential.txt",
    ]

    for command in blocked_commands:
        report = evaluate_command(command)
        assert report["status"] == "blocked", command
        assert report["blocked_reasons"], command


def test_stage_manifest_requires_sidecar_only_and_no_api_or_db_writes():
    manifest = {
        "stage": "unsafe_stage",
        "sidecar_only": False,
        "allow_api_calls": True,
        "allow_db_writes": True,
        "touches_runtime_generation": True,
        "planned_paths": ["generation_two/tools/phase1_sidecar_guard.py"],
        "commands": ["python -m pytest generation_two/tests/test_phase1_sidecar_guard.py -q"],
    }

    report = evaluate_stage_manifest(manifest)

    assert report["status"] == "blocked"
    assert "sidecar_only_required" in report["blocked_reasons"]
    assert "api_calls_must_be_disabled" in report["blocked_reasons"]
    assert "db_writes_must_be_disabled" in report["blocked_reasons"]
    assert "runtime_generation_changes_disallowed" in report["blocked_reasons"]


def test_guard_cli_writes_deterministic_report(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "guard_report.json"
    summary_path = tmp_path / "guard_summary.md"
    manifest_path.write_text(
        json.dumps(
            {
                "stage": "semantic_validator",
                "sidecar_only": True,
                "allow_api_calls": False,
                "allow_db_writes": False,
                "touches_runtime_generation": False,
                "planned_paths": [
                    "generation_two/core/semantic_alpha_validator.py",
                    "generation_two/tests/test_semantic_alpha_validator.py",
                ],
                "commands": [
                    "python -m pytest generation_two/tests/test_semantic_alpha_validator.py -q"
                ],
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/phase1_sidecar_guard.py",
            "--manifest",
            str(manifest_path),
            "--out",
            str(report_path),
            "--summary-out",
            str(summary_path),
            "--seed",
            "7",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "status=pass" in completed.stdout
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = summary_path.read_text(encoding="utf-8")
    assert report["status"] == "pass"
    assert report["generated_at"] == "1970-01-01T00:00:07Z"
    assert "# Phase 1 Sidecar Guard Report" in summary
    assert "semantic_validator" in summary
