import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from run_template_lab_full_system_dry_run import run_template_lab_full_system_dry_run  # noqa: E402


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def test_full_system_dry_run_uses_only_local_safe_steps_and_writes_report(tmp_path):
    runtime = _write_json(
        tmp_path / "runtime.json",
        {
            "schema_version": "p11_v1",
            "mode": "development_no_simulation",
            "allow_worldquant_api": False,
            "allow_simulation_submit": False,
            "allow_simulation_poll": False,
            "allow_submit_alpha": False,
            "requires_explicit_live_unlock": True,
        },
    )
    registry = _write_json(tmp_path / "registry.json", {"latest_batch_id": "next_batch_0010", "batches": []})
    state_out = tmp_path / "state.json"
    report_out = tmp_path / "report.md"
    calls: list[list[str]] = []

    def fake_runner(command, *, cwd):
        calls.append(list(command))
        joined = " ".join(command)
        assert "--execute-submit" not in joined
        assert "--execute-poll" not in joined
        assert "--execute-llm" not in joined
        assert "SubmitAlpha" not in joined
        return {"returncode": 0, "stdout": "ok", "stderr": ""}

    result = run_template_lab_full_system_dry_run(
        runtime_mode_path=runtime,
        manual_response_file=tmp_path / "missing_manual_response.json",
        registry_path=registry,
        out_state=state_out,
        out_report=report_out,
        runner=fake_runner,
    )

    assert result["dry_run_completed"] is True
    assert result["runtime_safety"]["mode"] == "development_no_simulation"
    assert result["live_api_called"] is False
    assert result["simulation_submit_poll_called"] is False
    assert result["submit_alpha_called"] is False
    assert result["database_modified"] is False
    assert state_out.exists()
    assert report_out.exists()
    assert "Template Lab Full-System Dry-Run Report" in report_out.read_text(encoding="utf-8")
    assert any("audit_template_lab_result_provenance.py" in " ".join(command) for command in calls)
    assert any("run_template_lab_llm_brain.py" in " ".join(command) and "--export-prompt" in command for command in calls)


def test_manual_response_validation_step_is_optional_and_local(tmp_path):
    runtime = _write_json(tmp_path / "runtime.json", {"mode": "development_no_simulation"})
    manual_response = _write_json(tmp_path / "manual.json", {"metadata": {"source": "test"}})
    commands: list[str] = []

    def fake_runner(command, *, cwd):
        commands.append(" ".join(command))
        return {"returncode": 0, "stdout": "", "stderr": ""}

    result = run_template_lab_full_system_dry_run(
        runtime_mode_path=runtime,
        manual_response_file=manual_response,
        registry_path=tmp_path / "missing_registry.json",
        out_state=tmp_path / "state.json",
        out_report=tmp_path / "report.md",
        runner=fake_runner,
    )

    assert result["dry_run_completed"] is True
    assert any("--llm-response-file" in command for command in commands)
    assert not any("--execute-llm" in command for command in commands)


def test_full_system_dry_run_records_failed_step_without_live_calls(tmp_path):
    runtime = _write_json(tmp_path / "runtime.json", {"mode": "development_no_simulation"})

    def fake_runner(command, *, cwd):
        if "build_template_lab_dashboard.py" in " ".join(command):
            return {"returncode": 1, "stdout": "", "stderr": "dashboard failed"}
        return {"returncode": 0, "stdout": "ok", "stderr": ""}

    result = run_template_lab_full_system_dry_run(
        runtime_mode_path=runtime,
        manual_response_file=tmp_path / "missing.json",
        registry_path=tmp_path / "registry.json",
        out_state=tmp_path / "state.json",
        out_report=tmp_path / "report.md",
        runner=fake_runner,
    )

    assert result["dry_run_completed"] is False
    assert any(step["status"] == "failed" for step in result["steps"])
    assert result["live_api_called"] is False
    assert result["submit_alpha_called"] is False


def test_report_contains_safety_and_next_phase(tmp_path):
    runtime = _write_json(tmp_path / "runtime.json", {"mode": "development_no_simulation"})

    def fake_runner(command, *, cwd):
        return {"returncode": 0, "stdout": "", "stderr": ""}

    result = run_template_lab_full_system_dry_run(
        runtime_mode_path=runtime,
        manual_response_file=tmp_path / "missing.json",
        registry_path=tmp_path / "missing_registry.json",
        out_state=tmp_path / "state.json",
        out_report=tmp_path / "report.md",
        runner=fake_runner,
    )
    report = Path(result["report_path"]).read_text(encoding="utf-8")

    assert "runtime mode: development_no_simulation" in report
    assert "simulation submit/poll called: False" in report
    assert "Unified Research State Report v1" in report
