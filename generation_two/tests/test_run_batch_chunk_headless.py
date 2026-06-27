from __future__ import annotations

import json
from pathlib import Path

from generation_two.scripts import run_batch_chunk_headless as runner


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_headless_batch_defaults_to_dry_run_without_execute(tmp_path, capsys):
    chunk_dir = tmp_path / "chunks"
    results_dir = tmp_path / "results"
    _write_jsonl(
        chunk_dir / "batch_simulation_queue_chunk_0001.jsonl",
        [
            {
                "queue_id": "batch_simulation_queue_0001",
                "candidate_id": "cand_1",
                "expression": "rank(close)",
                "auto_submit_allowed": False,
            }
        ],
    )

    exit_code = runner.main(
        [
            "0001",
            "--chunk-dir",
            str(chunk_dir),
            "--results-dir",
            str(results_dir),
            "--max-items",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "defaulting to --dry-run" in captured.out
    rows = [
        json.loads(line)
        for line in (results_dir / "batch_simulation_results_chunk_0001.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows[0]["simulation_status"] == "dry_run_planned"
    assert rows[0]["submitted_alpha"] is False
