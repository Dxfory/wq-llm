"""Split the Step 17 simulate-only queue into small manual chunks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "queue": ROOT / "generation_two" / "memory" / "batch_simulation_queue.jsonl",
    "out_dir": ROOT / "generation_two" / "memory" / "batch_simulation_chunks",
    "summary_out": ROOT / "generation_two" / "reports" / "batch_simulation_queue_summary.md",
}

CHUNK_PREFIX = "batch_simulation_queue_chunk_"


def safe_read_jsonl(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    status = {"path": str(path), "status": "unknown", "record_count": 0, "malformed_lines": 0, "skipped_lines": 0}
    if not path.exists():
        status["status"] = "missing"
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    records: List[Dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            continue
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def split_batch_simulation_queue(
    *,
    queue_path: str | Path,
    out_dir: str | Path,
    chunk_size: int = 5,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records, queue_status = safe_read_jsonl(queue_path)
    safe_chunk_size = max(1, int(chunk_size or 5))
    chunks = [records[index : index + safe_chunk_size] for index in range(0, len(records), safe_chunk_size)]
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for stale in out_path.glob(f"{CHUNK_PREFIX}*.jsonl"):
        stale.unlink()

    chunk_summaries: List[Dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        path = out_path / f"{CHUNK_PREFIX}{index:04d}.jsonl"
        write_jsonl(path, chunk)
        chunk_summaries.append(
            {
                "chunk_index": index,
                "path": str(path),
                "row_count": len(chunk),
                "first_queue_id": chunk[0].get("queue_id") if chunk else "",
                "last_queue_id": chunk[-1].get("queue_id") if chunk else "",
            }
        )

    summary = {
        "generated_at": generated_at(seed),
        "queue_path": str(queue_path),
        "out_dir": str(out_path),
        "chunk_size": safe_chunk_size,
        "queue_count": len(records),
        "chunk_count": len(chunk_summaries),
        "chunks": chunk_summaries,
        "input_file_status": {"queue": queue_status},
        "auto_submit_allowed": False,
        "submitted_alpha": False,
        "warning": "Splitter writes sidecar chunk JSONL files only; no WorldQuant API, Submit Alpha, simulation execution, database, or runtime generation action was performed.",
    }
    return chunk_summaries, summary


def render_markdown_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Batch Simulation Queue Chunk Index",
        "",
        "## Counts",
        "",
        f"- queue_count: {summary.get('queue_count', 0)}",
        f"- chunk_count: {summary.get('chunk_count', 0)}",
        f"- chunk_size: {summary.get('chunk_size', 0)}",
        "",
        "## Safety",
        "",
        "- queue_mode: simulate_only",
        "- auto_submit_allowed: false",
        "- Submit Alpha: disabled",
        "- WorldQuant API calls: none",
        "- database writes: none",
        "",
        "## Chunks",
        "",
    ]
    chunks = summary.get("chunks") if isinstance(summary.get("chunks"), list) else []
    if not chunks:
        lines.append("- None.")
    for chunk in chunks:
        lines.append(
            f"- {chunk.get('chunk_index')}: {chunk.get('path')} "
            f"({chunk.get('row_count')} rows, {chunk.get('first_queue_id')} to {chunk.get('last_queue_id')})"
        )
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, out_path)
    except PermissionError:
        out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Split Step 17 simulate-only batch queue into JSONL chunks.")
    parser.add_argument("--queue", default=str(DEFAULTS["queue"]))
    parser.add_argument("--out-dir", default=str(DEFAULTS["out_dir"]))
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    _, summary = split_batch_simulation_queue(
        queue_path=args.queue,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    write_text(args.summary_out, render_markdown_summary(summary))
    print(f"Batch simulation queue chunks written under: {args.out_dir}")
    print(f"Batch simulation queue chunk summary written: {args.summary_out}")
    print(f"Queue count: {summary['queue_count']}")
    print(f"Chunk count: {summary['chunk_count']}")
    print("WorldQuant API calls: none")
    print("Auto submit allowed: false")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
