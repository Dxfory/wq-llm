"""Continuous, resumable mining loop over BRAIN multi-simulations."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

from .brain_api import BrainClient, BrainError, ConcurrencyLimitError, SimulationOutcome, daily_limit_remaining
from .config import MinerConfig, simulation_payload
from .fastexpr import canonical_hash
from .pipeline import Pipeline
from .report import build_report, render_markdown
from .scheduler import ThompsonScheduler, arm_key
from .store import ExperimentStore
from .stress import yearly_summary

logger = logging.getLogger(__name__)

RETRYABLE_MARKERS = ("timed out", "timeout", "http 5", "network", "connection", "failed after", "without an alpha id", "daily simulation limit")
EASTERN = ZoneInfo("America/New_York")


def eastern_day_start(now: float) -> datetime:
    return datetime.fromtimestamp(now, EASTERN).replace(hour=0, minute=0, second=0, microsecond=0)


def is_retryable(message: str | None) -> bool:
    text = (message or "").lower()
    return any(marker in text for marker in RETRYABLE_MARKERS)


@dataclass
class RunStats:
    launched: int = 0
    completed: int = 0
    errors: int = 0
    submit_checked: int = 0
    submittable: list[str] = field(default_factory=list)
    concurrency_backoffs: int = 0


class MiningRunner:
    def __init__(
        self,
        client: BrainClient,
        store: ExperimentStore,
        pipeline: Pipeline,
        config: MinerConfig,
        *,
        scheduler: ThompsonScheduler | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        tag_submittable: bool = False,
        combo_every: int = 100,
        researcher: Any | None = None,
        team: Any | None = None,
        name: str = "miner",
        llm_workers: int = 1,
        evolve_every: int = 150,
        memo_every: int = 300,
    ):
        self.client = client
        self.store = store
        self.pipeline = pipeline
        self.config = config
        self.scheduler = scheduler or ThompsonScheduler(store)
        self.clock = clock
        self.sleep = sleep
        self.tag_submittable = tag_submittable
        self.combo_every = combo_every
        self.name = name
        self.researcher = researcher if researcher is not None and getattr(researcher, "enabled", False) else None
        self.team = team if team is not None and getattr(team, "enabled", False) else None
        self.evolve_every = evolve_every
        self.memo_every = memo_every
        self.stats = RunStats()
        self.stop_event = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=config.max_concurrent + 2, thread_name_prefix=f"{name}-sim")
        uses_llm = self.researcher is not None or self.team is not None
        self._llm_executor = ThreadPoolExecutor(max_workers=max(1, llm_workers), thread_name_prefix=f"{name}-llm") if uses_llm else None
        self._llm_pending: set[Future] = set()
        self._llm_lock = threading.Lock()
        self._last_evolve_at = 0
        self._last_memo_at = 0
        self._last_research_at = 0.0
        self._active: dict[Future, list[int]] = {}
        self._check_future: Future | None = None
        self._corr_queue: deque[dict[str, Any]] = deque()
        self._corr_lock = threading.Lock()
        self._backoff_until = 0.0
        self._slots = config.max_concurrent
        self._last_report = 0.0
        self._last_combo_at = 0
        self._last_seed_check = 0.0
        self._day: Any = None
        self._launched_today = 0
        self._paused_until = float(store.kv_get("paused_until", 0) or 0)

    def stop(self) -> None:
        self.stop_event.set()

    def _submit_llm(self, label: str, fn: Callable[..., Any], *args: Any) -> None:
        if self._llm_executor is None or self.stop_event.is_set():
            return

        def task() -> None:
            try:
                result = fn(*args)
                if result:
                    logger.info("[%s] LLM %s -> %s", self.name, label, result if isinstance(result, int) else "done")
            except Exception:
                logger.exception("[%s] LLM %s failed", self.name, label)

        fut = self._llm_executor.submit(task)
        with self._llm_lock:
            self._llm_pending.add(fut)
            self._llm_pending = {f for f in self._llm_pending if not f.done()}

    def llm_backlog(self) -> int:
        with self._llm_lock:
            return sum(1 for f in self._llm_pending if not f.done())

    def _resume_running(self) -> None:
        by_url: dict[str, list[dict[str, Any]]] = defaultdict(list)
        orphans = []
        for row in self.store.running():
            if row.get("sim_url"):
                by_url[row["sim_url"]].append(row)
            else:
                orphans.append(row)
        for row in orphans:
            self.store.record_error(int(row["id"]), "interrupted before simulation started", retryable=True)
        for url, rows in by_url.items():
            rows.sort(key=lambda r: int(r["id"]))
            fut = self._executor.submit(self._wait_and_record, url, rows)
            self._active[fut] = [int(r["id"]) for r in rows]
        if by_url:
            logger.info("resumed polling %d in-flight simulations", len(by_url))

    def _next_batch(self) -> list[dict[str, Any]]:
        pending = self.store.query(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY dataset_id, stage, family "
            "ORDER BY priority DESC, id ASC) AS arm_rank FROM experiments WHERE status = 'pending') "
            "WHERE arm_rank <= 20 ORDER BY priority DESC, id ASC"
        )
        if not pending:
            return []
        first = pending[0]
        key = (first.get("region"), first.get("universe"), first.get("delay"))
        same = [r for r in pending if (r.get("region"), r.get("universe"), r.get("delay")) == key]
        return self.scheduler.select(same, self.config.batch_size)

    def _launch(self, rows: Sequence[dict[str, Any]]) -> bool:
        payloads = [simulation_payload(r["expr"], r["settings"]) for r in rows]
        ids = [int(r["id"]) for r in rows]
        try:
            url = self.client.start_simulations(payloads)
        except ConcurrencyLimitError:
            self.stats.concurrency_backoffs += 1
            self._slots = max(1, len(self._active))
            self._backoff_until = self.clock() + 30.0
            logger.info("concurrency limit reached with %d active; backing off", len(self._active))
            return False
        except BrainError as exc:
            if exc.status == 400 and len(rows) > 1:
                logger.warning("multi-simulation rejected (%s); retrying individually", exc.body[:200])
                for row in rows:
                    self._launch([row])
                return True
            for exp_id in ids:
                self.store.record_error(exp_id, f"{exc} {exc.body}".strip(), retryable=is_retryable(str(exc)))
            self.stats.errors += len(ids)
            return True
        self.store.mark_running(ids, url)
        self.stats.launched += len(ids)
        self._launched_today += len(ids)
        fut = self._executor.submit(self._wait_and_record, url, list(rows))
        self._active[fut] = ids
        return True

    def _match(self, rows: Sequence[dict[str, Any]], outcomes: Sequence[SimulationOutcome]) -> list[tuple[dict[str, Any], SimulationOutcome]]:
        if len(outcomes) == len(rows):
            return list(zip(rows, outcomes))
        if len(outcomes) == 1:
            return [(row, outcomes[0]) for row in rows]
        by_hash = {canonical_hash(r["expr"]): r for r in rows}
        pairs = []
        for outcome in outcomes:
            if outcome.expr:
                try:
                    row = by_hash.pop(canonical_hash(outcome.expr), None)
                except Exception:
                    row = None
                if row is not None:
                    pairs.append((row, outcome))
        for row in by_hash.values():
            pairs.append((row, SimulationOutcome(status="ERROR", message="no matching child simulation")))
        return pairs

    def _wait_and_record(self, url: str, rows: Sequence[dict[str, Any]]) -> None:
        try:
            outcomes = self.client.wait_simulation(url, timeout=self.config.sim_timeout)
        except BrainError as exc:
            for row in rows:
                self.store.record_error(int(row["id"]), str(exc), retryable=True)
            self.stats.errors += len(rows)
            return
        for row, outcome in self._match(rows, outcomes):
            self._record_outcome(row, outcome)

    def _record_outcome(self, row: dict[str, Any], outcome: SimulationOutcome) -> None:
        exp_id = int(row["id"])
        remaining = daily_limit_remaining(outcome.message)
        if remaining is not None and remaining <= self.config.daily_limit_reserve:
            self.pause_until_next_day(f"BRAIN reports {remaining} simulations left today")
        if not outcome.ok:
            message = outcome.message or outcome.status
            self.store.record_error(exp_id, message, retryable=is_retryable(message))
            self.store.arm_update(arm_key(row), 0.0)
            self.stats.errors += 1
            return
        try:
            alpha = self.client.get_alpha(str(outcome.alpha_id))
        except BrainError as exc:
            self.store.record_error(exp_id, f"alpha fetch failed: {exc}", retryable=True)
            self.stats.errors += 1
            return
        is_data = alpha.get("is") or {}
        updated = self.store.record_result(
            exp_id,
            alpha_id=str(outcome.alpha_id),
            is_stats=is_data,
            checks=list(is_data.get("checks") or []),
            train=alpha.get("train"),
            test=alpha.get("test"),
        )
        self.stats.completed += 1
        self.store.arm_update(arm_key(updated), self.pipeline.reward(updated))
        try:
            added = self.pipeline.on_result(updated)
        except Exception:
            logger.exception("follow-up generation failed for experiment %d", exp_id)
            added = 0
        if self.pipeline.wants_corr_probe(updated):
            self.pipeline.mark_corr_probe(updated)
            with self._corr_lock:
                self._corr_queue.append(updated)
        self._maybe_rescue(updated)
        logger.info(
            "done #%d %s S=%.2f F=%.2f TO=%.3f pass=%s +%d | %s",
            exp_id,
            outcome.alpha_id,
            updated.get("sharpe") or 0.0,
            updated.get("fitness") or 0.0,
            updated.get("turnover") or 0.0,
            bool(updated.get("is_pass")),
            added,
            updated.get("expr"),
        )

    def _enrich_for_rescue(self, row: dict[str, Any]) -> dict[str, Any]:
        """Attach yearly stats and self-correlation peers so the rescue agent sees why it failed."""
        enriched = dict(row)
        meta = dict(row.get("meta") or {})
        alpha_id = row.get("alpha_id")
        if alpha_id:
            try:
                meta["yearly"] = [
                    {k: y.get(k) for k in ("year", "sharpe", "returns", "turnover", "fitness", "stage")}
                    for y in self.client.yearly_stats(str(alpha_id))
                ]
            except BrainError as exc:
                logger.debug("yearly stats unavailable for %s: %s", alpha_id, exc)
            checks = {c.get("name"): c for c in row.get("submit_checks") or []}
            if (checks.get("SELF_CORRELATION") or {}).get("result") == "FAIL":
                try:
                    meta["self_corr_peers"] = [
                        {k: p.get(k) for k in ("id", "name", "correlation", "sharpe", "fitness", "turnover")}
                        for p in self.client.self_correlations(str(alpha_id))
                    ]
                except BrainError as exc:
                    logger.debug("self-correlation peers unavailable for %s: %s", alpha_id, exc)
        enriched["meta"] = meta
        return enriched

    def _maybe_rescue(self, row: dict[str, Any]) -> None:
        try:
            if self.team is not None:
                if self.team.wants_rescue(row):
                    self._submit_llm(f"rescue #{row['id']}", lambda r=row: self.team.rescue(self._enrich_for_rescue(r)))
            elif self.researcher is not None and self.researcher.wants_repair(row):
                self._submit_llm(f"repair #{row['id']}", self.researcher.repair, row)
        except Exception:
            logger.exception("[%s] rescue scheduling failed for experiment %s", self.name, row.get("id"))

    def _pending_llm_candidates(self) -> int:
        rows = self.store.query(
            "SELECT COUNT(*) AS n FROM experiments WHERE status = 'pending' AND origin IN ('llm', 'llm_evolve', 'llm_rescue', 'library')"
        )
        return int(rows[0]["n"]) if rows else 0

    def _next_research_target(self) -> str | None:
        catalog = self.pipeline.catalog
        if catalog is None:
            return None
        for ds in catalog.ranked_datasets():
            if not self.store.kv_get(f"agent_research:{ds.dataset_id}") and not self.store.kv_get(f"research_started:{ds.dataset_id}"):
                return ds.dataset_id
        return None

    def _collect_finished(self) -> None:
        finished = [f for f in self._active if f.done()]
        for fut in finished:
            self._active.pop(fut, None)
            exc = fut.exception()
            if exc:
                logger.error("simulation worker crashed: %r", exc)
        if self._check_future is not None and self._check_future.done():
            exc = self._check_future.exception()
            if exc:
                logger.error("submission check failed: %r", exc)
            self._check_future = None
        if finished and self.clock() >= self._backoff_until and self._slots < self.config.max_concurrent:
            self._slots += 1

    def _run_submit_check(self, row: dict[str, Any]) -> None:
        alpha_id = str(row["alpha_id"])
        try:
            checks = self.client.check_alpha(alpha_id, timeout=self.config.check_timeout)
        except BrainError as exc:
            logger.warning("submission check for %s failed: %s", alpha_id, exc)
            self.store.kv_set(f"check_failed:{alpha_id}", str(exc))
            self.store.record_submit_check(int(row["id"]), [{"name": "CHECK_UNAVAILABLE", "result": "ERROR"}])
            return
        updated = self.store.record_submit_check(int(row["id"]), checks)
        self.stats.submit_checked += 1
        skipped = self.pipeline.apply_correlation(updated)
        if skipped:
            logger.info("fields %s are crowded (prod_corr=%s); skipped %d pending candidates", updated.get("fields"), updated.get("prod_corr"), skipped)
        if not updated.get("submittable"):
            self._maybe_rescue(updated)
        if updated.get("submittable"):
            self.stats.submittable.append(alpha_id)
            self._record_yearly_stress(updated)
            twins = self.store.skip_submission_family(updated)
            if twins:
                logger.info("skipped %d pending copies of submittable %s", twins, alpha_id)
            logger.warning(
                "SUBMITTABLE alpha %s S=%.2f F=%.2f self_corr=%s prod_corr=%s | %s",
                alpha_id,
                updated.get("sharpe") or 0.0,
                updated.get("fitness") or 0.0,
                updated.get("self_corr"),
                updated.get("prod_corr"),
                updated.get("expr"),
            )
            if self.tag_submittable:
                try:
                    self.client.set_alpha_properties(alpha_id, tags=["brain_miner", "submittable"])
                except BrainError as exc:
                    logger.warning("tagging %s failed: %s", alpha_id, exc)
        else:
            logger.info(
                "checked %s: not submittable (self_corr=%s prod_corr=%s)",
                alpha_id,
                updated.get("self_corr"),
                updated.get("prod_corr"),
            )

    def _record_yearly_stress(self, row: dict[str, Any]) -> None:
        alpha_id = row.get("alpha_id")
        if not alpha_id:
            return
        try:
            yearly = self.client.yearly_stats(str(alpha_id))
        except BrainError as exc:
            logger.info("yearly stats unavailable for %s: %s", alpha_id, exc)
            return
        summary = yearly_summary(yearly)
        if not summary:
            return
        compact = [
            {
                "year": item.get("year"),
                "sharpe": item.get("sharpe"),
                "returns": item.get("returns"),
                "drawdown": item.get("drawdown"),
                "turnover": item.get("turnover"),
                "fitness": item.get("fitness"),
            }
            for item in yearly
            if isinstance(item, dict)
        ]
        try:
            self.store.merge_meta(int(row["id"]), {"yearly": compact, "stress": summary})
        except Exception:
            logger.exception("could not store yearly stress for %s", alpha_id)

    def _maybe_submit_check(self) -> None:
        if self._check_future is not None:
            return
        rows = [r for r in self.store.needs_submit_check(50) if not self.pipeline.is_crowded(r)][:1]
        if not rows:
            with self._corr_lock:
                while self._corr_queue and not rows:
                    candidate = self._corr_queue.popleft()
                    if not self.pipeline.is_crowded(candidate):
                        rows = [candidate]
        if rows:
            self._check_future = self._executor.submit(self._run_submit_check, rows[0])

    def _research_dataset(self, dataset_id: str) -> None:
        if self.researcher is None or self._llm_executor is None:
            return

        def task() -> int:
            self.pipeline.ensure_dataset_fields(dataset_id)
            self.researcher.annotations(dataset_id)
            probes = self.researcher.normalized_probes(dataset_id)
            added = self.pipeline.enqueue(probes, base_settings=self.pipeline.base_settings(), dataset_id=dataset_id) if probes else 0
            if self.team is not None:
                added += self.team.research_dataset(dataset_id)
            else:
                added += self.researcher.propose_templates(dataset_id)
            return added

        self._submit_llm(f"research {dataset_id}", task)

    def _maybe_run_agents(self) -> None:
        if self.team is None or self.llm_backlog() > 4:
            return
        now = self.clock()
        if now - self._last_research_at >= 600.0 and self._pending_llm_candidates() < 150:
            self._last_research_at = now
            target = self._next_research_target()
            if target:
                self.store.kv_set(f"research_started:{target}", now)
                self._research_dataset(target)
        if self.stats.completed - self._last_evolve_at >= self.evolve_every:
            self._last_evolve_at = self.stats.completed
            self._submit_llm("evolve", self.team.evolve)
        if self.stats.completed - self._last_memo_at >= self.memo_every:
            self._last_memo_at = self.stats.completed
            self._submit_llm("memo", self.team.update_memo)

    def _refresh_day(self, now: float) -> None:
        start = eastern_day_start(now)
        if self._day != start.date():
            self._day = start.date()
            since = start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            rows = self.store.query("SELECT COUNT(*) AS n FROM experiments WHERE started_at >= ?", (since,))
            self._launched_today = int(rows[0]["n"]) if rows else 0

    def pause_until_next_day(self, reason: str) -> None:
        resume = (eastern_day_start(self.clock()) + timedelta(days=1, minutes=5)).timestamp()
        if resume > self._paused_until:
            self._paused_until = resume
            self.store.kv_set("paused_until", resume)
            logger.warning("daily simulation budget: %s; pausing until %s", reason, datetime.fromtimestamp(resume, EASTERN).isoformat())

    def _budget_remaining(self, now: float) -> int:
        if now < self._paused_until:
            return 0
        self._refresh_day(now)
        remaining = self.config.daily_sim_budget - self._launched_today
        if remaining <= 0:
            self.pause_until_next_day(f"{self._launched_today} simulations launched today (budget {self.config.daily_sim_budget})")
            return 0
        return remaining

    def _pending_probes(self) -> tuple[int, int]:
        rows = self.store.query(
            "SELECT COUNT(*) AS n, COUNT(DISTINCT dataset_id) AS d FROM experiments "
            "WHERE status = 'pending' AND origin IN ('probe', 'library')"
        )
        return (int(rows[0]["n"]), int(rows[0]["d"])) if rows else (0, 0)

    def write_report(self) -> Path:
        report = build_report(self.store)
        path = Path(self.config.data_dir) / "report.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(report), encoding="utf-8")
        return path

    def run(
        self,
        *,
        max_simulations: int | None = None,
        max_hours: float | None = None,
        auto_seed: bool = True,
        seed_categories: Sequence[str] | None = None,
        idle_exit: bool = True,
        drain_seconds: float = 120.0,
    ) -> RunStats:
        started = self.clock()
        stop_deadline: float | None = None
        deadline = started + max_hours * 3600.0 if max_hours else None
        rescored = self.store.rescore()
        if rescored:
            logger.info("rescored pass flags for %d experiments", rescored)
        pruned = self.pipeline.reapply_correlations()
        if pruned:
            logger.info("skipped %d pending candidates of crowded fields", pruned)
        combos = self.pipeline.enqueue_combos()
        if combos:
            logger.info("enqueued %d combination candidates", combos)
        self._resume_running()
        if self.researcher is not None:
            marker = "agent_research" if self.team is not None else "llm_hypotheses"
            for dataset_id in self.store.kv_get("seeded_datasets", []) or []:
                if not self.store.kv_get(f"{marker}:{dataset_id}"):
                    self._research_dataset(dataset_id)
        try:
            while True:
                self._collect_finished()
                now = self.clock()
                if self.stop_event.is_set():
                    if stop_deadline is None:
                        stop_deadline = now + drain_seconds
                        logger.warning("stopping: draining %d in-flight batches for up to %.0fs", len(self._active), drain_seconds)
                    if not self._active or now >= stop_deadline:
                        break
                    self.sleep(1.0)
                    continue
                out_of_budget = (max_simulations is not None and self.stats.launched >= max_simulations) or (
                    deadline is not None and now >= deadline
                )
                if out_of_budget and not self._active:
                    break
                if auto_seed and not out_of_budget and now - self._last_seed_check >= 60.0:
                    self._last_seed_check = now
                    probes, active = self._pending_probes()
                    if probes < self.config.auto_seed_min_pending or active < self.config.min_active_datasets:
                        seeded = self.pipeline.auto_seed(categories=seed_categories)
                        if seeded:
                            self._research_dataset(seeded)
                if not out_of_budget and len(self._active) < self._slots and now >= self._backoff_until and now >= self._paused_until:
                    batch = self._next_batch()
                    if max_simulations is not None:
                        batch = batch[: max(0, max_simulations - self.stats.launched)]
                    if batch:
                        batch = batch[: self._budget_remaining(now)]
                    if batch:
                        self._launch(batch)
                        continue
                    counts = self.store.counts_by_status()
                    if auto_seed and not counts.get("pending", 0):
                        seeded = self.pipeline.auto_seed(categories=seed_categories)
                        if seeded:
                            self._research_dataset(seeded)
                            continue
                    if idle_exit and not self._active and not counts.get("pending", 0) and self._check_future is None:
                        if not [r for r in self.store.needs_submit_check(50) if not self.pipeline.is_crowded(r)] and not self._corr_queue:
                            logger.info("nothing left to simulate")
                            break
                self._maybe_submit_check()
                self._maybe_run_agents()
                if self.stats.completed - self._last_combo_at >= self.combo_every:
                    self._last_combo_at = self.stats.completed
                    added = self.pipeline.enqueue_combos()
                    if added:
                        logger.info("enqueued %d combination candidates", added)
                if now - self._last_report >= self.config.report_every_seconds:
                    self._last_report = now
                    self.write_report()
                self.sleep(1.0)
        finally:
            self.write_report()
        return self.stats

    def shutdown(self, wait: bool = False) -> None:
        self.stop_event.set()
        self._executor.shutdown(wait=wait, cancel_futures=not wait)
        if self._llm_executor is not None:
            self._llm_executor.shutdown(wait=wait, cancel_futures=not wait)
