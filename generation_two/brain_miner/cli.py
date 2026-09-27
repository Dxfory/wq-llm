"""Command line interface: python generation_two/scripts/brain_miner.py <command>."""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import signal
import sys
from pathlib import Path
from typing import Any, Sequence

from .brain_api import BrainClient
from .catalog import Catalog
from .config import MinerConfig, load_brain_login
from .pipeline import Pipeline
from .report import build_report, render_markdown
from .store import ExperimentStore

logger = logging.getLogger("brain_miner")


def _setup_logging(config: MinerConfig, verbose: bool) -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(config.log_dir / "miner.log", maxBytes=20_000_000, backupCount=5)
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def _client(config: MinerConfig) -> BrainClient:
    email, password = load_brain_login(config.secret_file)
    client = BrainClient(email, password)
    client.authenticate()
    return client


def _catalog(args: argparse.Namespace, config: MinerConfig, client: BrainClient | None) -> Catalog:
    return Catalog(client, config.catalog_dir, args.region, args.delay, args.universe)


def _settings_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {"region": args.region, "delay": args.delay, "universe": args.universe}
    for key in ("decay", "neutralization", "truncation"):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    return overrides


def cmd_login(args: argparse.Namespace, config: MinerConfig) -> int:
    client = _client(config)
    print(json.dumps({"user_id": client.user_id, "permissions": client.permissions}, indent=1))
    return 0


def cmd_catalog(args: argparse.Namespace, config: MinerConfig) -> int:
    catalog = _catalog(args, config, _client(config))
    catalog.datasets(refresh=args.refresh)
    ranked = catalog.ranked_datasets(categories=args.category or None, min_coverage=args.min_coverage)
    print(f"{'dataset':32s} {'score':>6s} {'value':>5s} {'cover':>5s} {'a/fld':>7s} {'fields':>6s} {'pyr':>4s} category")
    for s in ranked[: args.top]:
        print(f"{s.dataset_id:32s} {s.score:6.2f} {s.value_score:5.1f} {s.coverage:5.2f} {s.alpha_per_field:7.1f} {s.field_count:6d} {s.pyramid_multiplier:4.1f} {s.category}")
    return 0


def cmd_fields(args: argparse.Namespace, config: MinerConfig) -> int:
    catalog = _catalog(args, config, _client(config))
    fields = catalog.fields(args.dataset, refresh=args.refresh)
    usable = catalog.usable_fields(args.dataset)
    print(f"{args.dataset}: {len(fields)} fields, {len(usable)} usable")
    for f in usable[: args.top]:
        print(f"  {f['id']:48s} {f['type']:7s} cov={float(f.get('coverage') or 0):.2f} alphas={f.get('alphaCount')} | {(f.get('description') or '')[:80]}")
    return 0


THRESHOLD_FLAGS = {
    "expand_sharpe": "probe_expand_sharpe",
    "group_sharpe": "group_stage_sharpe",
    "refine_sharpe": "refine_stage_sharpe",
    "combo_sharpe": "combo_min_sharpe",
}


def _pipeline(args: argparse.Namespace, config: MinerConfig, client: BrainClient | None) -> tuple[ExperimentStore, Pipeline, Catalog]:
    store = ExperimentStore(config.db_path)
    catalog = _catalog(args, config, client)
    config.base_settings = config.base_settings.with_overrides(**_settings_overrides(args))
    for flag, attr in THRESHOLD_FLAGS.items():
        value = getattr(args, flag, None)
        if value is not None:
            setattr(config.thresholds, attr, value)
    return store, Pipeline(store, config, catalog=catalog), catalog


def cmd_library(args: argparse.Namespace, config: MinerConfig) -> int:
    store, pipeline, _ = _pipeline(args, config, None)
    datasets = args.datasets or [None]
    total = sum(pipeline.enqueue_library_for(d) for d in datasets)
    print(f"enqueued {total} hypothesis-library candidates")
    store.close()
    return 0


def cmd_replay(args: argparse.Namespace, config: MinerConfig) -> int:
    store, pipeline, _ = _pipeline(args, config, None)
    added = pipeline.replay(since_id=args.since_id)
    print(f"enqueued {added} follow-up candidates from finished experiments")
    store.close()
    return 0


def cmd_seed(args: argparse.Namespace, config: MinerConfig) -> int:
    client = _client(config)
    store, pipeline, _ = _pipeline(args, config, client)
    total = 0
    for dataset_id in args.datasets:
        total += pipeline.seed_dataset(dataset_id, max_fields=args.max_fields)
    print(f"enqueued {total} probe candidates; rejected by validator: {pipeline.rejected}")
    store.close()
    return 0


def _researcher(config: MinerConfig, store: ExperimentStore, pipeline: Pipeline, catalog: Catalog) -> Any | None:
    from .llm import LLMClient, LLMConfig

    llm = LLMClient(LLMConfig.from_env())
    if not llm.is_configured():
        return None
    from .llm_research import LLMResearcher

    region = config.base_settings.region
    return LLMResearcher(llm, store, pipeline, catalog, cache_dir=Path(config.data_dir) / "llm" / region)


def cmd_run(args: argparse.Namespace, config: MinerConfig) -> int:
    from .runner import MiningRunner

    if args.concurrency:
        config.max_concurrent = args.concurrency
    if args.batch_size:
        config.batch_size = max(1, min(10, args.batch_size))
    if args.daily_budget is not None:
        config.daily_sim_budget = args.daily_budget
    client = _client(config)
    store, pipeline, catalog = _pipeline(args, config, client)
    researcher = None if args.no_llm else _researcher(config, store, pipeline, catalog)
    logger.info("LLM research %s", "enabled" if researcher else "disabled (set WQ_LLM_BASE_URL/WQ_LLM_API_KEY/WQ_LLM_MODEL)")
    runner = MiningRunner(client, store, pipeline, config, tag_submittable=args.tag_submittable, researcher=researcher)

    def _stop(signum: int, _frame: Any) -> None:
        if runner.stop_event.is_set():
            logger.warning("second signal: exiting now; in-flight simulations resume on next start")
            logging.shutdown()
            os._exit(130)
        logger.warning("signal %d received; draining in-flight simulations (send again to exit now)", signum)
        runner.stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    stats = runner.run(
        max_simulations=args.max_sims,
        max_hours=args.hours,
        auto_seed=not args.no_auto_seed,
        seed_categories=args.category or None,
        idle_exit=not args.no_idle_exit,
    )
    print(json.dumps(stats.__dict__, indent=1), flush=True)
    logging.shutdown()
    # Unfinished batches keep their sim_url and are resumed on the next start; do not wait for pollers.
    os._exit(130 if runner.stop_event.is_set() else 0)


def cmd_research(args: argparse.Namespace, config: MinerConfig) -> int:
    client = _client(config)
    store, pipeline, catalog = _pipeline(args, config, client)
    researcher = _researcher(config, store, pipeline, catalog)
    if researcher is None:
        print("LLM is not configured: set WQ_LLM_BASE_URL, WQ_LLM_API_KEY and WQ_LLM_MODEL")
        return 2
    pipeline.register_fields({str(f["id"]): str(f["type"]) for f in catalog.usable_fields(args.dataset)})
    annotations = researcher.annotations(args.dataset)
    probes = researcher.normalized_probes(args.dataset)
    added = pipeline.enqueue(probes, base_settings=pipeline.base_settings(), dataset_id=args.dataset) if probes else 0
    added += researcher.propose_templates(args.dataset)
    print(f"annotated {len(annotations)} fields; enqueued {added} LLM candidates")
    print(json.dumps(store.kv_get(f"llm_hypotheses:{args.dataset}"), indent=1, ensure_ascii=False)[:4000])
    store.close()
    return 0


def cmd_report(args: argparse.Namespace, config: MinerConfig) -> int:
    if args.all:
        from .service import ServiceConfig

        service_config = ServiceConfig.load(args.config)
        for lane in service_config.lanes:
            db = Path(service_config.data_dir) / lane.name / "miner.db"
            if not db.exists():
                print(f"## {lane.name}: no data yet\n")
                continue
            store = ExperimentStore(db)
            report = build_report(store)
            print(f"## Lane {lane.name}\n")
            print(json.dumps(report, indent=1, default=str) if args.json else render_markdown(report))
            store.close()
        return 0
    store = ExperimentStore(config.db_path)
    report = build_report(store)
    print(json.dumps(report, indent=1, default=str) if args.json else render_markdown(report))
    store.close()
    return 0


def cmd_doctor(args: argparse.Namespace, config: MinerConfig) -> int:
    from .service import ServiceConfig, render_checks, run_doctor

    service_config = ServiceConfig.load(args.config)
    checks = run_doctor(service_config, check_llm=not args.no_llm)
    print(render_checks(checks))
    return 1 if any(not c.ok and c.critical for c in checks) else 0


def cmd_start(args: argparse.Namespace, config: MinerConfig) -> int:
    from .service import MiningService, ServiceConfig, describe, make_llm_backend, render_checks, run_doctor

    service_config = ServiceConfig.load(args.config)
    if args.no_llm:
        service_config.llm_enabled = False
    os.environ.setdefault("WQ_GROK_EFFORT", "xhigh")
    os.environ.setdefault("WQ_GROK_MAX_PARALLEL", "6")
    backend = make_llm_backend(service_config.llm_backend) if service_config.llm_enabled else None
    if backend is not None and hasattr(getattr(backend, "config", None), "log_dir"):
        backend.config.log_dir = Path(service_config.data_dir) / "llm" / "calls"
    checks = run_doctor(service_config, backend=backend, check_llm=backend is not None)
    print(render_checks(checks), flush=True)
    if any(not c.ok and c.critical for c in checks):
        print("fix the failed checks above, then run start again")
        return 1
    llm_check = next((c for c in checks if c.name == "LLM backend"), None)
    if backend is not None and llm_check is not None and not llm_check.ok:
        logger.warning("LLM backend unhealthy (%s); continuing without the agent team", llm_check.detail)
        backend = None
    logger.info("LLM backend: %s", describe(backend))
    client = _client(config)
    service = MiningService(service_config, client, backend)

    def _stop(signum: int, _frame: Any) -> None:
        if service.stop_event.is_set():
            logger.warning("second signal: exiting now; in-flight simulations resume on next start")
            logging.shutdown()
            os._exit(130)
        logger.warning("signal %d received; draining all lanes (send again to exit now)", signum)
        service.stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    service.run_forever()
    service.wait(timeout=180)
    logging.shutdown()
    os._exit(130)


def cmd_status(args: argparse.Namespace, config: MinerConfig) -> int:
    store = ExperimentStore(config.db_path)
    print(json.dumps(store.counts_by_status(), indent=1))
    store.close()
    return 0


def cmd_check(args: argparse.Namespace, config: MinerConfig) -> int:
    client = _client(config)
    checks = client.check_alpha(args.alpha_id)
    for c in checks:
        print(f"{c.get('name'):32s} {c.get('result'):8s} value={c.get('value')} limit={c.get('limit')}")
    store = ExperimentStore(config.db_path)
    row = store.find_by_alpha(args.alpha_id)
    if row:
        store.record_submit_check(int(row["id"]), checks)
    store.close()
    return 0


def cmd_submit(args: argparse.Namespace, config: MinerConfig) -> int:
    if not args.confirm:
        print("refusing to submit without --confirm")
        return 2
    client = _client(config)
    result = client.submit_alpha(args.alpha_id)
    print(json.dumps(result, indent=1)[:2000])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brain_miner", description="Typed, resumable WorldQuant BRAIN alpha miner")
    parser.add_argument("--region", default="USA")
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--universe", default="TOP3000")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("login", help="verify the BRAIN login and show permissions")

    p = sub.add_parser("catalog", help="rank datasets by value, coverage and crowding")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--category", action="append")
    p.add_argument("--min-coverage", type=float, default=0.5)

    p = sub.add_parser("fields", help="list usable fields of a dataset")
    p.add_argument("dataset")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--top", type=int, default=60)

    for name in ("seed", "run", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--decay", type=int)
        p.add_argument("--neutralization")
        p.add_argument("--truncation", type=float)
        for flag in THRESHOLD_FLAGS:
            p.add_argument(f"--{flag.replace('_', '-')}", dest=flag, type=float, default=None)
        if name == "replay":
            p.add_argument("--since-id", type=int, default=0)
            continue
        if name == "seed":
            p.add_argument("datasets", nargs="+")
            p.add_argument("--max-fields", type=int, default=None)
        else:
            p.add_argument("--max-sims", type=int, default=None)
            p.add_argument("--hours", type=float, default=None)
            p.add_argument("--concurrency", type=int, default=None)
            p.add_argument("--batch-size", type=int, default=None)
            p.add_argument("--no-auto-seed", action="store_true")
            p.add_argument("--no-idle-exit", action="store_true")
            p.add_argument("--category", action="append", help="restrict auto-seeding to dataset categories")
            p.add_argument("--tag-submittable", action="store_true", help="tag submittable alphas on BRAIN")
            p.add_argument("--no-llm", action="store_true", help="disable the LLM research layer even if configured")
            p.add_argument("--daily-budget", type=int, default=None, help="max simulations this process launches per US Eastern day (default 3000)")

    p = sub.add_parser("research", help="run LLM field annotation and hypothesis templates for one dataset")
    p.add_argument("dataset")
    p = sub.add_parser("library", help="enqueue offline hypothesis-library templates (all datasets or the given ones)")
    p.add_argument("datasets", nargs="*")

    p = sub.add_parser("report")
    p.add_argument("--json", action="store_true")
    p.add_argument("--all", action="store_true", help="report every lane of the service config")
    p.add_argument("--config", type=Path, default=None)
    p = sub.add_parser("doctor", help="check Python, dependencies, BRAIN login and the grok CLI")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--no-llm", action="store_true")
    p = sub.add_parser("start", help="run all lanes with the LLM agent team, supervised, until stopped")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--no-llm", action="store_true")
    sub.add_parser("status")
    p = sub.add_parser("check", help="run the BRAIN submission check for one alpha")
    p.add_argument("alpha_id")
    p = sub.add_parser("submit", help="submit one alpha (manual, requires --confirm)")
    p.add_argument("alpha_id")
    p.add_argument("--confirm", action="store_true")
    return parser


COMMANDS = {
    "login": cmd_login,
    "catalog": cmd_catalog,
    "fields": cmd_fields,
    "seed": cmd_seed,
    "run": cmd_run,
    "research": cmd_research,
    "replay": cmd_replay,
    "library": cmd_library,
    "report": cmd_report,
    "doctor": cmd_doctor,
    "start": cmd_start,
    "status": cmd_status,
    "check": cmd_check,
    "submit": cmd_submit,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = MinerConfig.from_env(data_dir=args.data_dir)
    _setup_logging(config, args.verbose)
    return COMMANDS[args.command](args, config)


if __name__ == "__main__":
    raise SystemExit(main())
