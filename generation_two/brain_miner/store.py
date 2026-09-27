"""SQLite experiment store for BRAIN alpha mining."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

NON_BLOCKING_CHECKS = frozenset({"CLUSTER_TEST"})
_CORRELATION_CHECKS = frozenset({"SELF_CORRELATION", "PROD_CORRELATION"})
SCHEMA_VERSION = 1

_JSON_COLUMNS: dict[str, tuple[str, type]] = {
    "settings_json": ("settings", dict),
    "fields_json": ("fields", list),
    "meta_json": ("meta", dict),
    "checks_json": ("checks", list),
    "submit_checks_json": ("submit_checks", list),
}

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status)",
    "CREATE INDEX IF NOT EXISTS idx_experiments_alpha_id ON experiments(alpha_id)",
    "CREATE INDEX IF NOT EXISTS idx_experiments_dataset_id ON experiments(dataset_id)",
    "CREATE INDEX IF NOT EXISTS idx_experiments_family ON experiments(family)",
    "CREATE INDEX IF NOT EXISTS idx_experiments_stage ON experiments(stage)",
    "CREATE INDEX IF NOT EXISTS idx_experiments_parent_id ON experiments(parent_id)",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _utc_before(seconds: float) -> str:
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _dump(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _loads_json(raw: str | None, factory: type) -> Any:
    if raw is None or raw == "":
        return factory()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return factory()
    if value is None:
        return factory()
    return value


def _decode_row(row: sqlite3.Row) -> dict[str, Any]:
    present = set(row.keys())
    decoded: dict[str, Any] = {}
    for key in row.keys():
        if key not in _JSON_COLUMNS:
            decoded[key] = row[key]
    for column, (name, factory) in _JSON_COLUMNS.items():
        if column in present:
            decoded[name] = _loads_json(row[column], factory)
    return decoded


_METRIC_CHECKS = frozenset({"IS_LADDER_SHARPE"})


def _is_metric_check(name: str) -> bool:
    return name.startswith("LOW_") or name.startswith("HIGH_") or name in _METRIC_CHECKS


def _is_blocking(check: dict) -> bool:
    # Simulation results report below-limit metric checks as WARNING; /check reports them as FAIL.
    result = check.get("result")
    name = str(check.get("name") or "")
    if result == "FAIL":
        return True
    if result == "ERROR" and name not in NON_BLOCKING_CHECKS:
        return True
    if result == "WARNING" and _is_metric_check(name):
        return True
    return False


def _blocking_names(checks: list[dict] | None) -> list[str]:
    names: set[str] = set()
    for check in checks or []:
        if _is_blocking(check):
            name = check.get("name")
            if name:
                names.add(str(name))
    return sorted(names)


def _has_blocking(checks: list[dict] | None) -> bool:
    return any(_is_blocking(check) for check in (checks or []))


def _correlation_pending(checks: list[dict] | None) -> bool:
    for check in checks or []:
        if check.get("name") in _CORRELATION_CHECKS and check.get("result") == "PENDING":
            return True
    return False


def _check_value(checks: list[dict] | None, name: str) -> Any:
    for check in checks or []:
        if check.get("name") == name:
            return check.get("value")
    return None


class ExperimentStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        if self.path.name != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.path),
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
        self._init_schema()

    def _init_schema(self) -> None:
        conn = self._require()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    expr TEXT NOT NULL,
                    expr_hash TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    settings_hash TEXT NOT NULL,
                    region TEXT,
                    universe TEXT,
                    delay INTEGER,
                    stage INTEGER NOT NULL DEFAULT 1,
                    family TEXT,
                    dataset_id TEXT,
                    fields_json TEXT,
                    parent_id INTEGER,
                    origin TEXT,
                    priority REAL DEFAULT 0,
                    meta_json TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER DEFAULT 0,
                    sim_url TEXT,
                    alpha_id TEXT,
                    sharpe REAL,
                    fitness REAL,
                    turnover REAL,
                    returns REAL,
                    drawdown REAL,
                    margin REAL,
                    long_count INTEGER,
                    short_count INTEGER,
                    checks_json TEXT,
                    fail_names TEXT,
                    is_pass INTEGER,
                    sub_sharpe REAL,
                    two_year_sharpe REAL,
                    train_sharpe REAL,
                    test_sharpe REAL,
                    submit_checks_json TEXT,
                    self_corr REAL,
                    prod_corr REAL,
                    submittable INTEGER,
                    error TEXT,
                    created_at TEXT,
                    started_at TEXT,
                    finished_at TEXT,
                    checked_at TEXT,
                    UNIQUE(expr_hash, settings_hash)
                )
                """
            )
            for statement in _INDEXES:
                conn.execute(statement)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS arm_stats (
                    arm TEXT PRIMARY KEY,
                    trials INTEGER NOT NULL,
                    reward_sum REAL NOT NULL,
                    updated_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
                """
            )
            conn.execute("CREATE TABLE IF NOT EXISTS schema_info (version INTEGER)")
            existing = conn.execute("SELECT version FROM schema_info LIMIT 1").fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO schema_info(version) VALUES (?)",
                    (SCHEMA_VERSION,),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _require(self) -> sqlite3.Connection:
        if self._conn is None:
            raise sqlite3.ProgrammingError("ExperimentStore is closed")
        return self._conn

    def _transaction(self, fn):
        conn = self._require()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                result = fn()
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise

    def __enter__(self) -> ExperimentStore:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            conn = self._conn
            self._conn = None
            if conn is not None:
                conn.close()

    @staticmethod
    def settings_hash(settings: dict) -> str:
        payload = json.dumps(settings, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def add_candidate(
        self,
        expr: str,
        settings: dict,
        *,
        expr_hash: str,
        stage: int = 1,
        family: str | None = None,
        dataset_id: str | None = None,
        fields: list | None = None,
        parent_id: int | None = None,
        origin: str = "template",
        priority: float = 0.0,
        meta: dict | None = None,
    ) -> int | None:
        return self._transaction(
            lambda: self._insert_candidate(
                expr,
                settings,
                expr_hash=expr_hash,
                stage=stage,
                family=family,
                dataset_id=dataset_id,
                fields=fields,
                parent_id=parent_id,
                origin=origin,
                priority=priority,
                meta=meta,
            )
        )

    def add_candidates(self, items: list[dict]) -> int:
        def run() -> int:
            inserted = 0
            for item in items:
                stage = item.get("stage", 1)
                origin = item.get("origin", "template")
                priority = item.get("priority", 0.0)
                row_id = self._insert_candidate(
                    item["expr"],
                    item["settings"],
                    expr_hash=item["expr_hash"],
                    stage=1 if stage is None else stage,
                    family=item.get("family"),
                    dataset_id=item.get("dataset_id"),
                    fields=item.get("fields"),
                    parent_id=item.get("parent_id"),
                    origin="template" if origin is None else origin,
                    priority=0.0 if priority is None else priority,
                    meta=item.get("meta"),
                )
                if row_id is not None:
                    inserted += 1
            return inserted

        return self._transaction(run)

    def _insert_candidate(
        self,
        expr: str,
        settings: dict,
        *,
        expr_hash: str,
        stage: int = 1,
        family: str | None = None,
        dataset_id: str | None = None,
        fields: list | None = None,
        parent_id: int | None = None,
        origin: str = "template",
        priority: float = 0.0,
        meta: dict | None = None,
    ) -> int | None:
        settings_json = _dump(settings)
        conn = self._require()
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO experiments (
                expr, expr_hash, settings_json, settings_hash,
                region, universe, delay, stage, family, dataset_id,
                fields_json, parent_id, origin, priority, meta_json,
                status, attempts, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?)
            """,
            (
                expr,
                expr_hash,
                settings_json,
                self.settings_hash(settings),
                settings.get("region"),
                settings.get("universe"),
                settings.get("delay"),
                stage,
                family,
                dataset_id,
                _dump(fields),
                parent_id,
                origin,
                priority,
                _dump(meta),
                _utc_now(),
            ),
        )
        if cur.rowcount <= 0 or cur.lastrowid is None:
            return None
        return int(cur.lastrowid)

    def exists(self, expr_hash: str, settings: dict) -> bool:
        with self._lock:
            row = self._require().execute(
                "SELECT 1 FROM experiments WHERE expr_hash = ? AND settings_hash = ?",
                (expr_hash, self.settings_hash(settings)),
            ).fetchone()
            return row is not None

    def get(self, exp_id: int) -> dict | None:
        with self._lock:
            return self._get_unlocked(exp_id)

    def _get_unlocked(self, exp_id: int) -> dict | None:
        row = self._require().execute(
            "SELECT * FROM experiments WHERE id = ?",
            (exp_id,),
        ).fetchone()
        if row is None:
            return None
        return _decode_row(row)

    def find_by_alpha(self, alpha_id: str) -> dict | None:
        with self._lock:
            row = self._require().execute(
                """
                SELECT * FROM experiments
                WHERE alpha_id = ?
                ORDER BY id ASC
                LIMIT 1
                """,
                (alpha_id,),
            ).fetchone()
            return _decode_row(row) if row is not None else None

    def fetch_pending(
        self,
        limit: int,
        *,
        region: str | None = None,
        universe: str | None = None,
        delay: int | None = None,
    ) -> list[dict]:
        clauses = ["status = 'pending'"]
        params: list[Any] = []
        if region is not None:
            clauses.append("region = ?")
            params.append(region)
        if universe is not None:
            clauses.append("universe = ?")
            params.append(universe)
        if delay is not None:
            clauses.append("delay = ?")
            params.append(delay)
        params.append(limit)
        sql = (
            "SELECT * FROM experiments WHERE "
            + " AND ".join(clauses)
            + " ORDER BY priority DESC, id ASC LIMIT ?"
        )
        with self._lock:
            rows = self._require().execute(sql, params).fetchall()
            return [_decode_row(row) for row in rows]

    def mark_running(self, ids: Iterable[int], sim_url: str | None = None) -> None:
        id_list = list(ids)
        if not id_list:
            return
        slots = ",".join("?" * len(id_list))
        now = _utc_now()
        if sim_url is None:
            sql = (
                "UPDATE experiments SET status = 'running', "
                "attempts = COALESCE(attempts, 0) + 1, started_at = ? "
                f"WHERE id IN ({slots})"
            )
            params: list[Any] = [now, *id_list]
        else:
            sql = (
                "UPDATE experiments SET status = 'running', "
                "attempts = COALESCE(attempts, 0) + 1, started_at = ?, sim_url = ? "
                f"WHERE id IN ({slots})"
            )
            params = [now, sim_url, *id_list]

        def run() -> None:
            self._require().execute(sql, params)

        self._transaction(run)

    def set_sim_url(self, ids: Iterable[int], sim_url: str | None) -> None:
        id_list = list(ids)
        if not id_list:
            return
        slots = ",".join("?" * len(id_list))

        def run() -> None:
            self._require().execute(
                f"UPDATE experiments SET sim_url = ? WHERE id IN ({slots})",
                [sim_url, *id_list],
            )

        self._transaction(run)

    def running(self) -> list[dict]:
        with self._lock:
            rows = self._require().execute(
                "SELECT * FROM experiments WHERE status = 'running' ORDER BY id ASC"
            ).fetchall()
            return [_decode_row(row) for row in rows]

    def requeue_stale_running(self, older_than_seconds: float) -> int:
        cutoff = _utc_before(older_than_seconds)

        def run() -> int:
            conn = self._require()
            conn.execute(
                """
                UPDATE experiments
                SET status = 'pending', sim_url = NULL
                WHERE status = 'running'
                  AND started_at IS NOT NULL
                  AND started_at < ?
                """,
                (cutoff,),
            )
            changed = conn.execute("SELECT changes()").fetchone()
            return int(changed[0] if changed is not None else 0)

        return self._transaction(run)

    def record_result(
        self,
        exp_id: int,
        *,
        alpha_id: str,
        is_stats: dict,
        checks: list[dict],
        train: dict | None = None,
        test: dict | None = None,
    ) -> dict:
        names = _blocking_names(checks)
        is_pass = 1 if checks and not _has_blocking(checks) else 0
        train_sharpe = None if train is None else train.get("sharpe")
        test_sharpe = None if test is None else test.get("sharpe")

        def run() -> dict | None:
            self._require().execute(
                """
                UPDATE experiments SET
                    alpha_id = ?,
                    sharpe = ?,
                    fitness = ?,
                    turnover = ?,
                    returns = ?,
                    drawdown = ?,
                    margin = ?,
                    long_count = ?,
                    short_count = ?,
                    checks_json = ?,
                    fail_names = ?,
                    is_pass = ?,
                    sub_sharpe = ?,
                    two_year_sharpe = ?,
                    train_sharpe = ?,
                    test_sharpe = ?,
                    status = 'done',
                    error = NULL,
                    finished_at = ?
                WHERE id = ?
                """,
                (
                    alpha_id,
                    is_stats.get("sharpe"),
                    is_stats.get("fitness"),
                    is_stats.get("turnover"),
                    is_stats.get("returns"),
                    is_stats.get("drawdown"),
                    is_stats.get("margin"),
                    is_stats.get("longCount"),
                    is_stats.get("shortCount"),
                    _dump(checks),
                    ",".join(names),
                    is_pass,
                    _check_value(checks, "LOW_SUB_UNIVERSE_SHARPE"),
                    _check_value(checks, "LOW_2Y_SHARPE"),
                    train_sharpe,
                    test_sharpe,
                    _utc_now(),
                    exp_id,
                ),
            )
            return self._get_unlocked(exp_id)

        return self._transaction(run)

    def record_error(
        self,
        exp_id: int,
        error: str,
        *,
        retryable: bool = False,
        max_attempts: int = 3,
    ) -> None:
        def run() -> None:
            current = self._get_unlocked(exp_id)
            attempts = 0 if current is None else int(current.get("attempts") or 0)
            conn = self._require()
            if retryable and attempts < max_attempts:
                conn.execute(
                    """
                    UPDATE experiments
                    SET status = 'pending', error = ?, finished_at = NULL
                    WHERE id = ?
                    """,
                    (error, exp_id),
                )
                return
            conn.execute(
                """
                UPDATE experiments
                SET status = 'error', error = ?, finished_at = ?
                WHERE id = ?
                """,
                (error, _utc_now(), exp_id),
            )

        self._transaction(run)

    def merge_meta(self, exp_id: int, patch: dict) -> dict | None:
        def run() -> dict | None:
            current = self._get_unlocked(exp_id)
            if current is None:
                return None
            meta = dict(current.get("meta") or {})
            meta.update(patch)
            self._require().execute(
                "UPDATE experiments SET meta_json = ? WHERE id = ?",
                (_dump(meta), exp_id),
            )
            return self._get_unlocked(exp_id)

        return self._transaction(run)

    def skip_submission_family(self, row: dict, reason: str = "submission family already covered") -> int:
        """Skip pending copies that only change decay, truncation, or blend weight."""
        from .stress import submission_family

        family = submission_family(row)
        fields = [item for item in (row.get("fields") or []) if isinstance(item, str) and item]
        if fields:
            pending = self.query(
                "SELECT * FROM experiments WHERE status = 'pending' AND fields_json LIKE ?",
                (f'%"{fields[0]}"%',),
            )
        else:
            pending = self.query(
                "SELECT * FROM experiments WHERE status = 'pending' AND expr = ?",
                (str(row.get("expr") or ""),),
            )
        ids = [
            int(item["id"])
            for item in pending
            if item.get("id") != row.get("id") and submission_family(item) == family
        ]
        if not ids:
            return 0
        slots = ",".join("?" * len(ids))

        def run() -> int:
            cur = self._require().execute(
                f"UPDATE experiments SET status = 'skipped', error = ?, finished_at = ? "
                f"WHERE status = 'pending' AND id IN ({slots})",
                (reason, _utc_now(), *ids),
            )
            return int(cur.rowcount or 0)

        return self._transaction(run)

    def mark_skipped(self, exp_id: int, reason: str) -> None:
        def run() -> None:
            self._require().execute(
                """
                UPDATE experiments
                SET status = 'skipped', error = ?, finished_at = ?
                WHERE id = ?
                """,
                (reason, _utc_now(), exp_id),
            )

        self._transaction(run)

    def record_submit_check(self, exp_id: int, checks: list[dict]) -> dict:
        blocking = _has_blocking(checks)
        pending = _correlation_pending(checks)
        submittable = 0 if blocking or pending else 1

        def run() -> dict | None:
            self._require().execute(
                """
                UPDATE experiments SET
                    submit_checks_json = ?,
                    self_corr = ?,
                    prod_corr = ?,
                    submittable = ?,
                    checked_at = ?
                WHERE id = ?
                """,
                (
                    _dump(checks),
                    _check_value(checks, "SELF_CORRELATION"),
                    _check_value(checks, "PROD_CORRELATION"),
                    submittable,
                    _utc_now(),
                    exp_id,
                ),
            )
            return self._get_unlocked(exp_id)

        return self._transaction(run)

    def needs_submit_check(self, limit: int) -> list[dict]:
        with self._lock:
            rows = self._require().execute(
                """
                SELECT * FROM experiments
                WHERE is_pass = 1
                  AND checked_at IS NULL
                  AND alpha_id IS NOT NULL
                ORDER BY sharpe DESC, id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [_decode_row(row) for row in rows]

    def submittable_rows(self) -> list[dict]:
        with self._lock:
            rows = self._require().execute(
                """
                SELECT * FROM experiments
                WHERE submittable = 1
                ORDER BY sharpe DESC, id ASC
                """
            ).fetchall()
            return [_decode_row(row) for row in rows]

    def skip_pending_with_field(self, field_id: str, reason: str) -> int:
        pattern = f'%"{field_id}"%'

        def run() -> int:
            cur = self._require().execute(
                "UPDATE experiments SET status = 'skipped', error = ?, finished_at = ? "
                "WHERE status = 'pending' AND fields_json LIKE ?",
                (reason, _utc_now(), pattern),
            )
            return int(cur.rowcount or 0)

        return self._transaction(run)

    def rescore(self) -> int:
        """Recompute pass/submittable flags from stored checks after rule changes."""

        def run() -> int:
            conn = self._require()
            rows = conn.execute(
                "SELECT id, checks_json, submit_checks_json, fail_names, is_pass, submittable FROM experiments WHERE status = 'done'"
            ).fetchall()
            changed = 0
            for row in rows:
                checks = _loads_json(row["checks_json"], list)
                names = ",".join(_blocking_names(checks))
                is_pass = 1 if checks and not _has_blocking(checks) else 0
                submittable = row["submittable"]
                if row["submit_checks_json"]:
                    submit_checks = _loads_json(row["submit_checks_json"], list)
                    submittable = 0 if _has_blocking(submit_checks) or _correlation_pending(submit_checks) else 1
                if (names, is_pass, submittable) != ((row["fail_names"] or ""), row["is_pass"], row["submittable"]):
                    conn.execute(
                        "UPDATE experiments SET fail_names = ?, is_pass = ?, submittable = ? WHERE id = ?",
                        (names, is_pass, submittable, row["id"]),
                    )
                    changed += 1
            return changed

        return self._transaction(run)

    def counts_by_status(self) -> dict[str, int]:
        with self._lock:
            rows = self._require().execute(
                "SELECT status, COUNT(*) AS n FROM experiments GROUP BY status"
            ).fetchall()
            return {str(row["status"]): int(row["n"]) for row in rows}

    def done_rows(self, *, since_id: int = 0, limit: int | None = None) -> list[dict]:
        sql = (
            "SELECT * FROM experiments WHERE status = 'done' AND id > ? "
            "ORDER BY id ASC"
        )
        params: list[Any] = [since_id]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._require().execute(sql, params).fetchall()
            return [_decode_row(row) for row in rows]

    def children_of(self, parent_id: int) -> list[dict]:
        with self._lock:
            rows = self._require().execute(
                "SELECT * FROM experiments WHERE parent_id = ? ORDER BY id ASC",
                (parent_id,),
            ).fetchall()
            return [_decode_row(row) for row in rows]

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        statement = sql.strip()
        head = statement.split(None, 1)[0] if statement else ""
        if head.upper() != "SELECT":
            raise ValueError("only SELECT statements are allowed")
        with self._lock:
            rows = self._require().execute(statement, params).fetchall()
            return [_decode_row(row) for row in rows]

    def arm_update(self, arm: str, reward: float) -> None:
        clamped = max(0.0, min(1.0, float(reward)))
        now = _utc_now()

        def run() -> None:
            conn = self._require()
            cur = conn.execute(
                """
                UPDATE arm_stats
                SET trials = trials + 1, reward_sum = reward_sum + ?, updated_at = ?
                WHERE arm = ?
                """,
                (clamped, now, arm),
            )
            if cur.rowcount <= 0:
                conn.execute(
                    """
                    INSERT INTO arm_stats(arm, trials, reward_sum, updated_at)
                    VALUES (?, 1, ?, ?)
                    """,
                    (arm, clamped, now),
                )

        self._transaction(run)

    def arm_stats(self) -> dict[str, tuple[int, float]]:
        with self._lock:
            rows = self._require().execute(
                "SELECT arm, trials, reward_sum FROM arm_stats ORDER BY arm ASC"
            ).fetchall()
            return {
                str(row["arm"]): (int(row["trials"]), float(row["reward_sum"]))
                for row in rows
            }

    def kv_get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._require().execute(
                "SELECT value FROM kv WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None or row["value"] is None:
                return default
            return json.loads(row["value"])

    def kv_set(self, key: str, value: Any) -> None:
        payload = json.dumps(value)

        def run() -> None:
            conn = self._require()
            cur = conn.execute(
                "UPDATE kv SET value = ? WHERE key = ?",
                (payload, key),
            )
            if cur.rowcount <= 0:
                conn.execute(
                    "INSERT INTO kv(key, value) VALUES (?, ?)",
                    (key, payload),
                )

        self._transaction(run)


__all__ = ["NON_BLOCKING_CHECKS", "ExperimentStore"]
