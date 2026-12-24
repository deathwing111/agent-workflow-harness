"""SQLite persistence and SQL analytics for evaluation runs and case-level regressions."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any


class EvalResultStore:
    """Store golden-evaluation runs in SQLite and query trends with parameterized SQL."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    suite_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    total_cases INTEGER NOT NULL,
                    passed_cases INTEGER NOT NULL,
                    pass_rate REAL NOT NULL,
                    mean_latency_ms REAL NOT NULL,
                    p95_latency_ms REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS case_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    case_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
                    latency_ms REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES eval_runs (id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_case_results_run ON case_results (run_id);
                CREATE INDEX IF NOT EXISTS idx_case_results_category ON case_results (category);
                """
            )

    def record_run(self, report: dict[str, Any], results: list[dict[str, Any]]) -> int:
        """Insert one suite run and all its case results in a single transaction; returns run_id."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO eval_runs
                    (suite_name, created_at, total_cases, passed_cases, pass_rate, mean_latency_ms, p95_latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report["suite_name"],
                    report.get("generated_at", time.strftime("%Y-%m-%d %H:%M:%S")),
                    report["total_cases"],
                    report["passed_cases"],
                    report["pass_rate"],
                    report["mean_latency_ms"],
                    report["p95_latency_ms"],
                ),
            )
            run_id = int(cur.lastrowid)
            conn.executemany(
                """
                INSERT INTO case_results (run_id, case_id, category, passed, latency_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (run_id, str(r["id"]), str(r["category"]), int(bool(r["passed"])), float(r["latency_ms"]))
                    for r in results
                ],
            )
            return run_id

    def latest_run(self, suite_name: str | None = None) -> dict[str, Any] | None:
        query = "SELECT * FROM eval_runs"
        params: tuple[Any, ...] = ()
        if suite_name is not None:
            query += " WHERE suite_name = ?"
            params = (suite_name,)
        query += " ORDER BY id DESC LIMIT 1"
        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
        return dict(row) if row is not None else None

    def category_pass_rates(self, suite_name: str, min_avg_pass_rate: float = 0.0) -> list[dict[str, Any]]:
        """Aggregate pass rate per category via SQL JOIN / GROUP BY / HAVING."""
        sql = """
            SELECT cr.category AS category,
                   COUNT(*) AS cases,
                   SUM(cr.passed) AS passed,
                   ROUND(AVG(cr.passed), 4) AS pass_rate,
                   ROUND(AVG(cr.latency_ms), 2) AS avg_latency_ms
            FROM case_results cr
            JOIN eval_runs r ON r.id = cr.run_id
            WHERE r.suite_name = ?
            GROUP BY cr.category
            HAVING AVG(cr.passed) >= ?
            ORDER BY cr.category ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (suite_name, float(min_avg_pass_rate))).fetchall()
        return [dict(row) for row in rows]

    def find_regressions(self, suite_name: str) -> list[str]:
        """Return case_ids that passed in a previous run of the suite but failed in the latest run."""
        sql = """
            SELECT DISTINCT failed_cr.case_id AS case_id
            FROM case_results failed_cr
            JOIN eval_runs latest_r ON latest_r.id = failed_cr.run_id
            WHERE latest_r.suite_name = ?
              AND latest_r.id = (
                  SELECT MAX(id) FROM eval_runs WHERE suite_name = ?
              )
              AND failed_cr.passed = 0
              AND EXISTS (
                  SELECT 1
                  FROM case_results prev_cr
                  JOIN eval_runs prev_r ON prev_r.id = prev_cr.run_id
                  WHERE prev_r.suite_name = latest_r.suite_name
                    AND prev_r.id < latest_r.id
                    AND prev_cr.case_id = failed_cr.case_id
                    AND prev_cr.passed = 1
              )
            ORDER BY failed_cr.case_id ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (suite_name, suite_name)).fetchall()
        return [str(row["case_id"]) for row in rows]
