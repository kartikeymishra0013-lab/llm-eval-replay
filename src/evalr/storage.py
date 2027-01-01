"""Append-only run records, with a promoted baseline pointer per comparable suite."""

import sqlite3
from contextlib import closing
from pathlib import Path

from .models import Run


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                    suite TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS baselines (
                    suite TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id)
                );
                CREATE INDEX IF NOT EXISTS runs_suite ON runs(suite, created_at);
            """)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def save(self, run: Run, promote: bool = False) -> None:
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?)",
                (run.id, run.created_at.isoformat(), run.suite, run.model_dump_json()),
            )
            if promote:
                db.execute(
                    "INSERT INTO baselines VALUES (?, ?) "
                    "ON CONFLICT(suite) DO UPDATE SET run_id=excluded.run_id",
                    (run.suite, run.id),
                )

    def baseline(self, suite: str) -> Run | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM runs JOIN baselines ON runs.id=run_id WHERE baselines.suite=?",
                (suite,),
            ).fetchone()
        return Run.model_validate_json(row[0]) if row else None

    def history(self) -> list[Run]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT payload FROM runs ORDER BY created_at, id").fetchall()
        return [Run.model_validate_json(row[0]) for row in rows]

    def promote(self, run: Run) -> None:
        if run.metrics.errors:
            raise ValueError("Cannot promote a run with errors")
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO baselines VALUES (?, ?) "
                "ON CONFLICT(suite) DO UPDATE SET run_id=excluded.run_id",
                (run.suite, run.id),
            )
