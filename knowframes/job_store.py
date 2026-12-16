import json
import sqlite3
from contextlib import closing
from pathlib import Path
from shutil import rmtree
from time import time_ns
from typing import Literal
from uuid import UUID

from .transcription import TRANSCRIPT_FILENAME, TranscriptionDevice


type Status = Literal["downloading", "extracting", "completed", "failed", "interrupted"]
type TranscriptStatus = Literal["running", "stopping", "stopped", "failed", "interrupted"]
type TranscriptStart = Literal["started", "missing", "unavailable", "exists", "busy"]
type AnalysisStatus = Literal["planning", "running", "stopping", "stopped", "completed", "failed", "interrupted"]
type AnalysisStart = Literal["started", "missing", "unavailable", "busy"]
type JobDeletion = Literal["deleted", "missing", "busy"]


_WORK_IN_PROGRESS = """
    status IN ('downloading', 'extracting')
    OR COALESCE(transcript_status, '') IN ('running', 'stopping')
    OR COALESCE(analysis_status, '') IN ('planning', 'running', 'stopping')
"""


def result_available(directory: Path) -> bool:
    try:
        return (directory / "frames").is_dir() and all(
            (directory / name).is_file() for name in ("video.mp4", "audio.wav", "keyframes.json")
        )
    except PermissionError:
        return False


def _work_in_progress(db: sqlite3.Connection) -> bool:
    return db.execute(f"SELECT 1 FROM jobs WHERE {_WORK_IN_PROGRESS} LIMIT 1").fetchone() is not None


class JobStore:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root
        self.path = output_root / "tasks.sqlite3"

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def restore(self) -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    source_url TEXT,
                    bv TEXT,
                    part INTEGER,
                    status TEXT NOT NULL,
                    last_stage TEXT,
                    error TEXT,
                    transcript_status TEXT,
                    transcript_error TEXT,
                    transcript_device TEXT,
                    transcript_model TEXT,
                    transcript_hotwords TEXT,
                    analysis_status TEXT,
                    analysis_error TEXT,
                    analysis_run TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            for column in (
                "transcript_status", "transcript_error", "transcript_device", "transcript_model",
                "transcript_hotwords", "analysis_status", "analysis_error", "analysis_run",
            ):
                if column not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {column} TEXT")

            interrupted = db.execute("""
                SELECT id FROM jobs WHERE status IN ('downloading', 'extracting')
            """).fetchall()
            now = time_ns() // 1_000_000
            for row in interrupted:
                status = "completed" if result_available(self.output_root / row["id"]) else "interrupted"
                db.execute("UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?", (status, now, row["id"]))

            db.execute("""
                UPDATE jobs SET transcript_status = 'interrupted', transcript_error = NULL, updated_at = ?
                WHERE transcript_status IN ('running', 'stopping')
            """, (now,))

            db.execute("""
                UPDATE jobs SET analysis_status = 'interrupted', updated_at = ?
                WHERE analysis_status IN ('planning', 'running', 'stopping')
            """, (now,))

            for directory in self.output_root.iterdir():
                try:
                    job_id = str(UUID(directory.name))
                except ValueError:
                    continue
                if job_id == directory.name and result_available(directory):
                    timestamp = directory.stat().st_mtime_ns // 1_000_000
                    db.execute("""
                        INSERT OR IGNORE INTO jobs (id, status, created_at, updated_at)
                        VALUES (?, 'completed', ?, ?)
                    """, (job_id, timestamp, timestamp))

    def start(self, job_id: UUID, source_url: str, bv: str, part: int) -> bool:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if _work_in_progress(db):
                return False
            now = time_ns() // 1_000_000
            db.execute("""
                INSERT INTO jobs (id, source_url, bv, part, status, last_stage, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'downloading', 'downloading', ?, ?)
            """, (str(job_id), source_url, bv, part, now, now))
        return True

    def start_transcript(
        self, job_id: UUID, device: TranscriptionDevice, *, model: str, hotwords: str, replace: bool
    ) -> TranscriptStart:
        identifier = str(job_id)
        directory = self.output_root / identifier
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job = db.execute("SELECT status FROM jobs WHERE id = ?", (identifier,)).fetchone()
            if job is None:
                return "missing"
            if job["status"] != "completed" or not result_available(directory):
                return "unavailable"
            if not replace and (directory / TRANSCRIPT_FILENAME).is_file():
                return "exists"
            if _work_in_progress(db):
                return "busy"
            db.execute("""
                UPDATE jobs
                SET transcript_status = 'running', transcript_error = NULL, transcript_device = ?,
                    transcript_model = ?, transcript_hotwords = ?, updated_at = ?
                WHERE id = ?
            """, (device, model, hotwords, time_ns() // 1_000_000, identifier))
        return "started"

    def update_transcript(
        self, job_id: UUID, status: TranscriptStatus | None, error: str | None = None
    ) -> None:
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE jobs SET transcript_status = ?, transcript_error = ?, updated_at = ? WHERE id = ?
            """, (status, error, time_ns() // 1_000_000, str(job_id)))

    def start_analysis(self, job_id: UUID, run: dict | None) -> AnalysisStart:
        identifier = str(job_id)
        directory = self.output_root / identifier
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job = db.execute("SELECT status FROM jobs WHERE id = ?", (identifier,)).fetchone()
            if job is None:
                return "missing"
            if (
                job["status"] != "completed"
                or not result_available(directory)
                or not (directory / TRANSCRIPT_FILENAME).is_file()
            ):
                return "unavailable"
            if _work_in_progress(db):
                return "busy"
            status = "planning" if run is None else "running"
            snapshot = json.dumps(run, ensure_ascii=False) if run is not None else None
            db.execute("""
                UPDATE jobs SET analysis_status = ?, analysis_error = NULL,
                    analysis_run = COALESCE(?, analysis_run), updated_at = ? WHERE id = ?
            """, (status, snapshot, time_ns() // 1_000_000, identifier))
        return "started"

    def save_analysis_run(self, job_id: UUID, run: dict) -> None:
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE jobs SET analysis_run = ?, updated_at = ? WHERE id = ?
            """, (json.dumps(run, ensure_ascii=False), time_ns() // 1_000_000, str(job_id)))

    def update_analysis(self, job_id: UUID, status: AnalysisStatus, error: str | None = None) -> None:
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE jobs SET analysis_status = ?, analysis_error = ?, updated_at = ? WHERE id = ?
            """, (status, error, time_ns() // 1_000_000, str(job_id)))

    def update(self, job_id: UUID, status: Status, error: str | None = None) -> None:
        stage = status if status in ("downloading", "extracting") else None
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE jobs SET status = ?, last_stage = COALESCE(?, last_stage), error = ?, updated_at = ?
                WHERE id = ?
            """, (status, stage, error, time_ns() // 1_000_000, str(job_id)))

    def get(self, job_id: UUID) -> sqlite3.Row | None:
        with closing(self._connect()) as db:
            return db.execute(f"""
                SELECT *, NOT ({_WORK_IN_PROGRESS}) AS can_delete FROM jobs WHERE id = ?
            """, (str(job_id),)).fetchone()

    def list(self) -> list[sqlite3.Row]:
        with closing(self._connect()) as db:
            return db.execute(f"""
                SELECT id, bv, part, status, updated_at, NOT ({_WORK_IN_PROGRESS}) AS can_delete
                FROM jobs ORDER BY created_at DESC, id DESC
            """).fetchall()

    def delete(self, job_id: UUID) -> JobDeletion:
        identifier = str(job_id)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job = db.execute(f"SELECT ({_WORK_IN_PROGRESS}) FROM jobs WHERE id = ?", (identifier,)).fetchone()
            if job is None:
                return "missing"
            if job[0]:
                return "busy"

            directory = self.output_root / identifier
            pending = self.output_root / f".knowframes-deleting-{identifier}"
            if any(path.is_symlink() or path.is_junction() or path.resolve() != path for path in (directory, pending)):
                raise OSError("任务结果目录指向其他位置。")
            if pending.exists():
                rmtree(pending)
            try:
                directory.rename(pending)
            except FileNotFoundError:
                pass
            else:
                # Keep partially deleted results out of the published directory if cleanup fails.
                rmtree(pending)
            db.execute("DELETE FROM jobs WHERE id = ?", (identifier,))
        return "deleted"
