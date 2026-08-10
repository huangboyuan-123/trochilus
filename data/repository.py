"""
Trochilus — Data Repository (SQLite)
Provides all CRUD operations for persons, features, scan sessions,
and results. Embeddings are stored as binary BLOBs for efficiency.

All methods are synchronous — call from worker threads to avoid
blocking the UI event loop.
"""
from __future__ import annotations
import json
import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import DB_PATH, DATA_DIR

logger = logging.getLogger(__name__)


class Repository:
    """
    SQLite data access layer.

    Usage:
        repo = Repository("path/to/trochilus.db")
        person_id = repo.create_person("Alice")
        repo.save_reference_embedding(person_id, fused_emb, "mean", 3)
    """

    def __init__(self, db_path: str | Path = DB_PATH):
        self._db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Open connection and create tables if needed."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._db_path), check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._run_schema()
        logger.info("Database initialized: %s", self._db_path)

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Person CRUD
    # ------------------------------------------------------------------

    def create_person(self, name: str) -> str:
        """Create a new person record. Returns person_id."""
        person_id = str(uuid.uuid4())
        self._execute(
            "INSERT INTO persons (id, name) VALUES (?, ?)",
            (person_id, name),
        )
        logger.info("Created person '%s' (id=%s)", name, person_id)
        return person_id

    def get_person(self, person_id: str) -> dict | None:
        """Get person record by ID."""
        row = self._fetchone("SELECT * FROM persons WHERE id = ?", (person_id,))
        return dict(row) if row else None

    def list_persons(self) -> list[dict]:
        """List all persons, newest first."""
        rows = self._fetchall(
            "SELECT * FROM persons ORDER BY updated_at DESC"
        )
        return [dict(r) for r in rows]

    def update_person_state(
        self, person_id: str, state: str, **kwargs
    ) -> None:
        """
        Update person state and optional fields.

        Args:
            person_id: Person UUID.
            state: New state ('modeling', 'ready', 'error').
            **kwargs: Additional columns to update (model_path, model_metrics, etc.).
        """
        sets = ["state = ?", "updated_at = datetime('now', 'localtime')"]
        values = [state]

        for col, val in kwargs.items():
            if val is not None:
                if col == "model_metrics" and isinstance(val, dict):
                    val = json.dumps(val)
                sets.append(f"{col} = ?")
                values.append(val)

        values.append(person_id)
        self._execute(
            f"UPDATE persons SET {', '.join(sets)} WHERE id = ?",
            values,
        )

    def delete_person(self, person_id: str) -> None:
        """Delete a person and all associated records (cascades)."""
        self._execute("DELETE FROM persons WHERE id = ?", (person_id,))
        logger.info("Deleted person %s", person_id)

    # ------------------------------------------------------------------
    # Feature Management
    # ------------------------------------------------------------------

    def save_person_features(
        self,
        person_id: str,
        features: list[tuple[str, np.ndarray, float]],
    ) -> None:
        """
        Save source face embeddings.

        Args:
            person_id: Person UUID.
            features: List of (source_image_path, embedding_512d, quality_score).
        """
        rows = []
        for src_path, emb, quality in features:
            rows.append((
                person_id,
                str(src_path),
                _serialize_embedding(emb),
                quality,
            ))
        self._executemany(
            "INSERT INTO person_features (person_id, source_image, embedding, quality_score) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )

    def save_reference_embedding(
        self,
        person_id: str,
        embedding: np.ndarray,
        method: str = "mean",
        num_samples: int = 0,
    ) -> None:
        """Insert or replace the fused reference embedding."""
        self._execute(
            "INSERT OR REPLACE INTO reference_embeddings "
            "(person_id, embedding, fusion_method, num_samples, updated_at) "
            "VALUES (?, ?, ?, ?, datetime('now', 'localtime'))",
            (person_id, _serialize_embedding(embedding), method, num_samples),
        )

    def get_reference_embedding(self, person_id: str) -> np.ndarray | None:
        """Retrieve the fused reference embedding."""
        row = self._fetchone(
            "SELECT embedding FROM reference_embeddings WHERE person_id = ?",
            (person_id,),
        )
        if row:
            return _deserialize_embedding(row["embedding"])
        return None

    def get_person_embeddings(self, person_id: str) -> list[np.ndarray]:
        """Get all source face embeddings for a person."""
        rows = self._fetchall(
            "SELECT embedding FROM person_features WHERE person_id = ?",
            (person_id,),
        )
        return [_deserialize_embedding(r["embedding"]) for r in rows]

    # ------------------------------------------------------------------
    # Scan Sessions
    # ------------------------------------------------------------------

    def create_scan_session(
        self,
        person_id: str,
        folder_path: str | Path,
        mode: str = "precise",
        output_dir: str | Path | None = None,
    ) -> str:
        """Create a new scan session. Returns session_id."""
        session_id = str(uuid.uuid4())
        self._execute(
            "INSERT INTO scan_sessions (id, person_id, folder_path, mode, output_dir) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, person_id, str(folder_path), mode, str(output_dir) if output_dir else None),
        )
        return session_id

    def update_scan_progress(self, session_id: str, **kwargs) -> None:
        """Update scan session counters and status."""
        if not kwargs:
            return
        sets = []
        values = []
        for col, val in kwargs.items():
            sets.append(f"{col} = ?")
            values.append(val)
        values.append(session_id)
        self._execute(
            f"UPDATE scan_sessions SET {', '.join(sets)} WHERE id = ?",
            values,
        )

    def finish_scan_session(self, session_id: str) -> None:
        """Mark a scan session as completed."""
        self._execute(
            "UPDATE scan_sessions SET status = 'completed', "
            "finished_at = datetime('now', 'localtime') "
            "WHERE id = ?",
            (session_id,),
        )

    def save_scan_result(
        self,
        session_id: str,
        image_path: str,
        person_id: str,
        face_count: int,
        match_count: int,
        is_matched: bool,
        max_confidence: float | None,
        marked_path: str | None,
    ) -> int:
        """Save a per-image scan result. Returns result_id."""
        cursor = self._execute(
            "INSERT INTO scan_results "
            "(session_id, image_path, person_id, face_count, match_count, "
            "is_matched, max_confidence, marked_path) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                image_path,
                person_id,
                face_count,
                match_count,
                1 if is_matched else 0,
                max_confidence,
                marked_path,
            ),
        )
        return cursor.lastrowid

    def save_face_detection(
        self,
        result_id: int,
        face_index: int,
        bbox: tuple[float, float, float, float],
        tier1_score: float | None,
        tier2_score: float | None,
        is_matched: bool,
        detection_conf: float | None = None,
        quality_score: float | None = None,
    ) -> None:
        """Save per-face detection detail."""
        self._execute(
            "INSERT INTO face_detections "
            "(result_id, face_index, bbox_x, bbox_y, bbox_w, bbox_h, "
            "tier1_score, tier2_score, is_matched, detection_conf, quality_score) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                result_id,
                face_index,
                bbox[0],
                bbox[1],
                bbox[2],
                bbox[3],
                tier1_score,
                tier2_score,
                1 if is_matched else 0,
                detection_conf,
                quality_score,
            ),
        )

    def get_scan_results(self, session_id: str) -> list[dict]:
        """Get all results for a scan session."""
        rows = self._fetchall(
            "SELECT * FROM scan_results WHERE session_id = ? "
            "ORDER BY is_matched DESC, max_confidence DESC",
            (session_id,),
        )
        return [dict(r) for r in rows]

    def get_scan_summary(self, session_id: str) -> dict | None:
        """Get summary stats for a scan session."""
        row = self._fetchone(
            "SELECT * FROM scan_sessions WHERE id = ?", (session_id,)
        )
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        """Read a setting value."""
        row = self._fetchone(
            "SELECT value FROM app_settings WHERE key = ?", (key,)
        )
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Insert or update a setting."""
        self._execute(
            "INSERT OR REPLACE INTO app_settings (key, value, updated_at) "
            "VALUES (?, ?, datetime('now', 'localtime'))",
            (key, value),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_schema(self) -> None:
        """Execute schema.sql to ensure all tables exist."""
        schema_path = DATA_DIR / "schema.sql"
        if schema_path.exists():
            schema_sql = schema_path.read_text(encoding="utf-8")
            self._conn.executescript(schema_sql)
            self._conn.commit()

    def _execute(self, sql: str, params=None):
        if self._conn is None:
            raise RuntimeError("Database not initialized. Call .initialize() first.")
        cur = self._conn.execute(sql, params or ())
        self._conn.commit()
        return cur

    def _executemany(self, sql: str, params_list: list) -> None:
        if self._conn is None:
            raise RuntimeError("Database not initialized.")
        self._conn.executemany(sql, params_list)
        self._conn.commit()

    def _fetchone(self, sql: str, params=None):
        if self._conn is None:
            raise RuntimeError("Database not initialized.")
        return self._conn.execute(sql, params or ()).fetchone()

    def _fetchall(self, sql: str, params=None):
        if self._conn is None:
            raise RuntimeError("Database not initialized.")
        return self._conn.execute(sql, params or ()).fetchall()


# ======================================================================
# Embedding Serialization
# ======================================================================


def _serialize_embedding(embedding: np.ndarray) -> bytes:
    """Convert (512,) float32 embedding to compact bytes."""
    return embedding.astype(np.float32).tobytes()


def _deserialize_embedding(data: bytes) -> np.ndarray:
    """Recover (512,) float32 embedding from bytes, re-normalize."""
    arr = np.frombuffer(data, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr
