from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src import config
from src.models import Detection, Event


def get_connection() -> sqlite3.Connection:
    """Create a SQLite connection with the required settings."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")

    return conn


def init_db() -> None:
    """Create all project tables if they do not already exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                camera_id TEXT NOT NULL,
                video_path TEXT NOT NULL,
                fps REAL NOT NULL,
                duration REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                time_offset REAL NOT NULL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS detections (
                det_id INTEGER PRIMARY KEY,
                video_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                frame_idx INTEGER NOT NULL,
                ts_sec REAL NOT NULL,
                track_id INTEGER,
                cls TEXT NOT NULL,
                conf REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL,
                color TEXT,
                FOREIGN KEY (video_id) REFERENCES videos(video_id)
            );

            CREATE INDEX IF NOT EXISTS idx_det_video_track
            ON detections(video_id, track_id, ts_sec);

            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY,
                video_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                track_id INTEGER,
                cls TEXT NOT NULL,
                color TEXT,
                conf_max REAL NOT NULL,
                t_start REAL NOT NULL,
                t_end REAL NOT NULL,
                best_frame_path TEXT NOT NULL,
                bbox_json TEXT NOT NULL,
                attrs_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (video_id) REFERENCES videos(video_id)
            );

            CREATE INDEX IF NOT EXISTS idx_events_lookup
            ON events(cls, color, camera_id, t_start);

            CREATE TABLE IF NOT EXISTS location_memory (
                alias TEXT PRIMARY KEY,
                camera_id TEXT NOT NULL,
                region TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


def upsert_video(video: dict) -> str:
    """Insert or update a registered video."""
    required = {
        "video_id",
        "camera_id",
        "video_path",
        "fps",
        "duration",
        "width",
        "height",
    }

    missing = required - video.keys()
    if missing:
        raise ValueError(f"Missing video fields: {sorted(missing)}")

    time_offset = float(video.get("time_offset", 0.0))

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO videos (
                video_id,
                camera_id,
                video_path,
                fps,
                duration,
                width,
                height,
                time_offset
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                camera_id = excluded.camera_id,
                video_path = excluded.video_path,
                fps = excluded.fps,
                duration = excluded.duration,
                width = excluded.width,
                height = excluded.height,
                time_offset = excluded.time_offset
            """,
            (
                video["video_id"],
                video["camera_id"],
                video["video_path"],
                float(video["fps"]),
                float(video["duration"]),
                int(video["width"]),
                int(video["height"]),
                time_offset,
            ),
        )

    return str(video["video_id"])


def get_video(video_id: str) -> dict | None:
    """Return one registered video or None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()

    return dict(row) if row else None


def list_videos() -> list[dict]:
    """Return all registered videos."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM videos ORDER BY video_id"
        ).fetchall()

    return [dict(row) for row in rows]


def insert_detections(detections: list[Detection]) -> None:
    """Insert raw detections in one transaction."""
    if not detections:
        return

    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO detections (
                det_id,
                video_id,
                camera_id,
                frame_idx,
                ts_sec,
                track_id,
                cls,
                conf,
                x1,
                y1,
                x2,
                y2,
                color
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    detection.det_id,
                    detection.video_id,
                    detection.camera_id,
                    detection.frame_idx,
                    detection.ts_sec,
                    detection.track_id,
                    detection.cls,
                    detection.conf,
                    detection.x1,
                    detection.y1,
                    detection.x2,
                    detection.y2,
                    detection.color,
                )
                for detection in detections
            ],
        )


def get_detections(video_id: str) -> list[dict]:
    """Return detections for a video."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM detections
            WHERE video_id = ?
            ORDER BY frame_idx, det_id
            """,
            (video_id,),
        ).fetchall()

    return [dict(row) for row in rows]


def delete_detections_for_video(video_id: str) -> None:
    """Delete all raw detections for one video."""
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM detections WHERE video_id = ?",
            (video_id,),
        )


def delete_events_for_video(video_id: str) -> None:
    """Delete all derived events for one video."""
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM events WHERE video_id = ?",
            (video_id,),
        )


def insert_events(events: list[Event]) -> list[int]:
    """Insert events in one transaction and return their database IDs."""
    if not events:
        return []

    event_ids: list[int] = []

    with get_connection() as conn:
        for event in events:
            cursor = conn.execute(
                """
                INSERT INTO events (
                    video_id,
                    camera_id,
                    track_id,
                    cls,
                    color,
                    conf_max,
                    t_start,
                    t_end,
                    best_frame_path,
                    bbox_json,
                    attrs_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.video_id,
                    event.camera_id,
                    event.track_id,
                    event.cls,
                    event.color,
                    event.conf_max,
                    event.t_start,
                    event.t_end,
                    event.best_frame_path,
                    event.bbox_json,
                    event.attrs_json,
                ),
            )

            event_ids.append(cursor.lastrowid)

    return event_ids


def get_event(event_id: int) -> dict | None:
    """Return one event by ID."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()

    return dict(row) if row else None


def query_events(
    cls: str | None = None,
    color: str | None = None,
    camera_id: str | None = None,
    t_from: float | None = None,
    t_to: float | None = None,
    min_conf: float = 0.0,
    limit: int = 50,
) -> list[dict]:
    """Query events using optional filters."""
    conditions: list[str] = ["conf_max >= ?"]
    params: list[object] = [min_conf]

    if cls is not None:
        conditions.append("cls = ?")
        params.append(cls)

    if color is not None:
        conditions.append("color = ?")
        params.append(color)

    if camera_id is not None:
        conditions.append("camera_id = ?")
        params.append(camera_id)

    if t_from is not None:
        conditions.append("t_end >= ?")
        params.append(t_from)

    if t_to is not None:
        conditions.append("t_start <= ?")
        params.append(t_to)

    where_clause = " AND ".join(conditions)

    query = f"""
        SELECT *
        FROM events
        WHERE {where_clause}
        ORDER BY t_start
        LIMIT ?
    """

    params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    return [dict(row) for row in rows]