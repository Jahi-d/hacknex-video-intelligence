from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src import config
from src import database


def probe_video(path: Path) -> dict:
    """Read basic metadata from a video file.

    Returns:
        {
            "fps": float,
            "duration": float,
            "width": int,
            "height": int,
        }

    Raises:
        FileNotFoundError: if the video does not exist.
        ValueError: if OpenCV cannot open the video or FPS is invalid.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))

    try:
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0:
            raise ValueError(f"Invalid FPS ({fps}) for video: {path}")

        duration = frame_count / fps if frame_count > 0 else 0.0

        return {
            "fps": fps,
            "duration": duration,
            "width": width,
            "height": height,
        }

    finally:
        cap.release()


def register_video(
    path: Path,
    camera_id: str,
    time_offset: float = 0.0,
) -> str:
    """Probe a video and register it in the videos table."""
    path = Path(path)

    metadata = probe_video(path)

    video_id = f"{camera_id}_{path.stem}"

    video = {
        "video_id": video_id,
        "camera_id": camera_id,
        "video_path": config.to_rel(path),
        "fps": metadata["fps"],
        "duration": metadata["duration"],
        "width": metadata["width"],
        "height": metadata["height"],
        "time_offset": float(time_offset),
    }

    return database.upsert_video(video)


def iter_frames(
    path: Path,
    target_fps: float,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield sampled frames from a video.

    Yields:
        (frame_idx, ts_sec, frame)

    frame_idx is the original frame index in the source video.
    ts_sec is calculated from the native video FPS.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    if target_fps <= 0:
        raise ValueError("target_fps must be greater than 0")

    cap = cv2.VideoCapture(str(path))

    try:
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {path}")

        native_fps = float(cap.get(cv2.CAP_PROP_FPS))

        if native_fps <= 0:
            raise ValueError(f"Invalid FPS ({native_fps}) for video: {path}")

        sample_interval = 1.0 / target_fps
        next_sample_ts = 0.0
        frame_idx = 0

        while True:
            grabbed = cap.grab()

            if not grabbed:
                break

            ts_sec = frame_idx / native_fps

            if ts_sec + 1e-9 >= next_sample_ts:
                success, frame = cap.retrieve()

                if not success or frame is None:
                    break

                yield frame_idx, ts_sec, frame

                next_sample_ts += sample_interval

            frame_idx += 1

    finally:
        cap.release()