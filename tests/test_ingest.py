from pathlib import Path

import cv2
import numpy as np
import pytest

from src import database
from src.ingest import iter_frames, probe_video, register_video


def make_test_video(path: Path, fps: float = 10.0, frames: int = 20):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 240),
    )

    for i in range(frames):
        frame = np.full((240, 320, 3), i, dtype=np.uint8)
        writer.write(frame)

    writer.release()


def test_probe_video(tmp_path):
    video = tmp_path / "test.mp4"
    make_test_video(video, fps=10.0, frames=20)

    info = probe_video(video)

    assert info["fps"] > 0
    assert info["width"] == 320
    assert info["height"] == 240
    assert info["duration"] > 0


def test_probe_video_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe_video(tmp_path / "missing.mp4")


def test_iter_frames(tmp_path):
    video = tmp_path / "test.mp4"
    make_test_video(video, fps=10.0, frames=20)

    sampled = list(iter_frames(video, target_fps=5.0))

    assert len(sampled) >= 8
    assert len(sampled) <= 11

    frame_idx, ts_sec, frame = sampled[0]

    assert frame_idx == 0
    assert ts_sec == pytest.approx(0.0)
    assert frame.shape == (240, 320, 3)


def test_iter_frames_invalid_fps(tmp_path):
    video = tmp_path / "test.mp4"
    make_test_video(video)

    with pytest.raises(ValueError):
        list(iter_frames(video, target_fps=0))


def test_register_video(tmp_path, monkeypatch):
    video = Path("data") / "videos" / "test_ingest.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)

    make_test_video(video)

    db_path = tmp_path / "test.db"
    monkeypatch.setattr("src.config.DB_PATH", db_path)

    database.init_db()

    video_id = register_video(video, "CAM01", time_offset=10.0)

    assert video_id == "CAM01_test_ingest"

    row = database.get_video(video_id)

    assert row is not None
    assert row["camera_id"] == "CAM01"
    assert row["fps"] > 0
    assert row["time_offset"] == 10.0