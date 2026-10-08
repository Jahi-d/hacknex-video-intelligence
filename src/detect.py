from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ultralytics import YOLO

from src import config
from src.ingest import iter_frames
from src.models import Detection


def _load_model() -> YOLO:
    """Load the configured YOLO model."""
    model = YOLO(config.YOLO_MODEL)
    return model


def _detect_and_track(
    video_path: Path,
    camera_id: str,
    video_id: str,
) -> Iterator[Detection]:
    """Run YOLO detection + ByteTrack on sampled video frames."""

    model = _load_model()

    for frame_idx, ts_sec, frame in iter_frames(
        video_path,
        target_fps=config.SAMPLE_FPS,
    ):
        results = model.track(
            source=frame,
            persist=True,
            tracker=config.TRACKER,
            conf=config.CONF_THRESHOLD,
            imgsz=config.DETECT_IMGSZ,
            device=config.yolo_device(),
            verbose=False,
        )

        if not results:
            continue

        result = results[0]

        if result.boxes is None:
            continue

        boxes = result.boxes

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())

            cls_name = model.names.get(cls_id, str(cls_id))

            if cls_name not in config.VALID_CLASSES:
                continue

            x1, y1, x2, y2 = boxes.xyxy[i].tolist()

            track_id = None

            if boxes.id is not None:
                track_id = int(boxes.id[i].item())

            yield Detection(
                video_id=video_id,
                camera_id=camera_id,
                frame_idx=frame_idx,
                ts_sec=ts_sec,
                cls=cls_name,
                conf=conf,
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                track_id=track_id,
            )


def extract_detections(
    video_path: Path,
    camera_id: str,
    video_id: str,
) -> list[Detection]:
    """Extract tracked detections from a video."""
    return list(
        _detect_and_track(
            video_path=video_path,
            camera_id=camera_id,
            video_id=video_id,
        )
    )