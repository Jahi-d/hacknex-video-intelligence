"""Frozen data contracts for the HNX26EPS05 pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json

from src import config


def _validate_confidence(value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be within [0, 1]")


def _validate_class(value: str) -> None:
    if value not in config.VALID_CLASSES:
        raise ValueError(f"invalid class: {value}")


def _validate_color(value: str | None) -> None:
    if value is not None and value not in config.VALID_COLORS:
        raise ValueError(f"invalid color: {value}")


@dataclass(frozen=True)
class Event:
    video_id: str
    camera_id: str
    cls: str
    color: str | None
    conf_max: float
    t_start: float
    t_end: float
    best_frame_path: str
    bbox_json: str
    track_id: int | None = None
    event_id: int | None = None
    attrs_json: str = "{}"

    def __post_init__(self) -> None:
        _validate_class(self.cls)
        _validate_color(self.color)
        _validate_confidence(self.conf_max)

        if self.t_start > self.t_end:
            raise ValueError("t_start must be <= t_end")

        if self.t_start < 0 or self.t_end < 0:
            raise ValueError("event times must be non-negative")

        for field_name, value in (
            ("attrs_json", self.attrs_json),
            ("bbox_json", self.bbox_json),
        ):
            try:
                json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{field_name} must contain valid JSON"
                ) from exc


@dataclass(frozen=True)
class Detection:
    video_id: str
    camera_id: str
    frame_idx: int
    ts_sec: float
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None
    color: str | None = None
    det_id: int | None = None

    def __post_init__(self) -> None:
        _validate_class(self.cls)
        _validate_color(self.color)
        _validate_confidence(self.conf)

        if self.frame_idx < 0:
            raise ValueError("frame_idx must be non-negative")

        if self.ts_sec < 0:
            raise ValueError("ts_sec must be non-negative")

        if self.x1 > self.x2 or self.y1 > self.y2:
            raise ValueError("invalid bounding box coordinates")


@dataclass(frozen=True)
class SearchResult:
    event_id: int
    camera_id: str
    timestamp: float
    t_start: float
    t_end: float
    confidence: float
    best_frame_path: str
    wall_clock: str | None = None

    def __post_init__(self) -> None:
        _validate_confidence(self.confidence)

        if self.t_start > self.t_end:
            raise ValueError("t_start must be <= t_end")

        if not self.t_start <= self.timestamp <= self.t_end:
            raise ValueError(
                "timestamp must fall within the event interval"
            )