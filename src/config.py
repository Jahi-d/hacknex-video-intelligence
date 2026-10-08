"""Central configuration for the whole project (HNX26EPS05).

Rules
-----
* Every path, threshold and tunable lives here, nowhere else.
* This module imports NOTHING from other ``src`` modules (no circular imports).
* Other modules should read values at call time, e.g. ``from src import config``
  then ``config.DB_PATH``, NOT ``from src.config import DB_PATH``. That lets
  tests monkeypatch ``config.DB_PATH`` to a temporary file.
* Paths stored in the database are RELATIVE to ROOT and use forward slashes.
  Use ``to_rel`` / ``from_rel`` at the boundaries so Mac and Windows agree.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parent.parent

CONFIGS_DIR: Path = ROOT / "configs"
DATA_DIR: Path = ROOT / "data"
VIDEOS_DIR: Path = DATA_DIR / "videos"
ANNOTATIONS_DIR: Path = DATA_DIR / "annotations"   # VIRAT files, evaluation ONLY
GOLDEN_DIR: Path = DATA_DIR / "golden"
FRAMES_DIR: Path = DATA_DIR / "frames"
CLIPS_DIR: Path = DATA_DIR / "clips"
DOCS_DIR: Path = ROOT / "docs"

DB_PATH: Path = DATA_DIR / "events.db"
CAMERAS_JSON: Path = CONFIGS_DIR / "cameras.json"
GOLDEN_QUERIES_PATH: Path = GOLDEN_DIR / "golden_queries.json"
METRICS_PATH: Path = DOCS_DIR / "metrics.md"

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")

# ---------------------------------------------------------------------------
# 2. Video / frame sampling
# ---------------------------------------------------------------------------
# Sampling rate used for detection + tracking. ByteTrack links boxes between
# consecutive sampled frames, so too low a value fragments track IDs.
SAMPLE_FPS: float = 8.0

# Used when a camera has no entry in cameras.json. VIRAT has no real clock,
# so displayed wall-clock times are SIMULATED from this offset (seconds
# since midnight). Say so in the UI and in the demo.
DEFAULT_TIME_OFFSET_SEC: float = 0.0
TIME_DISPLAY_FORMAT: str = "%H:%M:%S"
TIME_IS_SIMULATED: bool = True

# ---------------------------------------------------------------------------
# 3. Detection + tracking (detect.py, Nafeel)
# ---------------------------------------------------------------------------
YOLO_MODEL: str = "yolov8s.pt"      # "yolov8n.pt" is faster but weaker on small objects
DETECT_IMGSZ: int = 960             # try 1280 if distant objects are missed
CONF_THRESHOLD: float = 0.25
NMS_IOU_THRESHOLD: float = 0.7
TRACKER_CONFIG: str = "bytetrack.yaml"   # or "botsort.yaml"

# COCO class id -> our class name. This dict is the single source of truth
# for which classes are indexed. Bags are merged into one "bag" class.
COCO_ID_TO_CLASS: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    24: "bag",   # backpack
    26: "bag",   # handbag
    28: "bag",   # suitcase
}
DETECT_CLASS_IDS: list[int] = sorted(COCO_ID_TO_CLASS)
VALID_CLASSES: frozenset[str] = frozenset(COCO_ID_TO_CLASS.values())

# Query-side grouping: "vehicle" in a question matches any of these classes.
CLASS_GROUPS: dict[str, frozenset[str]] = {
    "vehicle": frozenset({"car", "truck", "bus", "motorcycle"}),
}

# ---------------------------------------------------------------------------
# 4. Temporal grouping: detections -> events
# ---------------------------------------------------------------------------
TRACK_GAP_SEC: float = 2.0          # close a track after this long unseen
MIN_EVENT_SEC: float = 0.5          # drop events shorter than this
MIN_TRACK_DETECTIONS: int = 3       # drop tracks seen in fewer sampled frames
MERGE_GAP_SEC: float = 1.0          # merge fragmented tracks within this gap...
MERGE_IOU: float = 0.3              # ...if same camera, same class, boxes overlap

# ---------------------------------------------------------------------------
# 5. Color estimation (HSV, OpenCV hue range is 0-179)
# ---------------------------------------------------------------------------
# Crop of the bbox used for color, as fractions (x0, x1, y0, y1). Central-upper
# region avoids wheels, road and shadows.
COLOR_CROP: tuple[float, float, float, float] = (0.2, 0.8, 0.2, 0.6)
COLOR_MIN_SATURATION: int = 40      # below this a pixel is achromatic
COLOR_MIN_VALUE: int = 40           # below this a pixel is black
COLOR_WHITE_MIN_VALUE: int = 170    # achromatic and at least this bright -> white
COLOR_BLACK_MAX_VALUE: int = 70     # achromatic and at most this bright -> black
COLOR_MIN_PIXELS: int = 30          # crops smaller than this -> color None
COLOR_VOTE_MIN_SHARE: float = 0.4   # winning color needs this share, else None

# (name, hue_lo, hue_hi) inclusive. Red appears twice because hue wraps.
HUE_BINS: list[tuple[str, int, int]] = [
    ("red", 0, 9),
    ("orange", 10, 21),
    ("yellow", 22, 34),
    ("green", 35, 84),
    ("blue", 85, 129),
    ("purple", 130, 169),
    ("red", 170, 179),
]
ACHROMATIC_COLORS: frozenset[str] = frozenset({"white", "gray", "black"})
VALID_COLORS: frozenset[str] = frozenset(
    {name for name, _, _ in HUE_BINS} | ACHROMATIC_COLORS
)

# ---------------------------------------------------------------------------
# 6. Best evidence frame
# ---------------------------------------------------------------------------
BEST_FRAME_EDGE_MARGIN_PX: int = 5  # penalise boxes touching the frame edge
BEST_FRAME_DRAW_BBOX: bool = True
JPEG_QUALITY: int = 90

# ---------------------------------------------------------------------------
# 7. Attributes (attrs_json)
# ---------------------------------------------------------------------------
BAG_OVERLAP_MIN_RATIO: float = 0.3  # share of the bag box inside the person box
BAG_OVERLAP_MIN_FRAMES: int = 3     # sampled frames with overlap -> carrying_bag
DIRECTION_MIN_DISPLACEMENT: float = 0.10  # fraction of frame size to count as moving

# ---------------------------------------------------------------------------
# 8. Evidence clips (clips.py, FFmpeg)
# ---------------------------------------------------------------------------
FFMPEG_BIN: str = "ffmpeg"
CLIP_PAD_SEC: float = 2.0
CLIP_MAX_SEC: float = 30.0
CLIP_VCODEC: str = "libx264"
CLIP_PIX_FMT: str = "yuv420p"       # required for browser playback
CLIP_CRF: int = 23
CLIP_PRESET: str = "veryfast"
FFMPEG_TIMEOUT_SEC: int = 120

# ---------------------------------------------------------------------------
# 9. Search (search.py, Singdha)
# ---------------------------------------------------------------------------
STATUS_OK: str = "ok"
STATUS_CLARIFY: str = "clarify"
STATUS_NOT_FOUND: str = "not_found"
VALID_STATUSES: frozenset[str] = frozenset(
    {STATUS_OK, STATUS_CLARIFY, STATUS_NOT_FOUND}
)
NO_EVIDENCE_MESSAGE: str = "No sufficient evidence found."

SEARCH_TOP_K: int = 5
SEARCH_MIN_CONF: float = 0.30
SEARCH_DB_LIMIT: int = 200

# Ranking weights; must sum to 1.0 (checked by validate_config).
RANK_WEIGHTS: dict[str, float] = {"conf": 0.6, "color_match": 0.2, "time": 0.2}

# "Last hour" needs a reference clock. None -> use the latest end time across
# all registered videos (time_offset + duration). Set a number to override.
NOW_OVERRIDE_SEC: float | None = None

# ---------------------------------------------------------------------------
# 10. Evaluation (evaluate.py)
# ---------------------------------------------------------------------------
EVAL_TIME_TOLERANCE_SEC: float = 2.0
EVAL_TOP_K: tuple[int, ...] = (1, 3)
EVAL_CONFIGS: tuple[str, ...] = (
    "A_baseline",   # class only
    "B_color",      # + color
    "C_grouping",   # + track-based events
    "D_attrs",      # + direction / bag attributes
)

# ---------------------------------------------------------------------------
# 11. Helpers
# ---------------------------------------------------------------------------
def to_rel(path: Path | str) -> str:
    """Absolute or relative path under ROOT -> POSIX-style relative string."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside the project root: {path}") from exc


def from_rel(rel: str) -> Path:
    """Relative string from the database -> absolute Path under ROOT."""
    p = Path(rel)
    if p.is_absolute():
        raise ValueError(f"Expected a relative path, got: {rel}")
    return ROOT / p


def frame_path(camera_id: str, ts_sec: float, track_id: int | None = None) -> Path:
    """Where an evidence frame is saved. Track id avoids same-second collisions."""
    suffix = f"_t{track_id}" if track_id is not None else ""
    return FRAMES_DIR / camera_id / f"{ts_sec:.1f}{suffix}.jpg"


def clip_path(event_id: int) -> Path:
    """Where the cached evidence clip for an event is saved."""
    return CLIPS_DIR / f"event_{event_id}.mp4"


def _managed_dirs() -> list[Path]:
    return [
        CONFIGS_DIR, DATA_DIR, VIDEOS_DIR, ANNOTATIONS_DIR, GOLDEN_DIR,
        FRAMES_DIR, CLIPS_DIR, DOCS_DIR,
    ]


def ensure_dirs() -> None:
    """Create every managed directory (safe to call repeatedly)."""
    for d in _managed_dirs():
        d.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """cuda if available, else mps, else cpu. Never hardcodes a GPU."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def yolo_device() -> str:
    """Device string in the form Ultralytics accepts ('0' for the first CUDA GPU)."""
    device = get_device()
    return "0" if device == "cuda" else device


def validate_config() -> None:
    """Fail fast on inconsistent settings. Raises ValueError."""
    if abs(sum(RANK_WEIGHTS.values()) - 1.0) > 1e-9:
        raise ValueError("RANK_WEIGHTS must sum to 1.0")
    if SAMPLE_FPS <= 0:
        raise ValueError("SAMPLE_FPS must be positive")
    if not 0.0 <= CONF_THRESHOLD <= 1.0:
        raise ValueError("CONF_THRESHOLD must be within [0, 1]")
    x0, x1, y0, y1 = COLOR_CROP
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("COLOR_CROP must satisfy 0 <= lo < hi <= 1 on both axes")
    covered = sorted((lo, hi) for _, lo, hi in HUE_BINS)
    if covered[0][0] != 0 or covered[-1][1] != 179:
        raise ValueError("HUE_BINS must cover hue 0..179")
    for (_, prev_hi), (next_lo, _) in zip(covered, covered[1:]):
        if next_lo != prev_hi + 1:
            raise ValueError("HUE_BINS must be contiguous with no overlaps")
    if CLIP_PAD_SEC < 0 or CLIP_MAX_SEC <= 0:
        raise ValueError("Clip durations must be positive")


validate_config()
ensure_dirs()