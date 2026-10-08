
import pytest
 
from src import config
 
 
def test_validate_config_passes():
    config.validate_config()
 
 
def test_rank_weights_sum_to_one():
    assert sum(config.RANK_WEIGHTS.values()) == pytest.approx(1.0)
 
 
def test_hue_bins_cover_every_opencv_hue_once():
    seen = []
    for _, lo, hi in config.HUE_BINS:
        seen.extend(range(lo, hi + 1))
    assert sorted(seen) == list(range(180))
 
 
def test_valid_colors_include_chromatic_and_achromatic():
    assert {"red", "blue", "green", "white", "gray", "black"} <= config.VALID_COLORS
 
 
def test_class_map_is_consistent():
    assert config.VALID_CLASSES == set(config.COCO_ID_TO_CLASS.values())
    assert config.DETECT_CLASS_IDS == sorted(config.COCO_ID_TO_CLASS)
    for group in config.CLASS_GROUPS.values():
        assert group <= config.VALID_CLASSES
 
 
def test_statuses():
    assert config.VALID_STATUSES == {"ok", "clarify", "not_found"}
 
 
def test_to_rel_returns_posix_relative_string():
    rel = config.to_rel(config.FRAMES_DIR / "CAM01" / "1.0.jpg")
    assert rel == "data/frames/CAM01/1.0.jpg"
    assert "\\" not in rel
 
 
def test_rel_roundtrip():
    original = config.VIDEOS_DIR / "CAM01.mp4"
    assert config.from_rel(config.to_rel(original)) == original
 
 
def test_to_rel_rejects_paths_outside_root(tmp_path):
    with pytest.raises(ValueError):
        config.to_rel(tmp_path / "x.mp4")
 
 
def test_from_rel_rejects_absolute_paths(tmp_path):
    with pytest.raises(ValueError):
        config.from_rel(str(tmp_path / "x.mp4"))
 
 
def test_frame_path_with_and_without_track_id():
    assert config.frame_path("CAM02", 516.94).name == "516.9.jpg"
    assert config.frame_path("CAM02", 516.94, track_id=17).name == "516.9_t17.jpg"
    assert config.frame_path("CAM02", 516.94).parent.name == "CAM02"
 
 
def test_clip_path():
    assert config.clip_path(42).name == "event_42.mp4"
 
 
def test_ensure_dirs_creates_missing_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "VIDEOS_DIR", tmp_path / "data" / "videos")
    monkeypatch.setattr(config, "FRAMES_DIR", tmp_path / "data" / "frames")
    monkeypatch.setattr(config, "CLIPS_DIR", tmp_path / "data" / "clips")
    config.ensure_dirs()
    assert (tmp_path / "data" / "videos").is_dir()
    assert (tmp_path / "data" / "frames").is_dir()
    assert (tmp_path / "data" / "clips").is_dir()
    config.ensure_dirs()  # idempotent
 
 
def test_get_device_is_known_value():
    assert config.get_device() in {"cuda", "mps", "cpu"}
    assert config.yolo_device() in {"0", "mps", "cpu"}
 
 
def test_validate_config_catches_bad_weights(monkeypatch):
    monkeypatch.setattr(config, "RANK_WEIGHTS", {"conf": 0.9, "color_match": 0.2})
    with pytest.raises(ValueError):
        config.validate_config()
 
 
def test_validate_config_catches_hue_gap(monkeypatch):
    monkeypatch.setattr(config, "HUE_BINS", [("red", 0, 9), ("blue", 20, 179)])
    with pytest.raises(ValueError):
        config.validate_config()