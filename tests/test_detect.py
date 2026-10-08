from pathlib import Path

from src.detect import extract_detections


def test_extract_detections_function_exists():
    assert callable(extract_detections)


def test_extract_detections_signature():
    video_path = Path("data/videos/nonexistent.mp4")

    try:
        extract_detections(
            video_path=video_path,
            camera_id="CAM01",
            video_id="CAM01_test",
        )
    except FileNotFoundError:
        pass