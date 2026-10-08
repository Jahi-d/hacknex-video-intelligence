import pytest

from src.models import Detection, Event, SearchResult


def test_event_defaults():
    event = Event(
        "VID01",
        "CAM01",
        "car",
        "red",
        0.93,
        10.0,
        12.0,
        "data/frames/CAM01/10.0_t1.jpg",
        "[1, 2, 3, 4]",
    )

    assert event.track_id is None
    assert event.event_id is None
    assert event.attrs_json == "{}"


def test_detection_defaults():
    det = Detection(
        "VID01",
        "CAM01",
        8,
        1.0,
        "person",
        0.8,
        1,
        2,
        10,
        20,
    )

    assert det.track_id is None
    assert det.color is None
    assert det.det_id is None


def test_search_result():
    result = SearchResult(
        42,
        "CAM01",
        11.0,
        10.0,
        12.0,
        0.9,
        "frame.jpg",
    )

    assert result.wall_clock is None


@pytest.mark.parametrize("cls", ["plane", "dog", "unknown"])
def test_invalid_class(cls):
    with pytest.raises(ValueError):
        Detection(
            "VID01",
            "CAM01",
            0,
            0.0,
            cls,
            0.8,
            0,
            0,
            1,
            1,
        )


def test_invalid_color():
    with pytest.raises(ValueError):
        Event(
            "VID01",
            "CAM01",
            "car",
            "pinkish",
            0.8,
            1,
            2,
            "frame.jpg",
            "[]",
        )


@pytest.mark.parametrize("conf", [-0.01, 1.01])
def test_invalid_confidence(conf):
    with pytest.raises(ValueError):
        Detection(
            "VID01",
            "CAM01",
            0,
            0.0,
            "car",
            conf,
            0,
            0,
            1,
            1,
        )


def test_event_time_order():
    with pytest.raises(ValueError):
        Event(
            "VID01",
            "CAM01",
            "car",
            None,
            0.8,
            5,
            4,
            "frame.jpg",
            "[]",
        )


def test_search_result_timestamp_must_be_inside_interval():
    with pytest.raises(ValueError):
        SearchResult(
            1,
            "CAM01",
            20,
            10,
            12,
            0.8,
            "frame.jpg",
        )


def test_event_json_fields_must_be_valid_json():
    with pytest.raises(ValueError):
        Event(
            "VID01",
            "CAM01",
            "car",
            None,
            0.8,
            1,
            2,
            "frame.jpg",
            "not-json",
        )