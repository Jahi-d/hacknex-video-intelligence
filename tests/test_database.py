from src import database


def test_init_db_creates_tables(temp_db):
    with database.get_connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            )
        }

    assert {
        "videos",
        "detections",
        "events",
        "location_memory",
    } <= tables


def test_init_db_is_idempotent(temp_db):
    database.init_db()
    database.init_db()

    with database.get_connection() as conn:
        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchone()[0]

    assert count >= 4


def test_upsert_and_get_video(temp_db):
    video = {
        "video_id": "VID01",
        "camera_id": "CAM01",
        "video_path": "data/videos/cam01.mp4",
        "fps": 23.97,
        "duration": 24.36,
        "width": 1280,
        "height": 720,
        "time_offset": 0.0,
    }

    database.upsert_video(video)

    result = database.get_video("VID01")

    assert result is not None
    assert result["camera_id"] == "CAM01"
    assert result["video_path"] == "data/videos/cam01.mp4"


def test_list_videos(temp_db):
    database.upsert_video(
        {
            "video_id": "VID01",
            "camera_id": "CAM01",
            "video_path": "data/videos/cam01.mp4",
            "fps": 23.97,
            "duration": 24.36,
            "width": 1280,
            "height": 720,
        }
    )

    videos = database.list_videos()

    assert len(videos) == 1
    assert videos[0]["video_id"] == "VID01"