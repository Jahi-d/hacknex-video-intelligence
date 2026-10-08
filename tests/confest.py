import pytest

from src import config
from src import database


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "test_events.db"

    monkeypatch.setattr(config, "DB_PATH", db_path)

    database.init_db()

    return db_path