import os
import pytest
from fastapi.testclient import TestClient

# Point IMAGE_ROOT at a temp fixture directory
@pytest.fixture(autouse=True)
def image_root(tmp_path, monkeypatch):
    # Layout: {root}/cam1/2024/01/15/  and  {root}/cam2/2024/02/01/
    (tmp_path / "cam1" / "2024" / "01" / "15").mkdir(parents=True)
    (tmp_path / "cam2" / "2024" / "02" / "01").mkdir(parents=True)
    # Add some image files for cam1/2024/01/15
    (tmp_path / "cam1" / "2024" / "01" / "15" / "20240115_120000.jpg").write_bytes(b"fake")
    (tmp_path / "cam1" / "2024" / "01" / "15" / "startup_20240115_060000.jpg").write_bytes(b"fake")
    (tmp_path / "cam1" / "2024" / "01" / "15" / "20240115_110000.jpg").write_bytes(b"fake")
    monkeypatch.setenv("IMAGE_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture()
def client(image_root):
    # Import after env var is set
    import importlib, website.main as m
    importlib.reload(m)
    return TestClient(m.app)


def test_cameras(client):
    r = client.get("/api/cameras")
    assert r.status_code == 200
    assert r.json() == ["cam1", "cam2"]


def test_years(client):
    r = client.get("/api/years?camera=cam1")
    assert r.status_code == 200
    assert r.json() == ["2024"]


def test_years_missing_camera(client):
    r = client.get("/api/years?camera=nope")
    assert r.status_code == 404


def test_months(client):
    r = client.get("/api/months?camera=cam1&year=2024")
    assert r.status_code == 200
    assert r.json() == ["01"]


def test_days(client):
    r = client.get("/api/days?camera=cam1&year=2024&month=01")
    assert r.status_code == 200
    assert r.json() == ["15"]


def test_images_desc(client):
    r = client.get("/api/images?camera=cam1&year=2024&month=01&day=15&sort=desc&page=1")
    assert r.status_code == 200
    data = r.json()
    assert data["total_pages"] == 1
    assert data["page"] == 1
    names = [img["filename"] for img in data["images"]]
    # desc order: newest first — 120000 before 110000 before startup_060000
    assert names[0] == "20240115_120000.jpg"
    assert names[-1] == "startup_20240115_060000.jpg"


def test_images_asc(client):
    r = client.get("/api/images?camera=cam1&year=2024&month=01&day=15&sort=asc&page=1")
    assert r.status_code == 200
    data = r.json()
    names = [img["filename"] for img in data["images"]]
    assert names[0] == "startup_20240115_060000.jpg"
    assert names[-1] == "20240115_120000.jpg"


def test_images_startup_badge(client):
    r = client.get("/api/images?camera=cam1&year=2024&month=01&day=15&sort=desc&page=1")
    data = r.json()
    startup = next(img for img in data["images"] if img["filename"].startswith("startup_"))
    assert startup["is_startup"] is True
    normal = next(img for img in data["images"] if not img["filename"].startswith("startup_"))
    assert normal["is_startup"] is False


def test_serve_image(client, image_root):
    r = client.get("/images/cam1/2024/01/15/20240115_120000.jpg")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/")


def test_serve_image_not_found(client):
    r = client.get("/images/cam1/2024/01/15/nope.jpg")
    assert r.status_code == 404


def test_images_timestamp_eastern_standard(client):
    # 2024-01-15 12:00:00 UTC == 07:00:00 EST (UTC-5)
    r = client.get("/api/images?camera=cam1&year=2024&month=01&day=15&sort=desc")
    ts = {i["filename"]: i["timestamp"] for i in r.json()["images"]}
    assert ts["20240115_120000.jpg"] == "2024-01-15 07:00:00 EST"
    # Crosses midnight: 06:00 UTC == 01:00 EST same day
    assert ts["startup_20240115_060000.jpg"] == "2024-01-15 01:00:00 EST"


def test_images_timestamp_eastern_daylight(client, image_root):
    d = image_root / "cam1" / "2024" / "07" / "04"
    d.mkdir(parents=True)
    (d / "20240704_020000.jpg").write_bytes(b"fake")
    r = client.get("/api/images?camera=cam1&year=2024&month=07&day=04")
    # 02:00 UTC == 22:00 EDT on the previous day (UTC-4)
    assert r.json()["images"][0]["timestamp"] == "2024-07-03 22:00:00 EDT"


def test_sibling_dir_with_shared_prefix_rejected(client, image_root):
    # A folder beside IMAGE_ROOT whose name starts with the same text
    # (e.g. /data and /data_old) must not be reachable.
    sibling = image_root.parent / (image_root.name + "_secret")
    (sibling / "2024").mkdir(parents=True)
    r = client.get(f"/api/years?camera=../{sibling.name}")
    assert r.status_code == 400
