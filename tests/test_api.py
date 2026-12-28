import json
import pytest
from config import DEFAULT_CONFIG
from manager import CameraManager
from web_dashboard import create_app


@pytest.fixture
def client():
    manager = CameraManager(DEFAULT_CONFIG)
    app = create_app(manager, DEFAULT_CONFIG)
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, manager


def test_index_route(client):
    c, manager = client
    response = c.get("/")
    assert response.status_code == 200
    assert b"Surveillance HUD" in response.data


def test_api_status(client):
    c, manager = client
    response = c.get("/api/status")
    assert response.status_code == 200
    data = json.loads(response.data)
    assert "cameras" in data
    assert "timestamp" in data
    assert "laptop" in data["cameras"]
    assert "s24" in data["cameras"]
    assert "ir" in data["cameras"]


def test_api_night_mode(client):
    c, manager = client
    response = c.post(
        "/api/night_mode",
        data=json.dumps({"camera_id": "ir", "mode": "THERMAL_IRONBOW"}),
        content_type="application/json",
    )
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data["status"] == "ok"
    assert data["mode"] == "THERMAL_IRONBOW"


def test_api_rescan(client):
    c, manager = client
    response = c.post("/api/rescan")
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data["status"] == "ok"
    assert "system_status" in data
    assert "cameras" in data["system_status"]
