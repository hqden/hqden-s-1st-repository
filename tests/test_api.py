from fastapi.testclient import TestClient

from src.api.main import app

VALID = {
    "start": "2016-02-08T05:46:00",
    "latitude": 39.865147,
    "longitude": -84.058723,
    "temperature": 36.9,
    "visibility": 10,
    "description": "Right lane blocked due to accident on I-70 East",
}


def test_health(api_env):
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["model_loaded"] is True
    assert data["rows"] == 5


def test_group_stats(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/OH/stats")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 5
    assert "median_target" in data
    assert "mean_target" in data
    assert "missing_share" in data


def test_group_unknown(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/ZZ/stats")
    assert response.status_code == 404


def test_top_limit(api_env):
    with TestClient(app) as client:
        response = client.get("/features/top?limit=3")
    assert response.status_code == 200
    assert len(response.json()["features"]) == 3


def test_predict_ok(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)


def test_predict_invalid(api_env):
    with TestClient(app) as client:
        bad = {**VALID, "visibility": -5}
        response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_no_model(api_env_no_model):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 503
