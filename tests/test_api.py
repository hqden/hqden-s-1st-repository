from fastapi.testclient import TestClient

from src.api.main import app

VALID = {
    "city": "москва",
    "created_at": "2024-03-01",
    "area": 42.0,
    "text": "светлая квартира",
}


def test_health(api_env):
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["model_loaded"] is True
    assert data["rows"] == 60


def test_group_stats(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/москва/stats")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] > 0
    assert "median_target" in data
    assert "mean_target" in data
    assert "missing_share" in data


def test_group_unknown(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/несуществующий_город/stats")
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
    assert isinstance(response.json()["prediction"], float)


def test_predict_invalid(api_env):
    with TestClient(app) as client:
        bad = {**VALID, "area": -5}
        response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_no_model(api_env_no_model):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 503
