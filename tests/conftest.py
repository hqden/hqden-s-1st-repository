import pandas as pd
import pytest

from src.api import config
from src.train_api import train


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    train(pd.read_csv("tests/preview.csv"), tmp_path, True)
    for name, file in [
        ("MODEL_PATH", "incident.joblib"),
        ("FEATURES_PATH", "groups.parquet"),
        ("IMPORTANCE_PATH", "weights.json"),
    ]:
        monkeypatch.setattr(config, name, tmp_path / file)
    monkeypatch.setattr(config, "MODEL_VERSION", "demo-5")
    return tmp_path


@pytest.fixture
def api_env_no_model(api_env, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", api_env / "missing.joblib")
    return api_env
