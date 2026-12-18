import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.api import config


def _make_sample_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    cities = rng.choice(["москва", "санкт-петербург", "прочие"], size=n)
    areas = rng.uniform(25, 120, size=n)
    months = rng.integers(1, 13, size=n)
    days = rng.integers(0, 7, size=n)
    text_len = rng.integers(10, 200, size=n)
    prices = 100_000 * areas + rng.normal(0, 200_000, size=n)
    return pd.DataFrame(
        {
            "city": cities,
            "area": areas,
            "month": months,
            "day_of_week": days,
            "text_len": text_len,
            "price": prices,
        }
    )


def _train_dummy_model(df: pd.DataFrame):
    X = df[["city", "area", "month", "day_of_week", "text_len"]]
    y = df["price"]
    pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])],
                    remainder="passthrough",
                ),
            ),
            ("reg", LinearRegression()),
        ]
    )
    pipe.fit(X, y)
    return pipe


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    df = _make_sample_df(60)
    features_path = tmp_path / "features.parquet"
    model_path = tmp_path / "model.joblib"
    importance_path = tmp_path / "importance.json"

    df.to_parquet(features_path, index=False)
    joblib.dump(_train_dummy_model(df), model_path)
    importance_path.write_text(
        json.dumps(
            {
                "area": 0.65,
                "city": 0.20,
                "month": 0.08,
                "text_len": 0.05,
                "day_of_week": 0.02,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "FEATURES_PATH", features_path)
    monkeypatch.setattr(config, "MODEL_PATH", model_path)
    monkeypatch.setattr(config, "IMPORTANCE_PATH", importance_path)
    monkeypatch.setattr(config, "MODEL_VERSION", "test-v1")
    monkeypatch.setattr(config, "GROUP_COL", "city")
    monkeypatch.setattr(config, "TARGET_COL", "price")
    return tmp_path


@pytest.fixture
def api_env_no_model(api_env, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", api_env / "missing.joblib")
    return api_env
