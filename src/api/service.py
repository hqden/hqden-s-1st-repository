import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.api import config
from src.api.schemas import PredictIn

logger = logging.getLogger(__name__)

_state: dict[str, Any] = {
    "df": None,
    "model": None,
    "importance": [],
}


def load() -> None:
    _state["df"] = None
    _state["model"] = None
    _state["importance"] = []

    features_path = Path(config.FEATURES_PATH)
    model_path = Path(config.MODEL_PATH)
    importance_path = Path(config.IMPORTANCE_PATH)

    if features_path.exists():
        _state["df"] = pd.read_parquet(features_path)
        logger.info(
            "Витрина загружена: %s (%d строк)", features_path, len(_state["df"])
        )
    else:
        logger.warning("Витрина не найдена: %s", features_path)

    if model_path.exists():
        try:
            _state["model"] = joblib.load(model_path)
            logger.info("Модель загружена: %s", model_path)
        except Exception:
            logger.exception("Не удалось загрузить модель: %s", model_path)
    else:
        logger.warning("Модель не найдена: %s", model_path)

    if importance_path.exists():
        try:
            raw = json.loads(importance_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                items = [
                    {"name": str(k), "importance": float(v)} for k, v in raw.items()
                ]
            elif isinstance(raw, list):
                items = [
                    {
                        "name": str(x.get("feature", x.get("name"))),
                        "importance": float(x["importance"]),
                    }
                    for x in raw
                ]
            else:
                items = []
            _state["importance"] = sorted(
                items, key=lambda x: x["importance"], reverse=True
            )
        except Exception:
            logger.exception(
                "Не удалось загрузить важность признаков: %s", importance_path
            )
    else:
        logger.warning("Файл важности не найден: %s", importance_path)


def model_ready() -> bool:
    return _state["model"] is not None


def health() -> dict[str, Any]:
    df = _state["df"]
    return {
        "status": "ok",
        "model_loaded": model_ready(),
        "rows": int(len(df)) if df is not None else 0,
        "model_version": config.MODEL_VERSION,
    }


def group_stats(name: str) -> dict[str, Any] | None:
    df = _state["df"]
    if df is None or config.GROUP_COL not in df.columns:
        return None

    sub = df[df[config.GROUP_COL].astype(str).str.lower() == name.lower()]
    if sub.empty:
        return None

    if config.TARGET_COL in sub.columns:
        target = pd.to_numeric(sub[config.TARGET_COL], errors="coerce")
        median_val = None if target.dropna().empty else float(target.median())
        mean_val = None if target.dropna().empty else float(target.mean())
    else:
        median_val = None
        mean_val = None

    missing_share = float(sub.isna().mean().mean())
    return {
        "group": name,
        "count": int(len(sub)),
        "median_target": median_val,
        "mean_target": mean_val,
        "missing_share": missing_share,
    }


def top_features(limit: int = 10) -> dict[str, Any]:
    return {"features": _state["importance"][:limit]}


def _build_features_row(item: PredictIn) -> pd.DataFrame:
    raw = pd.DataFrame([item.model_dump()])
    raw["created_at"] = pd.to_datetime(raw["created_at"])
    raw["month"] = raw["created_at"].dt.month
    raw["day_of_week"] = raw["created_at"].dt.dayofweek
    raw["text_len"] = raw["text"].str.len()
    return raw


def predict(item: PredictIn) -> dict[str, Any]:
    model = _state["model"]
    features_df = _build_features_row(item)
    pred = model.predict(features_df)
    return {
        "prediction": float(pred[0]),
        "model_version": config.MODEL_VERSION,
    }
