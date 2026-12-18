import os
from pathlib import Path

FEATURES_PATH = Path(os.getenv("FEATURES_PATH", "data/processed/features.parquet"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/regressor.joblib"))
IMPORTANCE_PATH = Path(os.getenv("IMPORTANCE_PATH", "models/importance.json"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0")

GROUP_COL = os.getenv("GROUP_COL", "city")
TARGET_COL = os.getenv("TARGET_COL", "price")
