import os
from pathlib import Path

DEMO = os.getenv("INCIDENT_DEMO") == "1"
ROOT = Path("models/demo" if DEMO else "models")
FEATURES_PATH = ROOT / "groups.parquet"
MODEL_PATH = ROOT / "incident.joblib"
IMPORTANCE_PATH = ROOT / "weights.json"
MODEL_VERSION = "demo-5" if DEMO else "incident-v1"
GROUP_COL = "State"
TARGET_COL = "Distance(mi)"
