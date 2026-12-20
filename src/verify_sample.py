"""Recompute the service score and exercise the real API on the latest held-out row."""

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import confusion_matrix, f1_score

from src.api.main import app
from src.features import incident_features


def main():
    clean = pd.read_parquet("data/interim/sample_clean.parquet")
    assert clean.shape == (200000, 44) and clean.ID.is_unique
    d = clean.rename(
        columns={
            "Start_Time": "start",
            "Start_Lat": "latitude",
            "Start_Lng": "longitude",
            "Temperature(F)": "temperature",
            "Visibility(mi)": "visibility",
            "Description": "description",
        }
    )
    fields = [
        "start",
        "latitude",
        "longitude",
        "temperature",
        "visibility",
        "description",
    ]
    d = d.dropna(subset=fields + ["State", "Severity"]).sort_values("start")
    metrics = json.loads(Path("models/metrics.json").read_text())
    test = d.loc[d.start >= pd.Timestamp(metrics["cutoff"])]
    assert len(test) == metrics["test"] and len(d) - len(test) == metrics["train"]
    y = (test.Severity >= 3).astype(int)
    pred = joblib.load("models/incident.joblib").predict(incident_features(test))
    assert confusion_matrix(y, pred).tolist() == metrics["matrix"]
    assert abs(f1_score(y, pred, average="macro") - metrics["macro_f1"]) < 1e-10
    last = test.iloc[-1]
    payload = json.loads(last[fields].to_json(date_format="iso", double_precision=15))
    with TestClient(app) as c:
        info = c.get("/health").json()
        assert (
            info["model_loaded"]
            and info["rows"] == len(d)
            and info["model_version"] == "incident-v1"
        )
        oh = c.get("/groups/OH/stats").json()
        assert oh["count"] == int((d.State == "OH").sum())
        assert len(c.get("/features/top?limit=3").json()["features"]) == 3
        res = c.post("/predict", json=payload)
        assert res.status_code == 200 and res.json()["prediction"] == int(pred[-1])
        print(
            json.dumps(
                dict(
                    metrics=metrics,
                    health=info,
                    OH=oh,
                    ID=last.ID,
                    payload=payload,
                    actual=int(y.iloc[-1]),
                    response=res.json(),
                ),
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
