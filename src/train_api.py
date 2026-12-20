"""Train an independent compact classifier. Demo data are never used by default."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

from src.features import incident_features


def train(raw, root, demo=False):
    d = raw.rename(
        columns={
            "Start_Time": "start",
            "Start_Lat": "latitude",
            "Start_Lng": "longitude",
            "Temperature(F)": "temperature",
            "Visibility(mi)": "visibility",
            "Description": "description",
        }
    )
    d["start"] = pd.to_datetime(d.start, format="mixed", errors="coerce")
    d = d.dropna(
        subset=[
            "start",
            "latitude",
            "longitude",
            "temperature",
            "visibility",
            "description",
            "Severity",
            "State",
        ]
    ).sort_values("start")
    X = incident_features(d)
    y = (d.Severity >= 3).astype(int)
    n = len(d) if demo else int(len(d) * 0.8)
    if not demo:
        n = int((d.start < d.start.iloc[n]).sum()) if n else 0
    if not demo and (n < 100 or y.iloc[:n].nunique() != 2):
        raise ValueError("Недостаточно данных для обучения")
    model = RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42).fit(
        X.iloc[:n], y.iloc[:n]
    )
    if not demo:
        pred = model.predict(X.iloc[n:])
        test = y.iloc[n:]
        metrics = dict(
            train=n,
            test=len(test),
            excluded=len(raw) - len(d),
            cutoff=str(d.start.iloc[n]),
            macro_f1=f1_score(test, pred, average="macro"),
            baseline=f1_score(
                test, [int(y.iloc[:n].mode()[0])] * len(test), average="macro"
            ),
            matrix=confusion_matrix(test, pred).tolist(),
        )
        print(metrics)
        root.mkdir(exist_ok=True, parents=True)
        (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
    root.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, root / "incident.joblib")
    d[["State", "Distance(mi)", "Severity"]].to_parquet(
        root / "groups.parquet", index=False
    )
    (root / "weights.json").write_text(
        json.dumps(dict(zip(X.columns, model.feature_importances_.tolist())))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    demo = parser.parse_args().demo
    data = (
        pd.read_csv("tests/preview.csv")
        if demo
        else pd.read_parquet(
            "data/interim/sample_clean.parquet",
            columns=[
                "State",
                "Distance(mi)",
                "Severity",
                "Start_Time",
                "Start_Lat",
                "Start_Lng",
                "Temperature(F)",
                "Visibility(mi)",
                "Description",
            ],
        ).head(200000)
    )
    train(data, Path("models/demo" if demo else "models"), demo)
