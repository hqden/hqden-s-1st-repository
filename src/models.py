import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SERVICE_COLS = ["ID", "Distance(mi)", "Severity"]


def load_and_split(path="data/processed/features.parquet", sample_size=30000, seed=42):
    """Загружает витрину и делит по времени 80/20."""
    df = pd.read_parquet(path)
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed)
    # Сортируем по времени для честного разбиения 80/20
    if "days_since_start" in df.columns:
        df = df.sort_values("days_since_start").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    feat_cols = [c for c in df.columns if c not in SERVICE_COLS]
    X = df[feat_cols].copy()
    for c in feat_cols:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())

    y_reg = df["Distance(mi)"].astype("float64")
    # Бинарная классификация: тяжёлая авария (Severity >= 3) vs лёгкая (< 3)
    y_clf = (df["Severity"] >= 3).astype("int8")

    split = int(len(df) * 0.8)
    return (
        X.iloc[:split],
        X.iloc[split:],
        y_reg.iloc[:split],
        y_reg.iloc[split:],
        y_clf.iloc[:split],
        y_clf.iloc[split:],
        feat_cols,
    )


def make_reg_models(feat_cols):
    prep = ColumnTransformer([("num", StandardScaler(), feat_cols)])
    return {
        "Baseline": Pipeline(
            [("prep", prep), ("m", DummyRegressor(strategy="median"))]
        ),
        "Линейная (Ridge)": Pipeline([("prep", prep), ("m", Ridge(alpha=1.0))]),
        "Деревья (RandomForest)": Pipeline(
            [
                ("prep", prep),
                (
                    "m",
                    RandomForestRegressor(
                        n_estimators=50, max_depth=12, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
    }


def make_clf_models(feat_cols):
    prep = ColumnTransformer([("num", StandardScaler(), feat_cols)])
    return {
        "Baseline": Pipeline(
            [("prep", prep), ("m", DummyClassifier(strategy="most_frequent"))]
        ),
        "Линейная (LogReg)": Pipeline(
            [("prep", prep), ("m", LogisticRegression(max_iter=500))]
        ),
        "Деревья (RandomForest)": Pipeline(
            [
                ("prep", prep),
                (
                    "m",
                    RandomForestClassifier(
                        n_estimators=50, max_depth=12, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
    }


def main():
    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te, feat_cols = load_and_split()
    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Обучаем лучшие модели (RandomForest) и сохраняем
    reg_model = make_reg_models(feat_cols)["Деревья (RandomForest)"]
    reg_model.fit(X_tr, yr_tr)
    joblib.dump(reg_model, out_dir / "regressor.joblib")

    clf_model = make_clf_models(feat_cols)["Деревья (RandomForest)"]
    clf_model.fit(X_tr, yc_tr)
    joblib.dump(clf_model, out_dir / "classifier.joblib")

    # Перестановочная важность для классификатора (топ-10)
    res = permutation_importance(
        clf_model, X_te, yc_te, n_repeats=5, random_state=42, n_jobs=-1
    )
    top = sorted(
        zip(feat_cols, res.importances_mean), key=lambda p: p[1], reverse=True
    )[:10]
    rows = [{"feature": n, "importance": float(v)} for n, v in top]
    with open(out_dir / "importance.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)

    print(
        f"Сохранены models/regressor.joblib, models/classifier.joblib, models/importance.json"
    )
    print(f"Тест MAE (reg): {mean_absolute_error(yr_te, reg_model.predict(X_te)):.4f}")
    print(
        f"Тест F1 macro (clf): {f1_score(yc_te, clf_model.predict(X_te), average='macro'):.4f}"
    )


if __name__ == "__main__":
    main()
