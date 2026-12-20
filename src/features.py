import re
from collections import Counter
import numpy as np
import pandas as pd

# Регулярные выражения для сущностей в описании аварий (US Accidents)
ROUTE_RE = re.compile(
    r"\b(i-\d+|us-\d+|sr-\d+|ca-\d+|tx-\d+|fl-\d+|ny-\d+|hwy|route)\b", re.I
)
EXIT_RE = re.compile(r"\bexit\s+\d+[a-z]?\b", re.I)
MILE_RE = re.compile(r"\b(mm|milepost|mp)\s*\d+\b", re.I)

TOKEN_RE = re.compile(r"[a-z]+")
STOP = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "near",
    "that",
    "this",
    "are",
    "was",
    "were",
    "has",
    "have",
    "had",
    "not",
    "but",
    "you",
    "all",
    "due",
    "off",
    "out",
    "into",
    "onto",
    "over",
    "under",
    "right",
    "left",
}


def tokenize(text):
    if not isinstance(text, str):
        return []
    words = TOKEN_RE.findall(text.lower())
    return [w for w in words if w not in STOP and len(w) > 2]


def get_top_words_and_bigrams(texts, top_n=30):
    freq, pairs = Counter(), Counter()
    for text in texts:
        words = tokenize(text)
        freq.update(words)
        pairs.update(zip(words, words[1:]))
    return freq.most_common(top_n), pairs.most_common(top_n)


def build_features(df):
    """Собирает витрину признаков (>= 20 колонок) и выполняет отбор."""
    out = pd.DataFrame(index=df.index)
    out["ID"] = df["ID"]
    out["Distance(mi)"] = df["Distance(mi)"].astype("float32")
    out["Severity"] = df["Severity"].astype("int8")

    # 1. Исходные числовые
    num_src = [
        "Start_Lat",
        "Start_Lng",
        "Temperature(F)",
        "Wind_Chill(F)",
        "Humidity(%)",
        "Pressure(in)",
        "Visibility(mi)",
        "Wind_Speed(mph)",
        "Precipitation(in)",
    ]
    for col in num_src:
        if col in df.columns:
            out[col] = df[col].astype("float32")

    # 2. Дата
    dt = pd.to_datetime(df["Start_Time"], errors="coerce")
    out["start_year"] = dt.dt.year.fillna(0).astype("int16")
    out["start_month"] = dt.dt.month.fillna(0).astype("int8")
    out["start_dow"] = dt.dt.day_of_week.fillna(0).astype("int8")
    out["start_hour"] = dt.dt.hour.fillna(0).astype("int8")
    out["is_weekend"] = (out["start_dow"] >= 5).astype("int8")
    out["days_since_start"] = (dt - dt.min()).dt.days.fillna(0).astype("int32")

    # 3. Категории (частотное кодирование + булевы флаги)
    for col in ["City", "County", "State", "Weather_Condition", "Timezone"]:
        if col in df.columns:
            freq_map = df[col].value_counts(normalize=True)
            out[f"{col.lower()}_freq"] = (
                df[col].map(freq_map).astype("float32").fillna(0)
            )

    for col in [
        "Amenity",
        "Crossing",
        "Junction",
        "Railway",
        "Station",
        "Stop",
        "Traffic_Signal",
    ]:
        if col in df.columns:
            out[f"flag_{col.lower()}"] = df[col].fillna(False).astype("int8")

    if "Sunrise_Sunset" in df.columns:
        out["is_day"] = (df["Sunrise_Sunset"] == "Day").astype("int8")

    # 4. Агрегаты по группе (БЕЗ целевых переменных Distance(mi) и Severity!)
    if "State" in df.columns:
        state_cnt = df.groupby("State", observed=True)["ID"].transform("count")
        out["state_acc_count"] = state_cnt.astype("float32")
        state_temp_med = df.groupby("State", observed=True)["Temperature(F)"].transform(
            "median"
        )
        out["temp_diff_state_med"] = (df["Temperature(F)"] - state_temp_med).astype(
            "float32"
        )

    # 5. Текстовые признаки
    desc = df["Description"].fillna("").astype(str)
    out["desc_len"] = desc.str.len().astype("int32")
    out["desc_words"] = desc.str.split().str.len().astype("int16")
    out["has_route"] = desc.str.contains(ROUTE_RE).astype("int8")
    out["has_exit"] = desc.str.contains(EXIT_RE).astype("int8")
    out["has_milepost"] = desc.str.contains(MILE_RE).astype("int8")
    for kw in ["blocked", "closed", "accident", "lane", "crash"]:
        out[f"kw_{kw}"] = desc.str.lower().str.contains(kw, regex=False).astype("int8")

    # Отбор признаков: убираем константы (>95% одного значения) и |corr| > 0.9
    service_cols = ["ID", "Distance(mi)", "Severity"]
    feat_cols = [c for c in out.columns if c not in service_cols]
    dropped = {}

    # Заполнение пропусков медианой для отбора и моделей
    for c in feat_cols:
        if out[c].isna().any():
            out[c] = out[c].fillna(out[c].median())

    kept = []
    for c in feat_cols:
        top_share = out[c].value_counts(normalize=True).iloc[0]
        if top_share > 0.95:
            dropped[c] = f"почти константа ({top_share:.1%})"
        else:
            kept.append(c)

    corr = out[kept].corr(method="pearson").abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    for col in upper.columns:
        if any(upper[col] > 0.9):
            dropped[col] = "высокая корреляция (|r| > 0.9)"
            if col in kept:
                kept.remove(col)

    final_cols = service_cols + kept
    return out[final_cols], dropped


if __name__ == "__main__":
    from pathlib import Path

    src_path = Path("data/interim/sample_clean.parquet")
    dst_path = Path("data/processed/features.parquet")
    df_in = pd.read_parquet(src_path)
    feats, dropped_info = build_features(df_in)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(dst_path, index=False)
    print(f"Сохранено: {dst_path}, форма: {feats.shape}")
    print(f"Отброшено колонок: {len(dropped_info)}")
    for k, v in dropped_info.items():
        print(f"  - {k}: {v}")


def incident_features(raw):
    """Common input mapping for both online and offline classification."""
    ts = pd.to_datetime(raw["start"], format="mixed")
    desc = raw["description"].str.lower()
    return pd.DataFrame(
        {
            "latitude": raw.latitude,
            "longitude": raw.longitude,
            "temperature": raw.temperature,
            "visibility": raw.visibility,
            "hour": ts.dt.hour,
            "weekday": ts.dt.day_of_week,
            "route": desc.str.contains(r"\b(?:i|us)[ -]\d+").astype(int),
            "exit": desc.str.contains(r"\bexits?\b").astype(int),
            "blocked": desc.str.contains(r"\bblocked\b").astype(int),
            "length": desc.str.len(),
        }
    )
