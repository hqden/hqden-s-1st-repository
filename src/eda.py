import time
import numpy as np
import pandas as pd


def target_summary(series: pd.Series) -> dict:
    """Сводка целевой переменной (Таблица 1)."""
    s = pd.to_numeric(series, errors="coerce")
    q1 = float(s.quantile(0.25))
    med = float(s.median())
    mean = float(s.mean())
    q3 = float(s.quantile(0.75))
    if mean > med:
        skew = "вправо"
    elif mean < med:
        skew = "влево"
    else:
        skew = "симметрично"
    return {
        "n": int(s.notna().sum()),
        "missing": int(s.isna().sum()),
        "min": float(s.min()),
        "q1": q1,
        "median": med,
        "mean": mean,
        "q3": q3,
        "max": float(s.max()),
        "skew": skew,
    }


def time_dynamics(
    df: pd.DataFrame, date_col: str, target_col: str, freq: str = "MS"
) -> pd.DataFrame:
    """Динамика по датам с пустыми периодами (Таблица 2)."""
    tmp = df[[date_col, target_col]].copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col])
    tmp["period"] = tmp[date_col].dt.to_period(freq[0]).dt.to_timestamp()

    agg = tmp.groupby("period")[target_col].agg(
        count="count", median="median", mean="mean"
    )
    full_idx = pd.date_range(agg.index.min(), agg.index.max(), freq=freq)
    agg = agg.reindex(full_idx)
    agg["count"] = agg["count"].fillna(0).astype(int)
    agg.index.name = "period"
    return agg.reset_index()


def group_aggregates(df: pd.DataFrame, group_col: str, target_col: str) -> pd.DataFrame:
    """Агрегаты по группам (Таблица 3)."""
    res = (
        df.groupby(group_col, dropna=False)[target_col]
        .agg(
            count="size",
            median="median",
            mean="mean",
            missing_share=lambda s: float(s.isna().mean()),
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )
    return res


def merge_rare_groups(series: pd.Series, min_share: float = 0.01):
    """Слияние редких категорий (< 1%) в 'прочие'."""
    shares = series.value_counts(normalize=True, dropna=False)
    rare = shares[shares < min_share].index
    merged = series.where(~series.isin(rare), "прочие")
    return merged, int(len(rare))


def detect_anomalies(df: pd.DataFrame, target_col: str) -> dict:
    """Два правила поиска аномалий (Таблица 4): IQR и |z| > 3."""
    s = pd.to_numeric(df[target_col], errors="coerce")

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    mask_iqr = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
    mask_iqr = mask_iqr.fillna(False)

    std = s.std()
    if std and std > 0:
        z = (s - s.mean()) / std
        mask_z = (z.abs() > 3).fillna(False)
    else:
        mask_z = pd.Series(False, index=df.index)

    mask_both = mask_iqr & mask_z
    return {
        "mask_iqr": mask_iqr,
        "count_iqr": int(mask_iqr.sum()),
        "mask_z": mask_z,
        "count_z": int(mask_z.sum()),
        "mask_both": mask_both,
        "count_both": int(mask_both.sum()),
    }


def mean_loop(values) -> float:
    total = 0.0
    count = 0
    for value in values:
        if value == value:
            total += float(value)
            count += 1
    return total / count


def mean_numpy(values) -> float:
    array = np.asarray(values, dtype="float64")
    return float(np.nanmean(array))


def median_seconds(func, values) -> float:
    func(values)
    marks = []
    for _ in range(3):
        started = time.perf_counter()
        func(values)
        marks.append(time.perf_counter() - started)
    marks.sort()
    return marks[1]
