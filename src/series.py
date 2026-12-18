import numpy as np
import pandas as pd


def build_series(df, date_col="Start_Time", freq="W"):
    """Собирает временной ряд числа записей с заданной частотой."""
    ts = pd.to_datetime(df[date_col], errors="coerce")
    counts = (
        df.assign(_dt=ts).dropna(subset=["_dt"]).set_index("_dt").resample(freq).size()
    )
    return counts.rename("records")


def smooth_series(series, window=4, alpha=0.3):
    """Считает скользящее среднее, медиану и экспоненциальное сглаживание."""
    return pd.DataFrame(
        {
            "series": series,
            "rolling_mean": series.rolling(window, center=True).mean(),
            "rolling_median": series.rolling(window, center=True).median(),
            "ewm": series.ewm(alpha=alpha).mean(),
        }
    )


def naive_forecasts(series, h=8, season=52, k=4):
    """Три наивных прогноза на отложенный хвост длиной h."""
    train, tail = series[:-h], series[-h:]
    last = np.repeat(train.iloc[-1], h)
    seasonal = train.iloc[-season:].to_numpy()[:h] if len(train) >= season else last
    mean_k = np.repeat(train.iloc[-k:].mean(), h)
    return tail, {"last": last, "seasonal": seasonal, "mean_k": mean_k}


def mae(fact, pred):
    return float(np.mean(np.abs(np.asarray(fact) - np.asarray(pred))))


def mape(fact, pred):
    fact = np.asarray(fact, dtype="float64")
    pred = np.asarray(pred, dtype="float64")
    if np.any(fact == 0):
        return np.nan
    return float(np.mean(np.abs((fact - pred) / fact)) * 100)
