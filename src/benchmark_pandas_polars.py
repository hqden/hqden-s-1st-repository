from pathlib import Path
import platform
import statistics
import time
import pandas as pd
import polars as pl

PARQUET_PATH = Path("data/processed/us_accidents_opt.parquet")
REPEATS = 3


def measure(fn, repeats: int = REPEATS) -> float:
    # Первый запуск — прогрев, не учитываем
    _ = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


print(
    f"Python: {platform.python_version()} | OS: {platform.system()} {platform.release()}"
)
print(f"pandas: {pd.__version__} | polars: {pl.__version__}")
print(f"Файл: {PARQUET_PATH} ({PARQUET_PATH.stat().st_size / (1024**2):.2f} МБ)\n")

# 1. Чтение Parquet
pd_read = measure(lambda: pd.read_parquet(PARQUET_PATH))
pl_read = measure(lambda: pl.read_parquet(PARQUET_PATH))

# Загружаем один раз для замеров отдельных операций
pdf = pd.read_parquet(PARQUET_PATH)
pldf = pl.read_parquet(PARQUET_PATH)

# Небольшой справочник по штатам для join
states = pdf["State"].dropna().unique().tolist()
lookup_pd = pd.DataFrame({"State": states, "State_Group": range(len(states))})
lookup_pd["State"] = lookup_pd["State"].astype(pdf["State"].dtype)
lookup_pl = pl.DataFrame(
    {"State": [str(s) for s in states], "State_Group": range(len(states))}
)
lookup_pl = lookup_pl.with_columns(pl.col("State").cast(pldf["State"].dtype))

# 2. Фильтрация
pd_filter = measure(lambda: pdf[pdf["Severity"] >= 3])
pl_filter = measure(lambda: pldf.filter(pl.col("Severity") >= 3))

# 3. Группировка и агрегирование (медиана Distance(mi) по State)
pd_group = measure(lambda: pdf.groupby("State", observed=True)["Distance(mi)"].median())
pl_group = measure(lambda: pldf.group_by("State").agg(pl.col("Distance(mi)").median()))

# 4. Сортировка (по Start_Time)
pd_sort = measure(lambda: pdf.sort_values("Start_Time"))
pl_sort = measure(lambda: pldf.sort("Start_Time"))

# 5. Соединение таблиц (join)
pd_join = measure(lambda: pdf.merge(lookup_pd, on="State", how="left"))
pl_join = measure(lambda: pldf.join(lookup_pl, on="State", how="left"))


# 6. Цепочка операций (чтение -> фильтр -> группировка -> сортировка)
def pd_chain():
    d = pd.read_parquet(PARQUET_PATH)
    return (
        d[d["Severity"] >= 3]
        .groupby("State", observed=True)["Distance(mi)"]
        .median()
        .sort_values(ascending=False)
    )


def pl_lazy_chain():
    return (
        pl.scan_parquet(PARQUET_PATH)
        .filter(pl.col("Severity") >= 3)
        .group_by("State")
        .agg(pl.col("Distance(mi)").median())
        .sort("Distance(mi)", descending=True)
        .collect()
    )


pd_chain_t = measure(pd_chain)
pl_lazy_t = measure(pl_lazy_chain)

rows = [
    ("Чтение Parquet", pd_read, pl_read),
    ("Фильтрация", pd_filter, pl_filter),
    ("Группировка и агрегирование", pd_group, pl_group),
    ("Сортировка", pd_sort, pl_sort),
    ("Соединение таблиц", pd_join, pl_join),
    ("Цепочка (ленивый режим)", pd_chain_t, pl_lazy_t),
]

print("--- ТАБЛИЦА 8 ---")
print(f"{'Операция':<30} | {'pandas, с':>10} | {'polars, с':>10} | {'Ускорение':>10}")
print("-" * 70)
for name, t_pd, t_pl in rows:
    speedup = t_pd / t_pl if t_pl > 0 else 0.0
    print(f"{name:<30} | {t_pd:>10.3f} | {t_pl:>10.3f} | {speedup:>9.2f}x")
