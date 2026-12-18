from pathlib import Path
import statistics
import time
import pandas as pd

raw_path = Path("data/raw/US_Accidents_March23.csv")
interim_dir = Path("data/interim")
interim_dir.mkdir(parents=True, exist_ok=True)

pkl_path = interim_dir / "source.pkl"
fth_path = interim_dir / "source.feather"
pq_path = interim_dir / "source.parquet"

cols_3 = ["Severity", "City", "Start_Time"]


def size_mb(path: Path) -> float:
    return path.stat().st_size / (1024**2)


def measure_read(fn, repeats: int = 3) -> float:
    # Первый запуск — прогрев кэша ОС (не учитываем)
    _ = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


print("1. Чтение исходного CSV...")
t0 = time.perf_counter()
df = pd.read_csv(raw_path)
csv_write_s = None
csv_read_s = time.perf_counter() - t0
csv_mb = size_mb(raw_path)
print(
    f"CSV прочитан: {len(df)} строк, {len(df.columns)} столбцов за {csv_read_s:.2f} с ({csv_mb:.2f} МБ)"
)

# Запись Pickle
t0 = time.perf_counter()
df.to_pickle(pkl_path)
pkl_write_s = time.perf_counter() - t0

# Запись Feather
t0 = time.perf_counter()
df.to_feather(fth_path)
fth_write_s = time.perf_counter() - t0

# Запись Parquet (snappy)
t0 = time.perf_counter()
df.to_parquet(pq_path, compression="snappy")
pq_write_s = time.perf_counter() - t0

del df  # освободим память перед замерами чтения

print("\n2. Замеры времени чтения (медиана из 3 запусков после прогрева)...")
csv_read_med = measure_read(lambda: pd.read_csv(raw_path), repeats=3)
pkl_read_med = measure_read(lambda: pd.read_pickle(pkl_path), repeats=3)
fth_read_med = measure_read(lambda: pd.read_feather(fth_path), repeats=3)
pq_read_med = measure_read(lambda: pd.read_parquet(pq_path), repeats=3)
pq3_read_med = measure_read(lambda: pd.read_parquet(pq_path, columns=cols_3), repeats=3)

rows = [
    ("CSV (исходный)", csv_mb, "-", csv_read_med, 1.00),
    (
        "Pickle",
        size_mb(pkl_path),
        f"{pkl_write_s:.2f}",
        pkl_read_med,
        size_mb(pkl_path) / csv_mb,
    ),
    (
        "Feather",
        size_mb(fth_path),
        f"{fth_write_s:.2f}",
        fth_read_med,
        size_mb(fth_path) / csv_mb,
    ),
    (
        "Parquet (snappy)",
        size_mb(pq_path),
        f"{pq_write_s:.2f}",
        pq_read_med,
        size_mb(pq_path) / csv_mb,
    ),
    (
        "Parquet, 3 столбца",
        size_mb(pq_path),
        "-",
        pq3_read_med,
        size_mb(pq_path) / csv_mb,
    ),
]

print("\n--- ТАБЛИЦА 6 ---")
print(
    f"{'Формат':<20} | {'Объём, МБ':>10} | {'Запись, с':>10} | {'Чтение, с':>10} | {'Отношение к CSV':>15}"
)
print("-" * 76)
for name, mb, wr, rd, ratio in rows:
    print(f"{name:<20} | {mb:>10.2f} | {str(wr):>10} | {rd:>10.2f} | {ratio:>15.2f}")
