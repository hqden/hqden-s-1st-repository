import pandas as pd
from config import (
    CATEGORY_COLS,
    DATE_COLS,
    DROP_COLS,
    FLOAT32_COLS,
    INTERIM_PARQUET,
    PROCESSED_PARQUET,
)


def mem_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / (1024**2)


print("1. Загрузка исходного Parquet...")
df = pd.read_parquet(INTERIM_PARQUET)
mem_before = mem_mb(df)
size_before = INTERIM_PARQUET.stat().st_size / (1024**2)
cols_before = df.shape[1]
print(
    f"До: {df.shape[0]} строк, {cols_before} столбцов, {mem_before:.2f} МБ в ОЗУ, {size_before:.2f} МБ на диске"
)

print("\n2. Оптимизация типов...")
for col in DATE_COLS:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")

if "Severity" in df.columns:
    df["Severity"] = df["Severity"].astype("int8")

for col in FLOAT32_COLS:
    if col in df.columns:
        df[col] = df[col].astype("float32")

for col in CATEGORY_COLS:
    if col in df.columns:
        df[col] = df[col].astype("category")

if "Zipcode" in df.columns:
    df["Zipcode"] = df["Zipcode"].astype("string")

to_drop = [c for c in DROP_COLS if c in df.columns and df[c].nunique(dropna=True) <= 1]
if to_drop:
    print(f"Удалены константные столбцы: {to_drop}")
    df = df.drop(columns=to_drop)

mem_after = mem_mb(df)

PROCESSED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(PROCESSED_PARQUET, compression="snappy")
size_after = PROCESSED_PARQUET.stat().st_size / (1024**2)
cols_after = df.shape[1]

mem_diff = (mem_after - mem_before) / mem_before * 100
size_diff = (size_after - size_before) / size_before * 100
cols_diff = cols_after - cols_before

print("\n--- ТАБЛИЦА 7 ---")
print(f"{'Показатель':<28} | {'До':>12} | {'После':>12} | {'Изменение':>12}")
print("-" * 72)
print(
    f"{'Память в ОЗУ, МБ':<28} | {mem_before:>12.2f} | {mem_after:>12.2f} | {mem_diff:>11.1f}%"
)
print(
    f"{'Размер Parquet, МБ':<28} | {size_before:>12.2f} | {size_after:>12.2f} | {size_diff:>11.1f}%"
)
print(
    f"{'Число столбцов':<28} | {cols_before:>12} | {cols_after:>12} | {cols_diff:>12}"
)
