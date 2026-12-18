from pathlib import Path
import pandas as pd

SRC_PARQUET = Path("data/processed/us_accidents_opt.parquet")
CLEAN_PARQUET = Path("data/processed/us_accidents_clean.parquet")

print("1. Загрузка оптимизированного Parquet...")
df = pd.read_parquet(SRC_PARQUET)
rows_start = len(df)
print(f"Исходное число строк: {rows_start}")

# 2. Удаление дубликатов по ID (если есть)
dups = df.duplicated(subset=["ID"]).sum()
if dups > 0:
    df = df.drop_duplicates(subset=["ID"]).copy()
print(f"Удалено дубликатов по ID: {dups}")

# 3. Удаление строк с End_Time < Start_Time
bad_time = 0
if "Start_Time" in df.columns and "End_Time" in df.columns:
    mask_bad_time = df["End_Time"] < df["Start_Time"]
    bad_time = int(mask_bad_time.sum())
    if bad_time > 0:
        df = df[~mask_bad_time].copy()
print(f"Удалено строк с End_Time < Start_Time: {bad_time}")

# 4. Проверка диапазонов числовых признаков
bad_hum = 0
if "Humidity(%)" in df.columns:
    mask = (df["Humidity(%)"] < 0) | (df["Humidity(%)"] > 100)
    bad_hum = int(mask.sum())
    if bad_hum > 0:
        df.loc[mask, "Humidity(%)"] = pd.NA
print(f"Исправлено аномалий Humidity(%) вне [0, 100] -> NaN: {bad_hum}")

bad_dist = 0
if "Distance(mi)" in df.columns:
    mask = df["Distance(mi)"] < 0
    bad_dist = int(mask.sum())
    if bad_dist > 0:
        df.loc[mask, "Distance(mi)"] = pd.NA
print(f"Исправлено аномалий Distance(mi) < 0 -> NaN: {bad_dist}")

# 5. Нормализация пробелов в категориях (без потери типа category)
for col in ["City", "Wind_Direction", "Weather_Condition"]:
    if col in df.columns and str(df[col].dtype) == "category":
        df[col] = df[col].cat.rename_categories(lambda x: str(x).strip())

# 6. Сохранение очищенного датасета
CLEAN_PARQUET.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(CLEAN_PARQUET, compression="snappy")

rows_end = len(df)
size_mb = CLEAN_PARQUET.stat().st_size / (1024**2)

print("\n--- ИТОГ ОЧИСТКИ ---")
print(f"Строк до очистки:    {rows_start}")
print(f"Строк после очистки: {rows_end} (удалено: {rows_start - rows_end})")
print(f"Размер файла:        {size_mb:.2f} МБ -> {CLEAN_PARQUET}")
