from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw")
csv_files = list(raw_dir.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("В папке data/raw/ не найден CSV-файл!")

src_path = csv_files[0]
out_path = Path("data/interim/sample_200k.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)

# 1. Размер файла
size_mb = src_path.stat().st_size / (1024**2)
print(f"Файл: {src_path.name}")
print(f"Размер: {size_mb:.2f} МБ")

# 2. Первые 100 строк и список столбцов
head_df = pd.read_csv(src_path, nrows=100, encoding="utf-8")
print(f"Число столбцов: {len(head_df.columns)}")
print("Столбцы:", list(head_df.columns))

# 3. Потоковое чтение и запись среза на 200 000 строк
target_rows = 200_000
written = 0
first_chunk = True

for chunk in pd.read_csv(src_path, chunksize=50_000, encoding="utf-8"):
    need = target_rows - written
    if need <= 0:
        break
    part = chunk.iloc[:need]
    part.to_csv(
        out_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
        encoding="utf-8",
    )
    written += len(part)
    first_chunk = False

print(f"Готово! Сохранено {written} строк в {out_path}")
