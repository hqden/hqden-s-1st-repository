import argparse
import logging
from pathlib import Path
import pandas as pd

from config import (
    CATEGORY_COLS,
    DATE_COLS,
    DROP_COLS,
    FLOAT32_COLS,
    INTERIM_PARQUET,
    PROCESSED_PARQUET,
)

CLEAN_PARQUET = Path("data/processed/us_accidents_clean.parquet")
LOG_FILE = Path("logs/pipeline.log")


def setup_logging() -> logging.Logger:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger("pipeline")


def optimize_types(df: pd.DataFrame, log: logging.Logger) -> pd.DataFrame:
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

    to_drop = [
        c for c in DROP_COLS if c in df.columns and df[c].nunique(dropna=True) <= 1
    ]
    if to_drop:
        df = df.drop(columns=to_drop)
        log.info("Удалены константные столбцы: %s", to_drop)
    return df


def clean_data(df: pd.DataFrame, log: logging.Logger) -> pd.DataFrame:
    rows_start = len(df)

    dups = int(df.duplicated(subset=["ID"]).sum())
    if dups > 0:
        df = df.drop_duplicates(subset=["ID"]).copy()
    log.info("Дубликаты по ID: удалено %d", dups)

    bad_time = 0
    if "Start_Time" in df.columns and "End_Time" in df.columns:
        mask = df["End_Time"] < df["Start_Time"]
        bad_time = int(mask.sum())
        if bad_time > 0:
            df = df[~mask].copy()
    log.info("Аномалии End_Time < Start_Time: удалено %d", bad_time)

    if "Humidity(%)" in df.columns:
        mask = (df["Humidity(%)"] < 0) | (df["Humidity(%)"] > 100)
        n = int(mask.sum())
        if n > 0:
            df.loc[mask, "Humidity(%)"] = pd.NA
        log.info("Humidity(%%) вне [0, 100] -> NaN: %d", n)

    if "Distance(mi)" in df.columns:
        mask = df["Distance(mi)"] < 0
        n = int(mask.sum())
        if n > 0:
            df.loc[mask, "Distance(mi)"] = pd.NA
        log.info("Distance(mi) < 0 -> NaN: %d", n)

    for col in ["City", "Wind_Direction", "Weather_Condition"]:
        if col in df.columns and str(df[col].dtype) == "category":
            df[col] = df[col].cat.rename_categories(lambda x: str(x).strip())

    log.info("Очистка завершена: было %d строк, стало %d строк", rows_start, len(df))
    return df


def run_pipeline(input_path: Path, output_path: Path, sample: bool = False) -> None:
    log = setup_logging()
    if not input_path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {input_path}")

    log.info("Чтение %s...", input_path)
    if input_path.suffix == ".parquet":
        df = pd.read_parquet(input_path)
    elif input_path.name.endswith((".csv", ".csv.gz")):
        df = pd.read_csv(
            input_path, dtype={"Zipcode": "string"}, nrows=200_000 if sample else None
        )
    else:
        raise ValueError(f"Неподдерживаемый формат: {input_path.suffix}")

    if sample:
        df = df.head(200_000).copy()
        log.info("Включён режим среза: взято %d строк", len(df))

    df = optimize_types(df, log)
    df = clean_data(df, log)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, compression="snappy")
    log.info(
        "Сохранено в %s (%.2f МБ)", output_path, output_path.stat().st_size / (1024**2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сквозной конвейер обработки US Accidents"
    )
    parser.add_argument(
        "--input", type=Path, default=INTERIM_PARQUET, help="Путь к входному файлу"
    )
    parser.add_argument(
        "--output", type=Path, default=CLEAN_PARQUET, help="Путь к выходному Parquet"
    )
    parser.add_argument(
        "--sample", action="store_true", help="Режим отладочного среза (200 000 строк)"
    )
    args = parser.parse_args()
    run_pipeline(args.input, args.output, args.sample)
