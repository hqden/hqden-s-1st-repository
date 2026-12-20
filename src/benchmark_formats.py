"""Run from the root. Only read the pickle written by this process."""

import gzip
import shutil
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd


def measure(call):
    call()
    runs = []
    for _ in range(3):
        start = perf_counter()
        call()
        runs.append(perf_counter() - start)
    return median(runs)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    source = root / "raw.csv"
    with (
        gzip.open("data/raw/US_Accidents_200000.csv.gz", "rb") as src,
        source.open("wb") as out,
    ):
        shutil.copyfileobj(src, out)
    raw = pd.read_csv(source, dtype={"Zipcode": "string"})
    clean = pd.read_parquet("data/interim/sample_clean.parquet")
    print(
        "CSV",
        source.stat().st_size / 2**20,
        measure(lambda: pd.read_csv(source, dtype={"Zipcode": "string"})),
    )
    for kind in ["pickle", "feather", "parquet"]:
        file = root / kind
        writer = getattr(raw, "to_" + kind)
        reader = getattr(pd, "read_" + kind)
        write = measure(lambda f=file, w=writer: w(f))
        read = measure(lambda f=file, r=reader: r(f))
        assert reader(file).ID.tolist() == raw.ID.tolist()
        print(kind, file.stat().st_size / 2**20, write, read)
    print(
        "Parquet 3",
        measure(
            lambda: pd.read_parquet(
                root / "parquet", columns=["State", "Severity", "Distance(mi)"]
            )
        ),
    )
    for df in [raw, clean]:
        print(
            df.shape,
            df.memory_usage(deep=True).sum() / 2**20,
            measure(
                lambda d=df: d.groupby("State", observed=True)["Distance(mi)"].median()
            ),
        )
    profile = pd.DataFrame(
        {
            "before": raw.dtypes.astype(str),
            "after": clean.dtypes.astype(str),
            "raw_bytes": raw.memory_usage(deep=True, index=False),
            "clean_bytes": clean.memory_usage(deep=True, index=False),
            "unique_pct": raw.nunique() / len(raw) * 100,
        }
    )
    Path("reports").mkdir(exist_ok=True)
    profile.to_csv("reports/types.csv", encoding="utf-8-sig")
