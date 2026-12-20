"""Measure serialisation of the same 200k raw records."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

raw = pd.read_csv("data/raw/US_Accidents_200000.csv.gz", dtype={"Zipcode": "string"})
df = pd.read_parquet("data/interim/sample_clean.parquet")
assert raw.ID.tolist() == df.ID.tolist()
for data in (raw, df):
    print(data.shape, data.memory_usage(deep=True).sum() / 2**20)
print(
    df.groupby("State", observed=True)["Distance(mi)"]
    .agg(["size", "median", "mean"])
    .sort_values("size", ascending=False)
)
print(
    df.groupby(df.Start_Time.dt.to_period("M"))["Distance(mi)"].agg(
        ["size", "median", "mean"]
    )
)
with TemporaryDirectory() as root:
    for name, write, read in [
        ("CSV", lambda f: raw.to_csv(f, index=False), pd.read_csv),
        (
            "JSON",
            lambda f: raw.to_json(f, orient="records", lines=True),
            lambda f: pd.read_json(f, lines=True),
        ),
        ("Parquet", lambda f: raw.to_parquet(f, index=False), pd.read_parquet),
    ]:
        path = Path(root) / name
        start = perf_counter()
        write(path)
        written = perf_counter() - start
        times = []
        for i in range(4):
            start = perf_counter()
            check = read(path)
            times.append(perf_counter() - start)
            assert check.shape == raw.shape and check.ID.tolist() == raw.ID.tolist()
            del check
        print(name, path.stat().st_size / 2**20, written, median(times[1:]), flush=True)
