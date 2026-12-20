"""Run from project root. PG_DSN should point to a disposable database."""

import os
import sqlite3
import statistics
import tempfile
import timeit
from pathlib import Path

import pandas as pd
import polars as pl
import psycopg2
from sklearn.metrics import f1_score


def check(db, engine, d):
    cur = db.cursor()
    schema = Path(f"sql/schema_{engine}.sql").read_text()
    if engine == "sqlite":
        cur.executescript(schema)
    else:
        cur.execute("CREATE SCHEMA preview; SET LOCAL search_path TO preview")
        cur.execute(schema)
    for row in d.itertuples():
        cur.execute(
            "INSERT INTO accidents(id,severity) VALUES (?,?)".replace(
                "?", "%s" if engine == "postgres" else "?"
            ),
            (row.ID, int(row.Severity)),
        )
    cur.execute(
        "SELECT severity,count(*) FROM accidents GROUP BY severity ORDER BY severity"
    )
    result = cur.fetchall()
    print(engine, result)
    assert result == [(2, 3), (3, 2)]
    db.rollback()
    db.close()


if __name__ == "__main__":
    d = pd.read_csv("tests/preview.csv")
    check(sqlite3.connect(":memory:"), "sqlite", d)
    if os.getenv("PG_DSN"):
        check(psycopg2.connect(os.environ["PG_DSN"]), "postgres", d)
    with tempfile.TemporaryDirectory() as root:
        for ext, write, read in [
            ("csv", d.to_csv, pd.read_csv),
            ("parquet", d.to_parquet, pd.read_parquet),
            ("json", lambda f, **kw: d.to_json(f, orient="records"), pd.read_json),
        ]:
            f = Path(root) / ("test." + ext)
            write(f, index=False)
            assert read(f).ID.tolist() == d.ID.tolist()
            print(
                ext,
                f.stat().st_size,
                round(
                    statistics.median(
                        timeit.repeat(
                            lambda read=read, f=f: read(f), number=1, repeat=7
                        )
                    )
                    * 1000,
                    3,
                ),
            )
    assert pl.read_csv("tests/preview.csv")["Severity"].mean() == d.Severity.mean()
    print(
        "F1 from notebook matrix",
        f1_score(
            [0] * 3463 + [1] * 2537,
            [0] * 2915 + [1] * 548 + [0] * 276 + [1] * 2261,
            average="macro",
        ),
    )
