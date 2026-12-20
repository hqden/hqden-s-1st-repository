"""Prepare the user-provided 200k slice without downloading the full dataset."""

import csv
import gzip
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sample = root / "data/raw/US_Accidents_200000.csv.gz"
    if not sample.exists():
        original = sample.with_name("US_Accidents_March23.csv")
        if not original.exists():
            raise SystemExit(
                "Нужен исходный CSV или срез CSV.GZ в data/raw. См. README."
            )
        import tempfile

        with tempfile.TemporaryDirectory(dir=sample.parent) as tmp:
            part = Path(tmp) / sample.name
            with (
                original.open(encoding="utf-8-sig", newline="") as src,
                gzip.open(part, "wt", encoding="utf-8", newline="") as dst,
            ):
                reader = csv.reader(src)
                writer = csv.writer(dst)
                for _ in range(200001):
                    row = next(reader, None)
                    if row is None or len(row) != 46:
                        raise ValueError(
                            "Ожидались заголовок и 200 000 записей по 46 полей"
                        )
                    writer.writerow(row)
            part.replace(sample)
    subprocess.run(
        [
            sys.executable,
            "src/pipeline.py",
            "--input",
            "data/raw/US_Accidents_200000.csv.gz",
            "--output",
            "data/interim/sample_clean.parquet",
        ],
        cwd=root,
        check=True,
    )
