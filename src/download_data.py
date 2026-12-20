"""Fetch the original public Kaggle archive, never overwrite a local CSV."""

from pathlib import Path
import shutil
import tempfile
import zipfile
import httpx
import csv

URL = "https://api.kaggle.com/v1/datasets/download/sobhanmoosavi/us-accidents"
OUT = Path("data/raw/US_Accidents_March23.csv")


def download():
    OUT.parent.mkdir(exist_ok=True, parents=True)
    if OUT.exists():
        raise FileExistsError(OUT)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        archive = Path(tmp) / "dataset.zip"
        with httpx.stream("GET", URL, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with archive.open("wb") as stream:
                for block in r.iter_bytes(1024**2):
                    stream.write(block)
        csvfile = Path(tmp) / OUT.name
        with (
            zipfile.ZipFile(archive) as z,
            z.open(OUT.name) as src,
            csvfile.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        with csvfile.open(encoding="utf-8-sig") as src:
            header = next(csv.reader(src))
            if len(header) != 46 or not {
                "ID",
                "Distance(mi)",
                "Severity",
                "Start_Time",
            } <= set(header):
                raise ValueError("Unexpected US Accidents schema")
        OUT.hardlink_to(csvfile)


if __name__ == "__main__":
    download()
