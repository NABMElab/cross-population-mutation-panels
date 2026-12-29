"""Study constants and I/O for the post-filter cohort analyses."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANCERS = ("CRC", "HCC", "OV", "EC", "CC", "LC", "PCa")
POPS = ("CN", "INTL")
MAIN = (3, 20, 50, 100)
BUDGET = (1, 3, 5, 20, 50, 100)
GROUPS = [(c, p) for c in CANCERS for p in POPS]
FIELDS = (
    "Cancer Cohort Rank Gene AA_start AA_end CDS_first_nominal CDS_last_nominal "
    "Individual Added Cumulative N Cumulative_pct"
)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def write(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def external_folder(path):
    """Keep generated files outside the tracked public tree."""
    path = Path(path).expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("Choose a working folder outside the repository")
    path.mkdir(exist_ok=True, parents=True, mode=0o700)
    return path


def cache_path(folder, cancer, cohort):
    return Path(folder) / f"{cohort}_{cancer}.tsv"


def percent(hits, n):
    return round(100 * hits / n, 6)
