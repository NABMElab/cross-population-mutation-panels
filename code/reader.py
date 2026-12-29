"""Convert the first worksheet of each authorized workbook to a private TSV cache."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from openpyxl import load_workbook

from common import GROUPS, cache_path, external_folder

NAMES = (
    "Tumor_Sample_Barcode Hugo_Symbol HGVSp_Short Variant_Classification "
    "HGVSc Chromosome Start_Position End_Position Reference_Allele Tumor_Seq_Allele2 "
    "NCBI_Build Transcript_ID transcript Transcript.ID RefSeq Feature Exon_Number "
    "ExIn_ID Exon EXON Group stage case_id Age_At_Diagnosis"
).split()


def workbook(folder, cancer, cohort):
    prefix = "Chinese" if cohort == "CN" else "International"
    suffix = "OC" if cancer == "OV" else cancer
    files = sorted(folder.glob(f"{prefix}{suffix}_data filter 505*.xlsx"))
    if not files or len({sha256(p.read_bytes()).digest() for p in files}) != 1:
        raise ValueError(f"Expected one distinct final workbook for {cancer} {cohort}")
    return files[-1]


def extract(job):
    cancer, cohort, filename, output = job
    wb = load_workbook(filename, read_only=True, data_only=True)
    try:
        rows = iter(wb.worksheets[0].values)
        headers = next(rows)
        if not set(NAMES[:3]).issubset(headers):
            raise ValueError(f"Required columns missing for {cohort} {cancer}")
        indices = [[i for i, name in enumerate(headers) if name == field] for field in NAMES]
        count = 0
        with output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(NAMES)
            for row in rows:
                values = [
                    next((str(row[i]).strip() for i in locations
                          if i < len(row) and row[i] is not None and str(row[i]).strip()), "")
                    for locations in indices
                ]
                if not any(values[:3]):
                    continue
                if not all(values[:2]):
                    raise ValueError(f"Missing barcode or gene in {cohort} {cancer}")
                writer.writerow(values)
                count += 1
        return cancer, cohort, count
    finally:
        wb.close()


def run(source, destination, workers=4):
    dest = external_folder(destination)
    jobs = [(c, p, workbook(source, c, p), cache_path(dest, c, p)) for c, p in GROUPS]
    if any(job[-1].exists() for job in jobs):
        raise FileExistsError("Use a fresh private cache directory")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cancer, cohort, n in pool.map(extract, jobs):
            print(cancer, cohort, n, "records", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbooks", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.workbooks, args.cache, args.workers)
