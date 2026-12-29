"""Build cohort lists and summary tables from the primary ranking."""

import argparse
from pathlib import Path

from common import FIELDS, GROUPS, ROOT, external_folder, read, write

SUMMARY_FIELDS = (
    "Cancer Cohort N Ranked_plexes Top20_hits Top20_pct K75 Hits_at_K75 "
    "Shared_top20 Overlap_pct"
)


def list_name(cancer, cohort):
    return f"{cancer}_{cohort}.tsv"


def key(row):
    return row["Gene"], int(row["AA_start"]), int(row["AA_end"])


def rows_of(rows):
    return ([row[field] for field in FIELDS.split()] for row in rows)


def combined_rows(groups):
    for pair in GROUPS:
        yield from groups[pair]


def load_public():
    return {pair: list(read(ROOT / "plex-list" / list_name(*pair))) for pair in GROUPS}


def split(path):
    groups = {pair: [] for pair in GROUPS}
    for row in read(path):
        if tuple(row) != tuple(FIELDS.split()):
            raise ValueError("Unexpected columns in the primary ranking")
        groups[row["Cancer"], row["Cohort"]].append(row)
    if any(not items for items in groups.values()):
        raise ValueError("Missing cohort in the primary ranking")
    return groups


def summary(groups):
    for cancer, cohort in GROUPS:
        rows = groups[cancer, cohort]
        top = rows[19]
        n, hits = int(top["N"]), int(top["Cumulative"])
        threshold = next(r for r in rows if 4 * int(r["Cumulative"]) >= 3 * n)
        cn, intl = ({key(row) for row in groups[cancer, p][:20]} for p in ("CN", "INTL"))
        shared = len(cn & intl)
        yield [cancer, cohort, n, len(rows), hits, f"{100 * hits/n:.2f}",
               int(threshold["Rank"]), int(threshold["Cumulative"]), shared, 5 * shared]


def export(groups, destination):
    for folder in ("plex-list", "tables"):
        (destination / folder).mkdir(exist_ok=True, parents=True)
    for pair, rows in groups.items():
        write(destination / "plex-list" / list_name(*pair), FIELDS, rows_of(rows))
    tables = destination / "tables"
    top20 = (row for pair in GROUPS for row in groups[pair][:20])
    write(tables / "Top20.tsv", FIELDS, rows_of(top20))
    write(tables / "CRC_CN_top500.tsv", FIELDS, rows_of(groups["CRC", "CN"][:500]))
    write(tables / "Cohort_summary.tsv", SUMMARY_FIELDS, summary(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranking", type=Path,
                        help="Optional Ranked_regions.tsv created by windows.py")
    args = parser.parse_args()
    data = split(args.ranking) if args.ranking else load_public()
    out = external_folder(args.output)
    export(data, out)
    if args.ranking is None:
        write(out / "Ranked_regions.tsv", FIELDS, rows_of(combined_rows(data)))
    print("Wrote full per-cohort lists and summaries to", out)
