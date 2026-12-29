"""Read cohort masks in first-occurrence order for coverage and resampling."""

from collections import defaultdict

from common import cache_path, read
from rank import pos, region_map


def group_cases(n, links):
    """Form clusters of barcodes linked by one or more nonmissing case IDs."""
    parent = list(range(n))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for members in links.values():
        first = min(members)
        for i in members:
            parent[root(i)] = root(first)
    cluster_index = {}
    return [cluster_index.setdefault(root(i), len(cluster_index)) for i in range(n)]


def load(folder, cancer, cohort):
    barcodes = {}
    by_position = defaultdict(int)
    cases = defaultdict(set)
    missing = 0
    for row in read(cache_path(folder, cancer, cohort)):
        barcode = row["Tumor_Sample_Barcode"]
        i = barcodes.setdefault(barcode, len(barcodes))
        case = row.get("case_id", "")
        if case.lower() not in ("", ".", "na", "n/a", "none", "-", "nan"):
            cases[case].add(i)
        aa = pos(row["HGVSp_Short"])
        if aa:
            by_position[row["Hugo_Symbol"], aa] |= 1 << i
        else:
            missing += 1
    n = len(barcodes)
    return n, region_map(by_position), group_cases(n, cases), missing
