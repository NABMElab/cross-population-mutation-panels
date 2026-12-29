"""Alternative selection rules and matched protein-change comparisons."""

import argparse
from collections import defaultdict
from heapq import heapify, heappop, heappush
from math import hypot, sqrt
from pathlib import Path
import re
from statistics import NormalDist

from common import CANCERS, POPS, cache_path, external_folder, percent, read, write
from rank import pos, rank, region_map, window


def greedy(regions, count):
    """Choose the greatest additional coverage at every step, breaking ties by input order."""
    keys = list(regions)
    heap = [(-regions[k].bit_count(), i) for i, k in enumerate(keys)]
    heapify(heap)
    covered = 0
    rows = []
    while heap and len(rows) < count:
        bound, i = heappop(heap)
        key = keys[i]
        gain = (regions[key] & ~covered).bit_count()
        if -bound != gain:
            heappush(heap, (-gain, i))
        else:
            covered |= regions[key]
            rows.append((key, regions[key].bit_count(), gain, covered))
    return rows


def qualified(label, category):
    """Keep explicitly specified protein changes for the matched analysis in Figure S26."""
    aa = "[ACDEFGHIKLMNPQRSTVWY]"
    sub = re.fullmatch(r"p\.(" + aa + r")\d+(" + aa + r"|\*)", label)
    if sub:
        return category in ("Missense_Mutation", "Nonsense_Mutation") and sub[1] != sub[2]
    if category in ("Frame_Shift_Del", "Frame_Shift_Ins"):
        return bool(re.fullmatch(r"p\." + aa + r"\d+" + aa + r"fs\*\d+", label))
    if category in ("In_Frame_Del", "In_Frame_Ins"):
        pattern = r"p\." + aa + r"\d+(?:_" + aa + r"\d+)?(?:del|dup|(?:delins|ins)" + aa + r"+)"
        return bool(re.fullmatch(pattern, label))
    return False


def wilson(hits, n):
    z = NormalDist().inv_cdf(0.975)
    p = hits / n
    x, scale = p + z*z/(2*n), 1 + z*z/n
    radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (x - radius)/scale, (x + radius)/scale


def compare(h, n, j, m):
    """CN minus INTL with a pointwise Newcombe interval, in percentage points."""
    p, q = h/n, j/m
    a, b = wilson(h, n)
    c, d = wilson(j, m)
    values = (p-q, p-q-hypot(p-a, d-q), p-q+hypot(b-p, q-c))
    return (h, n, percent(h, n), j, m, percent(j, m), *(round(100*x, 6) for x in values))


def run(cache, destination):
    out = external_folder(destination)
    curves, matched = [], []
    for cancer in CANCERS:
        stats = {}
        for cohort in POPS:
            barcodes = {}
            position, variant, subset = (defaultdict(int) for _ in range(3))
            for row in read(cache_path(cache, cancer, cohort)):
                bit = 1 << barcodes.setdefault(row["Tumor_Sample_Barcode"], len(barcodes))
                gene, label = row["Hugo_Symbol"], row["HGVSp_Short"]
                start = pos(label)
                if not start:
                    continue
                position[gene, start] |= bit
                variant[gene, label] |= bit
                if qualified(label, row["Variant_Classification"]):
                    subset[gene, label] |= bit
            n = len(barcodes)
            regions = region_map(position)
            primary = rank(regions)
            strategies = (primary, greedy(regions, 100), rank(position, limit=100),
                          rank(variant, limit=100))
            for k in range(1, 101):
                a, b, c, d = (r[k-1][3].bit_count() for r in strategies)
                values = [round(100*x/n, 8) for x in (a, b, c, d, a-b, a-c, a-d)]
                curves.append((cancer, cohort, k, n, a, b, c, d, *values))
            stats[cohort] = n, subset, {r[0]: i for i, r in enumerate(primary, 1)}

        n, cn, cn_rank = stats["CN"]
        m, intl, intl_rank = stats["INTL"]
        rows = []
        for gene, label in sorted(cn.keys() & intl.keys()):
            h, j = cn[gene, label].bit_count(), intl[gene, label].bit_count()
            if max(h, j) < 2:
                continue
            key = (gene, *window(pos(label)))
            first, last = key[1:]
            rows.append((cancer, gene, label, *compare(h, n, j, m), first, last,
                         cn_rank[key], intl_rank[key]))
        matched.extend(sorted(rows, key=lambda r: -abs(r[9])))

    write(out / "Ranking_comparison.tsv",
          "Cancer Cohort K N Plex_n Greedy_n Codon_n Variant_n Plex_pct Greedy_pct "
          "Codon_pct Variant_pct Plex_minus_greedy_pp Plex_minus_codon_pp Plex_minus_variant_pp",
          curves)
    write(out / "Matched_variants.tsv",
          "Cancer Gene HGVSp_Short CN_n CN_N CN_pct INTL_n INTL_N INTL_pct Difference_pp "
          "CI95_low_pp CI95_high_pp AA_start AA_end CN_rank INTL_rank", matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
