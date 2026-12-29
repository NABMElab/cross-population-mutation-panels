"""Gene frequencies, clustered comparisons, and the CRC age and KRAS analyses."""

import argparse
from collections import Counter, defaultdict
from math import hypot, sqrt
from pathlib import Path
from statistics import NormalDist

from scipy.stats import chi2_contingency, linregress, t

from common import CANCERS, GROUPS, POPS, cache_path, external_folder, read, write
from panels import load
from rank import pos, rank
from sensitivity import reference_sets


def estimate(gene_sets, barcodes, clusters, allowed):
    """Mean gene frequency and its case-clustered variance, in percent units."""
    sizes, sums = Counter(), Counter()
    for i, barcode in enumerate(barcodes):
        cluster = clusters[i]
        sizes[cluster] += 1
        sums[cluster] += len(allowed & gene_sets[barcode])
    n, m, k = len(barcodes), len(sizes), len(allowed)
    total = sum(sums.values())
    ss = sum((n * sums[j] - total * w) ** 2 for j, w in sizes.items()) / (n * n)
    variance = m / (m - 1) * ss / n**2 * (100 / k) ** 2
    return n, m, 100 * (total / n) / k, variance


def welch(stats, name, n_genes):
    """Welch comparisons with a Holm adjustment across seven cancer types."""
    results = []
    for panel, c in zip("bcdefgh", ("EC", "OV", "CC", "PCa", "LC", "CRC", "HCC")):
        a, m, x, u = stats[c, "CN", name]
        b, l, y, v = stats[c, "INTL", name]
        se = sqrt(u + v)
        df = (u + v)**2 / (u*u / (m - 1) + v*v / (l - 1))
        delta = x - y
        h = t.ppf(0.975, df) * se
        raw = 2 * t.sf(abs(delta / se), df)
        results.append([panel, c, name, n_genes, a, b, m, l, x, y, delta,
                        delta - h, delta + h, se, delta / se, df, raw])
    last = 0.0
    for j, row in enumerate(sorted(results, key=lambda r: r[-1])):
        last = min(1.0, max(last, row[-1] * (len(results) - j)))
        row.append(last)
    return results


def wilson(x, n):
    z = NormalDist().inv_cdf(0.975)
    p = x / n
    center = (x + z*z / 2) / (n + z*z)
    half = z * sqrt(n*p*(1-p) + z*z / 4) / (n + z*z)
    return p, center - half, center + half


def kras(a, n):
    """Figure 5b. Published aggregate LBDA positives in Lu et al. (2025)."""
    b, m = 22, 59
    p, lo, hi = wilson(a, n)
    q, low, high = wilson(b, m)
    d = p - q
    lower = d - hypot(p - lo, high - q)
    upper = d + hypot(hi - p, q - low)
    pv = chi2_contingency([[a, n - a], [b, m - b]], correction=True).pvalue
    return [a, n, 100*p, 100*lo, 100*hi, b, m, 100*q, 100*low, 100*high,
            100*d, 100*lower, 100*upper, pv]


def crc(rows, barcodes, regions, genes, masks, out):
    ages = defaultdict(set)
    positive = set()
    for row in rows:
        barcode = row["Tumor_Sample_Barcode"]
        if row.get("Age_At_Diagnosis"):
            ages[barcode].add(float(row["Age_At_Diagnosis"]))
        if row["Hugo_Symbol"] == "KRAS" and 11 <= pos(row["HGVSp_Short"]) <= 18:
            positive.add(barcode)
    write(out / "KRAS_11_18.tsv",
          "CN_n CN_N CN_pct CN_lower CN_upper LBDA_n LBDA_N LBDA_pct LBDA_lower LBDA_upper "
          "CN_minus_LBDA_pp Lower_pp Upper_pp P_raw", [kras(len(positive), len(barcodes))])
    if not ages:
        print("Age analyses skipped because the age field is unavailable.")
        return
    if any(len(ages[b]) != 1 for b in barcodes):
        raise ValueError("Missing or inconsistent age in the CN CRC cohort")
    young = sum(1 << i for i, b in enumerate(barcodes) if next(iter(ages[b])) <= 40)
    older = ((1 << len(barcodes)) - 1) ^ young
    sizes = young.bit_count(), older.bit_count()

    def counts(mask):
        return *sizes, (mask & young).bit_count(), (mask & older).bit_count()

    write(out / "Age_counts.tsv", "gene le40_N gt40_N le40_n gt40_n",
          ((g, *counts(masks[g])) for g in genes))
    rankings = []
    for group in (young, older):
        selected = rank({k: value & group for k, value in regions.items()}, limit=10)
        rankings.append({r[0]: j for j, r in enumerate(selected, 1)})
    keys = dict.fromkeys(k for ranking in rankings for k in ranking)
    write(out / "Age_rank.tsv", "gene start end le40_N gt40_N le40_n gt40_n le40_rank gt40_rank",
          ((*k, *counts(regions[k]), *(r.get(k, "") for r in rankings)) for k in keys))


def run(cache, destination, matrix_path):
    out = external_folder(destination)
    genes, shared, _ = reference_sets(matrix_path)
    tests, counts = [], []
    sets = {"Main505": genes, "Shared75": shared}
    totals = Counter()
    pooled = {p: Counter() for p in POPS}
    stats = {}
    for c, p in GROUPS:
        n, regions, clusters, _ = load(cache, c, p)
        barcodes = {}
        masked = defaultdict(int)
        hits = defaultdict(set)
        path = cache_path(cache, c, p)
        for row in read(path):
            b, g = row["Tumor_Sample_Barcode"], row["Hugo_Symbol"]
            i = barcodes.setdefault(b, len(barcodes))
            masked[g] |= 1 << i
            hits[b].add(g)
        if not masked.keys() <= genes:
            raise ValueError(f"Unexpected gene in {c} {p}")
        totals[p] += n
        for g in sorted(genes):
            value = masked[g].bit_count()
            pooled[p][g] += value
            counts.append((c, p, g, value, n, 100 * value / n))
        for name, eligible in sets.items():
            stats[c, p, name] = estimate(hits, barcodes, clusters, eligible)
        if (c, p) == ("CRC", "CN"):
            crc(read(path), barcodes, regions, sorted(genes), masked, out)
    fits = []
    for name, symbols in sets.items():
        tests.extend(welch(stats, name, len(symbols)))
        # Figure 2d uses CN frequencies as x and INTL frequencies as y.
        x, y = ([100 * pooled[p][g] / totals[p] for g in sorted(symbols)] for p in ("CN", "INTL"))
        fit = linregress(x, y)
        fits.append((name, len(symbols), totals["CN"], totals["INTL"], fit.slope,
                     fit.intercept, fit.rvalue ** 2))
    write(out / "Gene_counts.tsv", "Cancer Cohort Gene Carriers N Frequency_pct", counts)
    write(out / "Gene_fit.tsv", "Set Genes CN_N INTL_N Slope Intercept_pp R_squared", fits)
    write(out / "Gene_tests.tsv",
          "Panel Cancer Set Genes CN_N INTL_N CN_clusters INTL_clusters CN_mean_pct INTL_mean_pct "
          "CN_minus_INTL_pp CI95_low_pp CI95_high_pp SE_pp t_stat df P_raw P_Holm", tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gene-matrix", type=Path, required=True,
                        help="Path to the local Gene_matrix.tsv with panel memberships")
    args = parser.parse_args()
    run(args.cache, args.output, args.gene_matrix)
