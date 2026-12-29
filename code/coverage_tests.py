"""Recreate the 28 fixed-panel comparisons from the public ranked lists."""

import argparse
from pathlib import Path

from scipy.stats import chi2_contingency

from common import MAIN, external_folder, write
from lists import load_public

PANELS = (("CRC", "4c"), ("OV", "4d"), ("EC", "4e"), ("LC", "4f"),
          ("HCC", "S20a"), ("CC", "S20b"), ("PCa", "S20c"))
HEADER = "Panel Cancer K CN_hit CN_N CN_pct INTL_hit INTL_N INTL_pct Delta_pp"


def tests(counts, with_intervals=False):
    """Yates-corrected Pearson tests and Holm adjustment across all 28 tests."""
    results = []
    for cancer, panel in PANELS:
        for k in MAIN:
            row = counts[cancer, k]
            a, n, b, m = [int(row[x]) for x in ("CN_hits", "N_CN", "INTL_hits", "N_INTL")]
            raw = chi2_contingency([[a, n-a], [b, m-b]], correction=True).pvalue
            result = [panel, cancer, k, a, n, row["CN_pct"], b, m, row["INTL_pct"], row["Delta_pp"]]
            if with_intervals:
                result.extend([row["Reselected_Delta_lo"], row["Reselected_Delta_hi"]])
            results.append([*result, raw])
    last = 0.0
    for j, row in enumerate(sorted(results, key=lambda r: r[-1])):
        last = min(1.0, max(last, row[-1] * (len(results) - j)))
        symbol = "***" if last < 0.001 else "**" if last < 0.01 else "*" if last < 0.05 else "NS"
        row.extend([last, symbol])
    return results


def run(destination):
    out = external_folder(destination)
    groups = load_public()
    counts = {}
    for cancer, _ in PANELS:
        for k in MAIN:
            a, b = (groups[cancer, p][k - 1] for p in ("CN", "INTL"))
            x, y = (100 * int(r["Cumulative"]) / int(r["N"]) for r in (a, b))
            counts[cancer, k] = {
                "N_CN": a["N"], "N_INTL": b["N"], "CN_hits": a["Cumulative"],
                "INTL_hits": b["Cumulative"], "CN_pct": x, "INTL_pct": y, "Delta_pp": x - y,
            }
    write(out / "S7_fixed.tsv", HEADER + " P_raw P_Holm Symbol", tests(counts))
    print("Wrote 28 fixed-panel comparisons to", out / "S7_fixed.tsv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
