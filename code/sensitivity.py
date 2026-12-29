"""Rebuild the restricted-gene and stage-stratified analyses for Table S8."""

import argparse
from collections import defaultdict
from pathlib import Path

from common import CANCERS, POPS, cache_path, external_folder, read, write
from panels import load
from rank import k75, rank, union


def reference_sets(matrix_path):
    matrix = list(read(matrix_path))
    genes = {r["Symbol"] for r in matrix}
    columns = ("MSK341", "MSK410_extract", "CSYS450", "OV450", "OV90", "EC363")
    shared = {r["Symbol"] for r in matrix if all(r[k] == "1" for k in columns)}
    if len(genes) != 505 or len(shared) != 75:
        raise ValueError("Unexpected reference gene count")
    by_cancer = {}
    for cancer in CANCERS:
        key = {"PCa": "MSK_only", "OV": "OV_set", "EC": "EC_set"}.get(cancer, "Core")
        by_cancer[cancer] = {r["Symbol"] for r in matrix if r[key] == "1"}
    return genes, shared, by_cancer


def stage_counts(path, n, fixed):
    stages = defaultdict(set)
    for row in read(path):
        observed = stages[row["Tumor_Sample_Barcode"]]
        stage = row["stage"].replace("Stage ", "")
        if stage in ("0", "I", "II", "III", "IV"):
            observed.add(stage)
    if len(stages) != n or any(len(x) > 1 for x in stages.values()):
        raise ValueError(f"Inconsistent stage information in {path.name}")
    masks = defaultdict(int)
    for i, stage in enumerate(stages.values()):
        masks[next(iter(stage), "NR")] |= 1 << i
    for s in (masks["I"] | masks["II"], masks["III"] | masks["IV"], masks["0"], masks["NR"]):
        yield (s & fixed).bit_count()
        yield s.bit_count()


def run(cache, destination, matrix_path):
    out = external_folder(destination)
    genes, shared, by_cancer = reference_sets(matrix_path)
    restricted, selected, stages = [], [], []
    for c in CANCERS:
        cohort = {}
        for p in POPS:
            n, regions, _, _ = load(cache, c, p)
            full = rank(regions, limit=20)[19][3]
            counts = list(stage_counts(cache_path(cache, c, p), n, full))
            if sum(counts[1::2]) != n or sum(counts[::2]) != full.bit_count():
                raise ValueError("Stage totals do not reconcile")
            stages.append((c, p, n, full.bit_count(), *counts))
            cohort[p] = n, regions, full

        for name, allowed in (("Main505", genes), ("Shared75", shared), ("By_cancer", by_cancer[c])):
            panels = {}
            for p in POPS:
                n, regions, full = cohort[p]
                # Restrict eligible regions. Every retained patient stays in the denominator.
                eligible = {k: v for k, v in regions.items() if k[0] in allowed}
                ordered = rank(eligible)
                first = {r[0] for r in ordered[:20]}
                panels[p] = eligible, ordered, first
                for i, (key, hits, gain, covered) in enumerate(ordered[:20], 1):
                    selected.append((c, p, name, i, *key, hits, gain, covered.bit_count(), n))

            for p, q in (("CN", "INTL"), ("INTL", "CN")):
                n, regions, full = cohort[p]
                eligible, ordered, first = panels[p]
                baseline = {r[0] for r in rank(regions, limit=20)}
                other = panels[q][2]
                local = ordered[19][3].bit_count()
                imported = union(eligible.get(k, 0) for k in other).bit_count()
                restricted.append((
                    c, p, name, len(allowed), n, union(eligible.values()).bit_count(),
                    full.bit_count(), local, round(100 * local / n, 8),
                    round(100 * (local - full.bit_count()) / n, 8),
                    k75(ordered, n) or "Not_reached", len(first & baseline), len(first & other),
                    imported, round(100 * imported / n, 8), round(100 * (local - imported) / n, 8)
                ))

    write(out / "S8A_gene_sets.tsv",
          "Cancer Cohort Set Genes N Any_mapped Original20_hits Reranked20_hits Reranked20_pct "
          "Change_pp K75 Retained_from_full20 Shared_CN_INTL_targets Other_panel_hits "
          "Other_panel_pct Local_minus_other_pp", restricted)
    write(out / "S8A_targets.tsv",
          "Cancer Cohort Set Rank Gene AA_start AA_end Individual Additional Cumulative N", selected)
    write(out / "S8B_stage.tsv",
          "Cancer Cohort N Hit20 I_II_hit I_II_N III_IV_hit III_IV_N Zero_hit Zero_N NR_hit NR_N",
          stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gene-matrix", type=Path, required=True,
                        help="Path to the local Gene_matrix.tsv with panel memberships")
    args = parser.parse_args()
    run(args.cache, args.output, args.gene_matrix)
