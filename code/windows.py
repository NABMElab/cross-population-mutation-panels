"""Reproduce the primary ranking and region-level sensitivity analyses."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from common import FIELDS, GROUPS, cache_path, external_folder, percent, read, write
from rank import k75, pos, rank, region_map, window

TX = ("Transcript_ID", "transcript", "Transcript.ID", "Feature", "RefSeq")
GENOMIC = ("HGVSc", "NCBI_Build", "Chromosome", "Start_Position", "End_Position",
           "Reference_Allele", "Tumor_Seq_Allele2")


def source(cancer, cohort, row):
    value = row["Group"]
    if not value and (cancer, cohort) == ("LC", "CN"):
        return "OM"
    labels = {"OrigiMed": "OM", "TCGA": "GDC",
              "Chinese": "OV pooled" if cancer == "OV" else cancer + " series"}
    return labels.get(value, value)


def prep(folder, cancer, cohort):
    rows = list(read(cache_path(folder, cancer, cohort)))
    barcodes = {}
    labels = defaultdict(set)
    for row in rows:
        barcode = row["Tumor_Sample_Barcode"]
        barcodes.setdefault(barcode, len(barcodes))
        group = source(cancer, cohort, row)
        if group:
            labels[barcode].add(group)
    if any(len(labels[b]) != 1 for b in barcodes):
        raise ValueError(f"Ambiguous or missing source in {cancer} {cohort}")
    for row in rows:
        barcode = row["Tumor_Sample_Barcode"]
        row["bit"] = 1 << barcodes[barcode]
        row["src"] = next(iter(labels[barcode]))
    return rows, len(barcodes)


def braf(row):
    """The site-specific relabeling is confined to a separate sensitivity run."""
    return (row["Hugo_Symbol"] == "BRAF" and row["NCBI_Build"] == "GRCh38"
            and row["Chromosome"].removeprefix("chr") == "7"
            and row["Start_Position"] == "140753336"
            and row["Reference_Allele"] == "A" and row["Tumor_Seq_Allele2"] == "T")


def hits(ranking, k):
    return ranking[k - 1][3].bit_count()


def labels(targets):
    return ",".join(f"{g} {lo}-{hi}" for g, lo, hi in sorted(targets)) or "-"


def run(folder, destination, annotations=False):
    out = external_folder(destination)
    ranked, offsets, shifted_targets, sensitivity, lengths = [], [], [], [], []
    annotations_by_class, transcripts, assignments = [], [], []
    top = {}
    for cancer, cohort in GROUPS:
        rows, n = prep(folder, cancer, cohort)
        group = (cancer, cohort)
        original, alternate = defaultdict(int), defaultdict(int)
        classes, tx_counts, by_annotation = Counter(), Counter(), defaultdict(int)
        changed = 0
        for row in rows:
            gene = row["Hugo_Symbol"]
            label = row["HGVSp_Short"]
            position = pos(label)
            bit = row["bit"]
            variant_class = row["Variant_Classification"]
            classes[variant_class, bool(position)] += 1
            if position:
                original[gene, position] |= bit
                change = braf(row) and label == "p.V640E"
                if change:
                    changed |= bit
                alternate[gene, 600 if change else position] |= bit
            if annotations:
                tx = tuple(row[k] or "NA" for k in TX)
                tx_counts[row["src"], gene, *tx] += 1
                genomic_fields = tuple(row[k] or "NA" for k in GENOMIC)
                key = (row["src"], gene, label or "NA", variant_class, *genomic_fields, *tx)
                by_annotation[key] |= bit

        for name in sorted({key[0] for key in classes}):
            known, missing = classes[name, True], classes[name, False]
            annotations_by_class.append((*group, name, known + missing, known, missing))
        regions = region_map(original)
        primary = rank(regions)
        if len(primary) < 20 or hits(primary, len(primary)) != n:
            raise ValueError(f"Unexpected post-filter coverage for {cancer} {cohort}")
        for i, ((gene, start, end), count, gain, covered) in enumerate(primary, 1):
            total = covered.bit_count()
            ranked.append((*group, i, gene, start, end, 3 * start - 2, 3 * end,
                           count, gain, total, n, percent(total, n)))

        if annotations:
            lookup = {key: i for i, (key, *_) in enumerate(primary, 1)}
            for key, value in sorted(tx_counts.items()):
                transcripts.append((*group, *key, value))
            for (src, gene, label, *other), mask in by_annotation.items():
                position = pos(label)
                lo, hi = window(position) if position else ("NA", "NA")
                index = lookup.get((gene, lo, hi), "NA")
                assignments.append((*group, src, index, gene, lo, hi, position or "NA",
                                    label, *other, mask.bit_count()))

        scenarios = [("Primary", primary), ("Label_order", rank(regions, "label", 500)),
                     ("BRAF_single_site", rank(region_map(alternate), limit=500))]
        for scenario, run_list in scenarios:
            selected = {row[0] for row in run_list[:20]}
            top[cancer, cohort, scenario] = selected
            base = top[cancer, cohort, "Primary"]
            h = hits(run_list, 20)
            relabeled = changed.bit_count() if scenario == "BRAF_single_site" else 0
            sensitivity.append([*group, scenario, n, relabeled, h, percent(h, n), k75(run_list, n),
                                len(selected & base), 0, labels(selected - base), labels(base - selected)])

        for width in (4, 6, 8, 10, 15, 20):
            trial = primary if width == 10 else rank(region_map(original, width), limit=1000)
            h = hits(trial, 20)
            lengths.append((*group, width, 3 * width, n, h, percent(h, n), k75(trial, n)))

        for shift in range(10):
            trial = primary if shift == 0 else rank(region_map(original, 10, shift), limit=1000)
            k = k75(trial, n)
            mask, base_mask = trial[19][-1], primary[19][-1]
            h = mask.bit_count()
            offsets.append((*group, shift, shift * 3, n, h, percent(h, n),
                            percent(h - base_mask.bit_count(), n), k, hits(trial, k),
                            (mask & ~base_mask).bit_count(), (base_mask & ~mask).bit_count()))
            for i, (key, count, gain, covered) in enumerate(trial[:20], 1):
                shifted_targets.append((*group, shift, i, *key, count, gain, covered.bit_count()))
        print(cancer, cohort, n, "profiles,", len(primary), "ranked plexes", flush=True)

    for item in sensitivity:
        cancer, _, scenario = item[:3]
        item[9] = len(top[cancer, "CN", scenario] & top[cancer, "INTL", scenario])
    write(out / "Ranked_regions.tsv", FIELDS, ranked)
    write(out / "Annotation_counts.tsv", "Cancer Cohort Class Rows Assigned Unassigned",
          annotations_by_class)
    write(out / "Window_offsets.tsv",
          "Cancer Cohort Offset_codons Offset_nt N Hits20 Coverage20_pct Change_pp "
          "K75 Hits_at_K75 Gained Lost", offsets)
    write(out / "Offset_targets.tsv",
          "Cancer Cohort Offset_codons Rank Gene AA_start AA_end Individual Added Cumulative",
          shifted_targets)
    write(out / "Window_lengths.tsv", "Cancer Cohort Codons Coding_nt N Hits20 Coverage20_pct K75",
          lengths)
    write(out / "Sensitivity.tsv",
          "Cancer Cohort Rule N Relabeled Hits20 Coverage20_pct K75 Same_as_primary20 "
          "CN_INTL_shared20 Entered Left", sensitivity)
    if annotations:
        write(out / "Assignments.tsv",
              "Cancer Cohort Source Region_rank Gene AA_start AA_end Position HGVSp_Short "
              "Class HGVSc Build_label Chromosome Start End Ref Alt Transcript_ID "
              "transcript_source Transcript_dot_ID Feature RefSeq Count", assignments)
        write(out / "Transcripts.tsv",
              "Cancer Cohort Source Gene Transcript_ID transcript_source Transcript_dot_ID "
              "Feature RefSeq Rows", transcripts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--annotations", action="store_true",
                        help="Also produce detailed annotation tables for private review")
    args = parser.parse_args()
    run(args.cache, args.output, args.annotations)
