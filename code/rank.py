"""Coverage-based ranking for non-overlapping coding windows.

Each distinct retained barcode is assigned one bit. A set bit records a hit.
The insertion order of keys is the final tie-breaker in the primary analysis.
"""

from collections import defaultdict
import re


def union(masks):
    merged = 0
    for mask in masks:
        merged |= mask
    return merged


def pos(label):
    """Return the first numeric position supplied in HGVSp_Short, or 0."""
    match = re.search(r"[0-9]+", label or "")
    return int(match[0]) if match else 0


def window(position, width=10, offset=0):
    """Find the 1-based inclusive codon bounds. A shifted first bin can be shorter."""
    if position < 1 or width < 1 or not 0 <= offset < width:
        raise ValueError("Expected a positive position and width, with 0 <= offset < width")
    start = ((position - 1 - offset) // width) * width + 1 + offset
    return max(1, start), start + width - 1


def region_map(bypos, width=10, offset=0):
    """Merge hits at different positions of the same gene and window."""
    regions = defaultdict(int)
    for (gene, position), mask in bypos.items():
        regions[gene, *window(position, width, offset)] |= mask
    return regions


def rank(regions, order="input", limit=None):
    """Return (region, individual count, additional count, cumulative mask) tuples.

    Compare additional hits only within tiers of equal individual counts.
    Resolve any remaining ties by order of first appearance. The optional
    label order is used only for the tie-breaking sensitivity analysis.
    """
    if order not in {"input", "label"}:
        raise ValueError("Unknown ordering")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    keys = list(regions)
    if order == "label":
        keys.sort(key=lambda k: f"{k[0]} {k[1]}-{k[2]}")
    tiers = defaultdict(list)
    for key in keys:
        tiers[regions[key].bit_count()].append(key)

    covered = 0
    result = []
    for count in sorted(tiers, reverse=True):
        tier = tiers[count]
        remaining = set(tier)
        while remaining:
            gain = -1
            for key in tier:
                if key in remaining:
                    new = (regions[key] & ~covered).bit_count()
                    if new > gain:
                        best, gain = key, new
                    if gain == count:
                        break
            if gain == 0:
                # No further target in this tier can increase cumulative coverage.
                for key in tier:
                    if key in remaining:
                        result.append((key, count, 0, covered))
                        if limit and len(result) >= limit:
                            return result
                break
            remaining.remove(best)
            covered |= regions[best]
            result.append((best, count, gain, covered))
            if limit and len(result) >= limit:
                return result
    return result


def k75(ranking, n):
    """Smallest prefix with at least 75% coverage, or None if unreachable."""
    return next((i for i, row in enumerate(ranking, 1)
                 if 4 * row[3].bit_count() >= 3 * n), None)
