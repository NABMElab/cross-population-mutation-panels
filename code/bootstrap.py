"""Independent within-cohort cluster resampling for S5 and S7.
Use a private cache and a fresh output folder outside the repository.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from heapq import heapify, heappop, heappush
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix

from common import BUDGET, CANCERS, MAIN, POPS, external_folder, read, write
from coverage_tests import HEADER, tests
from panels import load
from rank import rank

SEED = 4776475
B = 5000
TOP = 100
CHUNK = 128


def batches(seed, widths, size=B):
    """Standard MT19937-64 draws, paired by replicate. Use rejection before modulo.
    The state recurrence is computed in blocks of 156 by NumPy to preserve
    the simulation draw order associated with the original seed.
    """
    init = [seed]
    for _ in range(1, 312):
        u = init[-1]
        init.append((6364136223846793005 * (u ^ u >> 62) + len(init)) % 2 ** 64)
    state = np.array(init, dtype=np.uint64)

    def stream(blocks):
        nonlocal state
        x = np.empty((blocks + 2) * 156, dtype=np.uint64)
        x[:312] = state
        for j in range(0, 156 * blocks, 156):
            v = x[j:j + 156] & 18446744071562067968 | x[j + 1:j + 157] & 2147483647
            x[j + 312:j + 468] = x[j + 156:j + 312] ^ v >> 1 ^ (v & 1) * np.uint64(13043109905998158313)
        state = x[-312:].copy()
        y = x[312:]
        y ^= y >> 29 & 6148914691236517205
        y ^= y << 17 & 8202884508482404352
        y ^= y << 37 & 18444473444759240704
        y ^= y >> 43
        return y
    remainder = np.empty(0, dtype=np.uint64)
    limits = np.concatenate([np.full(m, 2 ** 64 % m, dtype=np.uint64) for m in widths])
    for start in range(0, size, CHUNK):
        nr = min(CHUNK, size - start)
        want = nr * sum(widths)
        raw = np.concatenate((remainder, stream((want + 155) // 156)))
        while True:
            bad = np.flatnonzero(raw[:want].reshape(nr, -1) < limits)
            if not len(bad):
                break
            raw = np.delete(raw, bad[0])
            if raw.size < want:
                raw = np.concatenate((raw, stream(1)))
        remainder = raw[want:].copy()
        draw = raw[:want].reshape(nr, -1)
        counts = []
        j = 0
        for m in widths:
            v = (draw[:, j:j + m] % m).astype(np.int64) + np.arange(nr)[:, None] * m
            counts.append(np.bincount(v.ravel(), minlength=m * nr).reshape(nr, m).astype(np.int32))
            j += m
        yield counts


def members(bits):
    while bits:
        one = bits & -bits
        yield (one.bit_length() - 1)
        bits ^= one


def fit(src, c, p):
    """Sparse region-by-profile incidence matrix for one cohort."""
    n, features, groups, _ = load(src, c, p)
    keys = list(features)
    masks = list(features.values())
    idx = []
    ptr = [0]
    for bit in masks:
        idx.extend(members(bit))
        ptr.append(len(idx))
    mat = csr_matrix((np.ones(len(idx), dtype=np.int32), idx, ptr), shape=(len(keys), n))
    canonical = [item[0] for item in rank(features, limit=TOP)]
    return (keys, masks, features, np.asarray(groups), mat, canonical)


def layer(w):
    """Encode resampling multiplicities as bit planes for weighted counts."""
    return [int.from_bytes(np.packbits(w >> k & 1, bitorder='little').tobytes(), 'little')
            for k in range(int(w.max()).bit_length())]


def weight(bits, planes):
    return sum(((bits & mask).bit_count() << k for k, mask in enumerate(planes)))


def select(f, planes, keys, masks):
    """Keep all ties at the cutoff. Within a tier, update gains using a heap."""
    cutoff = int(np.partition(f, -TOP)[-TOP])
    if cutoff < 1:
        raise ValueError('Fewer than 100 regions with positive support')
    cand = np.flatnonzero(f >= cutoff)
    bins = {}
    for j, x in zip(cand.tolist(), f[cand].tolist()):
        bins.setdefault(x, []).append(j)
    seen = 0
    sel = []
    for freq in sorted(bins, reverse=True):
        remaining = []
        for j in bins[freq]:
            m = masks[j]
            if not seen & m or not weight(seen & m, planes):
                sel.append(keys[j])
                seen |= m
                if len(sel) == TOP:
                    return sel
            else:
                remaining.append((1 - freq, j))
        # A gain can only decrease. Recompute it when an upper bound reaches the top.
        heapify(remaining)
        while remaining:
            negative_bound, j = heappop(remaining)
            m = masks[j]
            neg = -weight(m & ~seen, planes)
            if remaining and (neg, j) > remaining[0]:
                heappush(remaining, (neg, j))
            else:
                sel.append(keys[j])
                seen |= m
                if len(sel) == TOP:
                    return sel
    raise AssertionError('Incomplete ranking')


def union_series(panel, features):
    cov = 0
    acc = []
    a = 0
    for k in BUDGET:
        for item in panel[a:k]:
            cov |= features.get(item, 0)
        acc.append(cov)
        a = k
    return acc


def one(arg):
    """Run 5,000 paired evaluations for one cancer type."""
    c, src = arg
    t = time.time()
    cohort = [fit(src, c, p) for p in POPS]
    sizes = [max(d[3]).item() + 1 for d in cohort]
    base = [d[-1] for d in cohort]
    top = [set(r[:20]) for r in base]
    orig = [[union_series(v, d[2]) for v in base] for d in cohort]

    def record(fitpanels, wt, planes, oob):
        # Fixed, reselected and held-out counts, local before transferred in each pair.
        new = [set(r[:20]) for r in fitpanels]
        result = [len(new[0] & new[1]), len(new[0] & top[0]), len(new[1] & top[1])]
        for j, d in enumerate(cohort):
            local = union_series(fitpanels[j], d[2])
            other = union_series(fitpanels[1 - j], d[2])
            n = wt[j].sum().item()
            for v in [orig[j][j], orig[j][1 - j], local, other]:
                result.extend([n] + [weight(m, planes[j]) for m in v])
            for v in [local, other]:
                result.extend([oob[j].bit_count()] + [(m & oob[j]).bit_count() for m in v])
        return result
    whole = [np.ones(len(d[3]), dtype=np.int32) for d in cohort]
    masks = [(1 << len(w)) - 1 for w in whole]
    output = [record(base, whole, [[m] for m in masks], masks)]
    # Draw independently for each cohort and keep linked samples together.
    for counts in batches(SEED + CANCERS.index(c), sizes):
        w = [np.ascontiguousarray(v[:, d[3]]) for v, d in zip(counts, cohort)]
        freqs = [(d[4] @ v.T).T.copy() for v, d in zip(w, cohort)]
        for a, b, f, g in zip(*w, *freqs):
            weights = [a, b]
            planes = [layer(v) for v in weights]
            oob = [int.from_bytes(np.packbits(v == 0, bitorder='little').tobytes(), 'little') for v in weights]
            selected = [select(ff, l, d[0], d[1]) for ff, l, d in zip((f, g), planes, cohort)]
            output.append(record(selected, weights, planes, oob))
    arr = np.asarray(output, dtype=int)
    assert arr.shape == (B + 1, 87)
    print(c, B, 'replicates in', round(time.time() - t, 1), 'seconds', flush=True)
    return (c, arr)


def quant(t):
    return list(np.round(np.percentile(t, [2.5, 97.5], method='linear'), 7))


def describe(t):
    return [round(t.mean(), 7), *quant(t)]


def write_tables(results, out):
    """Write fixed-panel, stability, held-out, and coverage comparison tables."""
    out.mkdir(exist_ok=True, parents=True)
    ci = []
    stable = []
    cross = []
    rows = []
    comp = []
    # Row zero contains the observed data. Only the later rows are resamples.
    for c, A in results:
        ov = A[:, 0] * 5
        stable.append([c, ov[0], *describe(ov[1:]), *describe(A[1:, 1] * 5), *describe(A[1:, 2] * 5)])
        all_res = A[:, 3:].reshape(B + 1, 2, 6, 7)
        for j, p in enumerate(POPS):
            R = all_res[:, j, :, :]
            for t, k in enumerate(BUDGET, 1):
                assert np.all(R[:, ::2, 0] == R[:, 1::2, 0]) and R[:, :, 0].min() > 0
                a, b, s, u, x, y = (100.0 * R[1:, :, t] / R[1:, :, 0]).T
                n = R[0, 0, 0]
                hits = R[0, 0, t]
                foreign = R[0, 1, t]
                ci.append([c, k, p, n, hits, round(100 * int(hits) / n, 8), *quant(a),
                           foreign, round(100 * int(foreign) / n, 8), *quant(b),
                           round(100 * int(hits - foreign) / n, 8), *quant(a - b)])
                cross.append([c, k, p, *describe(s), *describe(u), *describe(s - u),
                              *describe(x), *describe(y), *describe(x - y)])
        for t, k in enumerate(BUDGET, 1):
            if k not in MAIN:
                continue
            val = 100.0 * all_res[:, :, :, t] / all_res[:, :, :, 0]
            assert np.all(val[0, :, 0] == val[0, :, 2])
            result = [c, k, *all_res[0, :, 0, 0], *all_res[0, :, 0, t], *val[0, :, 0], val[0, 0, 0] - val[0, 1, 0]]
            for j in (0, 2, 4):
                x, y = val[1:, :, j].T
                result.extend([*describe(x), *describe(y), *describe(x - y)])
            rows.append(result)
        t = BUDGET.index(20) + 1
        for j, p in enumerate(POPS):
            ov = A[1:, j + 1] * 5
            x, y = (100 * all_res[1:, j, 4:, t] / all_res[1:, j, 4:, 0]).T
            comp.append([c, p, A[0, 0] * 5, *describe(A[1:, 0] * 5), *describe(ov),
                         *describe(x), *describe(y), *describe(x - y)])

    def columns(names):
        return " ".join(f"{g}_{stat}" for g in names for stat in ("mean", "lo", "hi"))

    write(out / "S5AB_fixed.tsv",
          "Cancer K Evaluation N Local_n Local_pct Local_lo Local_hi Imported_n Imported_pct "
          "Imported_lo Imported_hi Delta_pp Delta_lo Delta_hi", ci)
    write(out / "S5C_stability.tsv",
          "Cancer Overlap_pct " + columns(["Overlap", "CN_retained", "INTL_retained"]), stable)
    write(out / "S5D_reselection.tsv",
          "Cancer K Evaluation " + columns(["Training_pct", "Transfer_pct", "Training_minus_transfer_pp",
                                            "OOB_local_pct", "OOB_imported_pct", "OOB_delta_pp"]), cross)
    write(out / "Bootstrap_check_S5.tsv",
          "Cancer Cohort Observed " + columns(["Overlap", "Retention", "Own_OOB", "Other_OOB", "Delta_OOB"]),
          comp)
    pairs = [f"{g}_{q}" for g in ("Fixed", "Reselected", "OOB") for q in ("CN", "INTL", "Delta")]
    write(out / "Bootstrap_differences.tsv",
          "Cancer K N_CN N_INTL CN_hits INTL_hits CN_pct INTL_pct Delta_pp " + columns(pairs), rows)
    counts = {(r["Cancer"], int(r["K"])): r for r in read(out / "Bootstrap_differences.tsv")}
    write(out / "Table_S7.tsv", HEADER + " Reselect_L Reselect_U P_raw P_Holm Symbol",
          tests(counts, with_intervals=True))


def run(cache, destination, workers=4):
    out = external_folder(destination)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        write_tables(pool.map(one, [(c, cache) for c in CANCERS]), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.cache, args.output, args.workers)
