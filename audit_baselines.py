#!/usr/bin/env python3
"""
Independent Exhaustive Audit of the Classical Shifted-Appended Legendre Baseline
(legendre_baseline_1101_2000.tsv).

Verifies two strict properties:
  1. Overlap audit on L = 1051..1100 (50 lengths): checks whether our Golay-BCJ band
     (r/p in [0.15, 0.29] U [0.71, 0.85], p in [0.895*L, 1.002*L]) matches mdayan8's
     published legendre_baseline.tsv with 0 discrepancies!
  2. Wide-range exhaustive audit on 64 lengths across L = 1101..2000 (every 15th length
     plus key highlight lengths 1743, 1775, 1800, 2000): tests ALL p cyclic shifts r in [0, p-1]
     across a MUCH wider prime window p in [0.84*L, 1.03*L] and BOTH s0 in {+1, -1},
     checking whether ANY prime or shift outside our search window undercuts our table!
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import torch

from extend_frontier_1101_2000 import fast_energy_f32
from legendre_waterfall import make_legendre, sieve_primes
from pmbc_engine import eval_batch_energies


def load_tsv_energies(path: pathlib.Path) -> dict[int, int]:
    out: dict[int, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            out[int(parts[0])] = int(parts[1])
    return out


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    ref_dir = root / "reference_data"

    ext_1100 = load_tsv_energies(ref_dir / "legendre_baseline.tsv")
    ext_both_1100 = load_tsv_energies(ref_dir / "legendre_baseline_both_signs_528_1100.tsv")
    ext_2000 = load_tsv_energies(ref_dir / "legendre_baseline_1101_2000.tsv")

    if ext_both_1100:
        worse = sum(1 for L, e in ext_both_1100.items() if L in ext_1100 and e > ext_1100[L])
        improved_s0 = sum(1 for L, e in ext_both_1100.items() if L in ext_1100 and e < ext_1100[L])
        print(
            f"=== Audit 0: Full +-1 BCJ Legendre (528..1100) vs mdayan8 (+1-only) ===\n"
            f"  Checked {len(ext_both_1100)} lengths: {worse} worse (must be 0), "
            f"{improved_s0} strictly improved by allowing sigma_0 = -1.",
            flush=True,
        )
        assert worse == 0, f"legendre_baseline_both_signs_528_1100.tsv worse than mdayan8 on {worse} rows!"

    all_primes = [p for p in sieve_primes(2070) if p >= 880]
    p_cache = {(p, s0): make_legendre(p, s0) for p in all_primes for s0 in (1, -1)}

    t0 = time.perf_counter()

    # 1. Overlap audit on L = 1051..1100: compare s0=+1 vs mdayan8 (+1-only) AND s0 in {+1,-1} vs both-signs table
    print("=== Audit 1: Overlap Check on L = 1051..1100 (s0=+1 vs mdayan8, and s0=+-1 vs exhaustive table) ===", flush=True)
    mismatches_1 = 0
    for L in range(1051, 1101):
        ar_L = np.arange(L, dtype=np.int32)[None, :]
        cands_p1 = []
        cands_both = []
        for p in all_primes:
            if p < int(0.895 * L) or p > int(1.002 * L):
                continue
            rs = np.concatenate([
                np.arange(int(0.15 * p), int(0.29 * p) + 1, dtype=np.int32),
                np.arange(int(0.71 * p), min(p, int(0.85 * p) + 1), dtype=np.int32),
            ])
            idx = (rs[:, None] + ar_L) % p
            for s0 in (1, -1):
                sh = p_cache[(p, s0)][idx]
                Es = fast_energy_f32(sh, device, chunk=4096)
                bi = int(np.argmin(Es))
                cands_both.append((int(Es[bi]), sh[bi]))
                if s0 == 1:
                    cands_p1.append((int(Es[bi]), sh[bi]))
        cands_p1.sort(key=lambda x: x[0])
        cands_both.sort(key=lambda x: x[0])
        exact_e_p1 = int(eval_batch_energies(np.array([x[1] for x in cands_p1[:16]], dtype=np.float32), device).min())
        exact_e_both = int(eval_batch_energies(np.array([x[1] for x in cands_both[:16]], dtype=np.float32), device).min())
        if exact_e_p1 != ext_1100[L] or (ext_both_1100 and exact_e_both != ext_both_1100[L]):
            mismatches_1 += 1
            print(f"  DIFF at L={L}: p1={exact_e_p1} vs mdayan8={ext_1100[L]} | both={exact_e_both} vs tab={ext_both_1100.get(L)}", flush=True)
    print(f"Audit 1 result: {50 - mismatches_1}/50 exact matches ({mismatches_1} diffs) [{time.perf_counter()-t0:.1f}s]", flush=True)

    # 2. Wide-window ALL-SHIFT audit on 64 lengths in L = 1101..2000
    sample_Ls = sorted(set(range(1101, 2001, 15)) | {1101, 1743, 1775, 1800, 2000})
    print(f"\n=== Audit 2: Full ALL-SHIFT & Wide-Prime [0.84L, 1.03L] Check on {len(sample_Ls)} Lengths in 1101..2000 ===", flush=True)
    undercuts = 0
    for L in sample_Ls:
        ar_L = np.arange(L, dtype=np.int32)[None, :]
        cands = []
        for p in all_primes:
            if p < int(0.84 * L) or p > int(1.03 * L):
                continue
            idx = (np.arange(p, dtype=np.int32)[:, None] + ar_L) % p
            for s0 in (1, -1):
                sh = p_cache[(p, s0)][idx]
                Es = fast_energy_f32(sh, device, chunk=4096)
                bi = int(np.argmin(Es))
                cands.append((int(Es[bi]), sh[bi], p, s0, bi))
        cands.sort(key=lambda x: x[0])
        exact_es = eval_batch_energies(np.array([x[1] for x in cands[:16]], dtype=np.float32), device)
        bi = int(np.argmin(exact_es))
        wide_e = int(exact_es[bi])
        tab_e = ext_2000[L]
        if wide_e < tab_e:
            undercuts += 1
            _, _, wp, ws0, wr = cands[bi]
            print(f"  UNDERCUT at L={L}: wide_e={wide_e} < table_e={tab_e} (p={wp}, L/p={L/wp:.4f}, r/p={wr/wp:.4f}, s0={ws0:+d})", flush=True)
    print(f"Audit 2 result: {len(sample_Ls) - undercuts}/{len(sample_Ls)} confirmed exact ({undercuts} undercuts) [{time.perf_counter()-t0:.1f}s]", flush=True)
    return 0 if (mismatches_1 == 0 and undercuts == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
