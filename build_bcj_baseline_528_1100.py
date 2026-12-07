#!/usr/bin/env python3
"""
Exhaustive Classical BCJ Shifted-Appended Legendre Baseline Generator (L = 528..1100).

Generates `reference_data/legendre_baseline_both_signs_528_1100.tsv` by exhaustively
evaluating ALL primes p in [0.84*L, 1.03*L], ALL cyclic shifts r in [0, p-1], and
BOTH zero-residue signs sigma_0 in {+1, -1} using exact float64 GPU/CPU FFT energies.

This complements third-party `reference_data/legendre_baseline.tsv` (which fixed
sigma_0 = +1) so that our classical BCJ Legendre baseline is 100% consistent over
sigma_0 in {+1, -1} across the entire range L = 528..2000.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import numpy as np
import torch

from gpu_engine import exact_energy_and_C
from legendre_waterfall import make_legendre, sieve_primes


@torch.no_grad()
def build_baseline(min_L: int = 528, max_L: int = 1100) -> pathlib.Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    out = root / "reference_data" / "legendre_baseline_both_signs_528_1100.tsv"

    primes = sieve_primes(int(math.ceil(1.03 * max_L)) + 20)
    min_p = max(17, int(math.floor(0.84 * min_L)) - 5)
    leg_cache = {(p, s0): make_legendre(p, s0).astype(np.float64) for p in primes if p >= min_p for s0 in (1, -1)}

    t0 = time.perf_counter()
    lines = [
        f"# Classical unoptimized shifted-appended BCJ Legendre baseline for L={min_L}..{max_L}",
        "# Exhaustive over ALL primes p in [0.84*L, 1.03*L], ALL cyclic shifts r in [0, p-1], and BOTH sigma_0 in {+1, -1}.",
        "# L\tE\tF\tsequence(1=+1,0=-1)\tparams",
    ]
    for L in range(min_L, max_L + 1):
        p_lo = max(min_p, int(math.floor(0.84 * L)))
        p_hi = int(math.ceil(1.03 * L))
        c_primes = [p for p in primes if p_lo <= p <= p_hi]
        best_e = 10**18
        best_seq = None
        best_meta = ""
        for p in c_primes:
            rs = np.arange(p, dtype=np.int32)
            idx = (rs[:, None] + np.arange(L, dtype=np.int32)[None, :]) % p
            for s0 in (1, -1):
                arr = leg_cache[(p, s0)][idx]
                ee, _ = exact_energy_and_C(torch.from_numpy(arr).to(device))
                e_min_val, e_min_idx = torch.min(ee, dim=0)
                ev = int(e_min_val.item())
                if ev < best_e:
                    best_e = ev
                    r_best = int(e_min_idx.item())
                    best_seq = arr[r_best]
                    best_meta = f"p={p},s0={s0:+d},r={r_best}"
        assert best_seq is not None
        f_val = (L * L) / (2.0 * best_e)
        seq_01 = "".join("1" if x > 0 else "0" for x in best_seq)
        lines.append(f"{L}\t{best_e}\t{f_val:.6f}\t{seq_01}\t{best_meta}")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Generated {out} ({max_L - min_L + 1} lengths) in {time.perf_counter()-t0:.1f}s.", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build exhaustive +-1 classical BCJ Legendre baseline for L=528..1100")
    parser.add_argument("--min-L", type=int, default=528)
    parser.add_argument("--max-L", type=int, default=1100)
    args = parser.parse_args()
    build_baseline(args.min_L, args.max_L)
    return 0


if __name__ == "__main__":
    sys.exit(main())
