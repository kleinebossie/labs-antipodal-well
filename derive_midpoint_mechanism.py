#!/usr/bin/env python3
"""
Uniform Exact Structural & Scaling Analysis of the Antipodal Square-Well Mechanism.

Evaluates ALL primes under ONE 100% uniform protocol at the Borwein-Choi-Jedwab (BCJ)
optimum (t* = 0.057828, f* = 0.221086, testing only sigma_0 in {+1, -1}) — eliminating any
multi-shift finite-size cherry-picking across decades — and writes both datasets used by
plot_results.py:
  1. results/midpoint_mechanism.json:
       - Ensemble spatial barrier profile across ALL 144 primes in [500, 1500]
         (72 p == 1 mod 4 vs 72 p == 3 mod 4) using 100 fine bins AND exact
         inside/outside I_anti statistics (no coarse-bin edge-straddling artifacts).
       - Fine 100-bin square-well profile at p = 100,049 (L = 105,834) at (t*, f*).
  2. results/waterfall_scaling_law.json:
       - Uniform single-point (t*, f*) exact float64 GPU steepest-descent scaling
         from p = 101 (L = 106) to p = 200,009 (L = 211,575) for both p == 1 (mod 4)
         and p == 3 (mod 4) controls.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

from analyze_waterfall_scaling import BCJ_ASYMP_F, gpu_steepest_descent_f64
from gpu_engine import compute_A_from_S, exact_energy_and_C, next_pow2
from legendre_waterfall import make_legendre, sieve_primes

BCJ_T_OPT = 0.057828
BCJ_F_OPT = 0.221086


@torch.no_grad()
def analyze_spatial_profile(device: torch.device) -> dict[str, Any]:
    """Measure DeltaE(i)/(4L) and neg_prob across fine bins (aligned cleanly to I_anti) for ALL 144 primes in [500, 1500]."""
    primes = [p for p in sieve_primes(1500) if p >= 500]
    # Construct bin edges aligned EXACTLY to the theoretical BCJ antipodal window edges:
    # lo_th = 1 / (2 * (1 + t*)) = 0.472668..., hi_th = 1 - lo_th = 0.527332...
    # Divide [0, lo_th] into 24 bins (~0.0197 each), [lo_th, hi_th] into 4 bins (~0.0137 each),
    # and [hi_th, 1.0] into 24 bins (~0.0197 each) => ZERO bins straddling the cliff edges!
    lo_th = 1.0 / (2.0 * (1.0 + BCJ_T_OPT))
    hi_th = 1.0 - lo_th
    edges = np.concatenate([
        np.linspace(0.0, lo_th, 25)[:-1],
        np.linspace(lo_th, hi_th, 5)[:-1],
        np.linspace(hi_th, 1.0, 25),
    ])
    n_bins = len(edges) - 1
    bin_centers = [round(float(0.5 * (edges[b] + edges[b + 1])), 5) for b in range(n_bins)]
    bin_widths = [round(float(edges[b + 1] - edges[b]), 5) for b in range(n_bins)]

    stats: dict[str, Any] = {
        "operating_point": {"t": BCJ_T_OPT, "f": BCJ_F_OPT, "lo_theo": round(lo_th, 6), "hi_theo": round(hi_th, 6)},
        "bin_edges": [round(float(e), 6) for e in edges],
        "bin_widths": bin_widths,
    }

    for mod_val, label in [(1, "p_1mod4"), (3, "p_3mod4")]:
        ps = [p for p in primes if p % 4 == mod_val]
        bin_min_d = [[] for _ in range(n_bins)]
        bin_neg_frac = [[] for _ in range(n_bins)]
        in_window_neg = []
        out_window_neg = []

        for p in ps:
            L = int(math.floor((1.0 + BCJ_T_OPT) * p))
            r = int(math.floor(BCJ_F_OPT * p))
            b_plus = make_legendre(p, 1)[(r + np.arange(L, dtype=np.int32)) % p]
            b_minus = make_legendre(p, -1)[(r + np.arange(L, dtype=np.int32)) % p]
            S2 = torch.from_numpy(np.stack([b_plus, b_minus]).astype(np.float64)).to(device)
            E2, C2 = exact_energy_and_C(S2)
            best_idx = 0 if int(E2[0]) <= int(E2[1]) else 1
            S = S2[best_idx : best_idx + 1]
            C = C2[best_idx : best_idx + 1].to(torch.float64)

            N_fft = next_pow2(2 * L)
            A = compute_A_from_S(S, N_fft).to(torch.int64)
            Sf = torch.fft.rfft(S, n=N_fft)
            Cf = torch.fft.rfft(C, n=N_fft)
            W = torch.round(torch.fft.irfft(2.0 * Sf * Cf.real, n=N_fft)[:, :L]).to(torch.int64)
            deltas = (4 * (L - 1) + 8 * A - 4 * S.to(torch.int64) * W)[0].cpu().numpy()

            zero_pos = (p - r) % p
            idx_arr = np.arange(L, dtype=np.int64)
            lo_a, hi_a = 2 * p - L - 2 * r + 1, p - 2 * r
            non_zero = idx_arr != zero_pos
            in_mask = non_zero & (idx_arr >= lo_a) & (idx_arr <= hi_a)
            out_mask = non_zero & ~in_mask
            in_window_neg.append(float(np.mean(deltas[in_mask] < 0)))
            out_window_neg.append(float(np.mean(deltas[out_mask] < 0)))

            # Align finite-p integer endpoints [lo_a, hi_a] cleanly onto asymptotic [lo_th, hi_th]
            # (shift < 2/p <= 0.004) so integer floor rounding never leaks an interior bit across the cliff edge.
            aligned_x = np.empty(L, dtype=np.float64)
            left_m = idx_arr < lo_a
            mid_m = (idx_arr >= lo_a) & (idx_arr <= hi_a)
            right_m = idx_arr > hi_a
            aligned_x[left_m] = (idx_arr[left_m] / float(lo_a)) * lo_th
            aligned_x[mid_m] = lo_th + ((idx_arr[mid_m] - lo_a + 0.5) / float(hi_a - lo_a + 1)) * (hi_th - lo_th)
            aligned_x[right_m] = hi_th + ((idx_arr[right_m] - hi_a) / float(L - hi_a)) * (1.0 - hi_th)

            for b in range(n_bins):
                lo, hi = edges[b], edges[b + 1]
                if b == n_bins - 1:
                    mask = non_zero & (aligned_x >= lo) & (aligned_x <= hi)
                else:
                    mask = non_zero & (aligned_x >= lo) & (aligned_x < hi)
                if mask.any():
                    bin_min_d[b].append(float(deltas[mask].min()) / (4.0 * L))
                    bin_neg_frac[b].append(float(np.mean(deltas[mask] < 0)))

        stats[label] = {
            "num_primes": len(ps),
            "bin_centers": bin_centers,
            "mean_min_delta_over_4L": [round(float(np.mean(x)), 5) for x in bin_min_d],
            "neg_delta_prob": [round(float(np.mean(x)), 6) for x in bin_neg_frac],
            "exact_in_window_neg_prob": round(float(np.mean(in_window_neg)), 6),
            "exact_out_window_neg_prob": round(float(np.mean(out_window_neg)), 6),
        }

    # Fine 100-bin window-aligned square-well barrier profile at p = 100,049 (L = 105,834) at exact (t*, f*):
    # 47 bins on [0, lo_a), 6 bins on [lo_a, hi_a + 1), 47 bins on [hi_a + 1, L) => ZERO bins straddling cliff edges!
    p = 100049
    L = int(math.floor((1.0 + BCJ_T_OPT) * p))
    r0 = int(math.floor(BCJ_F_OPT * p))
    arr = make_legendre(p, -1)[(r0 + np.arange(L, dtype=np.int32)) % p]
    S = torch.from_numpy(arr.astype(np.float64)).unsqueeze(0).to(device)
    N_fft = next_pow2(2 * L)
    _, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float64)
    A = compute_A_from_S(S, N_fft).to(torch.int64)
    Sf = torch.fft.rfft(S, n=N_fft)
    Cf = torch.fft.rfft(C, n=N_fft)
    W = torch.round(torch.fft.irfft(2.0 * Sf * Cf.real, n=N_fft)[:, :L]).to(torch.int64)
    d = (4 * (L - 1) + 8 * A - 4 * S.to(torch.int64) * W)[0].cpu().numpy() / (4.0 * L)
    lo_a, hi_a = 2 * p - L - 2 * r0 + 1, p - 2 * r0
    idx_edges = np.concatenate([
        np.rint(np.linspace(0, lo_a, 48)).astype(np.int64)[:-1],
        np.rint(np.linspace(lo_a, hi_a + 1, 7)).astype(np.int64)[:-1],
        np.rint(np.linspace(hi_a + 1, L, 48)).astype(np.int64),
    ])
    bins_x, bins_mean, bins_min, bins_neg = [], [], [], []
    zp = p - r0
    for b in range(len(idx_edges) - 1):
        i0, i1 = int(idx_edges[b]), int(idx_edges[b + 1])
        seg = d[i0:i1]
        if i0 <= zp < i1:
            seg = np.delete(seg, zp - i0)
        bins_x.append(round(0.5 * (i0 + i1) / float(L), 5))
        bins_mean.append(round(float(seg.mean()), 5))
        bins_min.append(round(float(seg.min()), 5))
        bins_neg.append(round(float((seg < 0).mean()), 6))

    stats["fine_100k"] = {
        "p": p,
        "L": L,
        "r": r0,
        "antipodal_lo": round(lo_a / L, 5),
        "antipodal_hi": round(hi_a / L, 5),
        "x": bins_x,
        "mean_delta_over_4L": bins_mean,
        "min_delta_over_4L": bins_min,
        "neg_prob": bins_neg,
    }
    return stats


@torch.no_grad()
def compute_uniform_scaling_to_211k(root: pathlib.Path, device: torch.device) -> list[dict[str, Any]]:
    """
    100% uniform single-point (t*, f*) scaling law from p = 101 to p = 200,009.
    Every prime is evaluated identically: L = floor((1+t*)*p), r = floor(f**p), sigma_0 in {+1, -1},
    followed by exact float64 GPU steepest descent.
    """
    primes_1 = [
        101, 149, 197, 257, 313, 373, 409, 461,
        509, 521, 541, 569, 593, 613, 641,
        701, 769, 809, 881, 929, 1009, 1201,
        1409, 1601, 1801, 2017, 2521, 3001, 3517, 4001,
        5009, 6029, 7001, 8009, 10009, 15013, 20021, 30013,
        50021, 100049, 150001, 200009,
    ]
    primes_3 = [
        503, 523, 719, 1019, 2003, 3011, 4003,
        5003, 7019, 8011, 10007, 20011, 50023, 100003, 200003,
    ]

    results: list[dict[str, Any]] = []
    for p in primes_1 + primes_3:
        m4 = p % 4
        L = int(math.floor((1.0 + BCJ_T_OPT) * p))
        r0 = int(math.floor(BCJ_F_OPT * p))
        comb = np.stack(
            [make_legendre(p, s0)[(r0 + np.arange(L, dtype=np.int32)) % p] for s0 in (1, -1)],
            axis=0,
        )
        raw_E = exact_energy_and_C(torch.from_numpy(comb.astype(np.float64)).to(device))[0].cpu().numpy()
        e_raw = int(raw_E.min())

        pol_S, pol_E = gpu_steepest_descent_f64(comb, device, max_steps=1500 if p >= 10000 else 300)
        # Prefer sigma0 = -1 on exact ties so zero-residue starting convention matches verify_theorem.py
        bi = 1 if int(pol_E[1]) <= int(pol_E[0]) else 0
        e_pol = int(pol_E[bi])
        f_pol = (L * L) / (2.0 * e_pol)
        f_raw = (L * L) / (2.0 * e_raw)

        orig = comb[bi]
        diffs = np.flatnonzero(orig != pol_S[bi])
        lo_a, hi_a = 2 * p - L - 2 * r0 + 1, p - 2 * r0
        zero_flips = [int(i) for i in diffs if ((r0 + int(i)) % p) == 0]
        nonzero = [int(i) for i in diffs if ((r0 + int(i)) % p) != 0]
        in_anti = sum(1 for i in nonzero if lo_a <= i <= hi_a)

        results.append({
            "p": p,
            "p_mod_4": m4,
            "L": L,
            "ratio": round(L / p, 6),
            "r_best": r0,
            "r_over_p": round(r0 / p, 6),
            "sigma0_best": 1 if bi == 0 else -1,
            "raw_best_E": e_raw,
            "raw_best_F": round(f_raw, 6),
            "waterfall_E": e_pol,
            "waterfall_F": round(f_pol, 6),
            "delta_F_over_raw": round(f_pol - f_raw, 6),
            "delta_F_over_BCJ": round(f_pol - BCJ_ASYMP_F, 6),
            "zero_flip_count": int(len(zero_flips)),
            "nonzero_flip_count": int(len(nonzero)),
            "in_antipodal_count": int(in_anti),
            "out_antipodal_count": int(len(nonzero) - in_anti),
            "antipodal_window_norm": [round(lo_a / L, 5), round(hi_a / L, 5)],
            "nonzero_flip_norm_positions": [round(i / L, 4) for i in nonzero[:20]],
        })

    results.sort(key=lambda x: (x["p_mod_4"], x["p"]))
    sc_path = root / "results" / "waterfall_scaling_law.json"
    sc_path.write_text(
        json.dumps(
            {
                "protocol": f"uniform_single_point(t={BCJ_T_OPT}, f={BCJ_F_OPT}, sigma0 in {{+1,-1}})",
                "bcj_limit": BCJ_ASYMP_F,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    t0 = time.perf_counter()

    print("1. Computing window-aligned spatial barrier profile (144 primes in [500, 1500]) + fine_100k...", flush=True)
    spatial = analyze_spatial_profile(device)
    out_path = root / "results" / "midpoint_mechanism.json"
    out_path.write_text(json.dumps(spatial, indent=2), encoding="utf-8")
    p1_in = spatial["p_1mod4"]["exact_in_window_neg_prob"]
    p3_in = spatial["p_3mod4"]["exact_in_window_neg_prob"]
    print(
        f"   Saved {out_path} | I_anti exact neg prob: p=1mod4={100*p1_in:.3f}% vs p=3mod4={100*p3_in:.3f}% "
        f"(ratio={p1_in/p3_in:.2f}x)",
        flush=True,
    )

    print("2. Computing 100% uniform single-point (t*, f*) scaling law up to L = 211,575...", flush=True)
    all_sc = compute_uniform_scaling_to_211k(root, device)
    for row in all_sc:
        if row["p"] in (50021, 100049, 150001, 200009, 50023, 100003, 200003):
            print(
                f"   p={row['p']:6d} ({row['p_mod_4']}m4) L={row['L']:6d}: "
                f"F={row['raw_best_F']:.4f}->{row['waterfall_F']:.4f} | "
                f"flips in I_anti={row['in_antipodal_count']}/{row['nonzero_flip_count']}",
                flush=True,
            )
    print(f"Done ({len(all_sc)} primes) in {time.perf_counter()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
