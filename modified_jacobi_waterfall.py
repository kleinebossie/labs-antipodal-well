#!/usr/bin/env python3
"""
Modified Jacobi (N = p * q) Antipodal Square-Well Analysis & Waterfall Discovery Engine (GPU).

Addresses both the theoretical generalization of the Antipodal Square-Well Mechanism to composite
periods N = p * q (explaining Baden 2011's ~6.4382 modified-Jacobi asymptotic merit factor and
why twin-prime q = p + 2 sequences fail) and harvests exact-verified records across L = 528..2000:

  1. Theory & Scaling Benchmark (`results/modified_jacobi_analysis.json`):
     Evaluates same-class p == q (mod 4) [chi_{pq}(-1) = +1] vs. opposite-class p != q (mod 4)
     [chi_{pq}(-1) = -1, including twin primes up to 227*229 = 51,983 and 431*433 = 186,623]
     up to L ~ 210,409 using exact float64 GPU FFTs.
  2. Discovery Sweep (L = 528..2000):
     Sweeps all 49 odd prime pairs 13 <= p < q < 160 with p == q (mod 4) and
     470 <= p*q <= 2000 across all eight sign conventions (s_p, s_q, s_0) in {+1, -1}^3 and cyclic shifts around
     the BCJ optimum f* ~ 0.2211, applies exact float64 GPU steepest descent, and monotonically
     updates results/world_records_beaten.json using the canonical record schema.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

from analyze_waterfall_scaling import gpu_steepest_descent_f64
from certify_all_records import load_external_best
from gpu_engine import compute_A_from_S, exact_energy_and_C, next_pow2
from legendre_waterfall import sieve_primes
from pmbc_engine import pm1_to_sign_str

BCJ_T_OPT = 0.057828
BCJ_F_OPT = 0.221086
BCJ_ASYMP_F = 6.34206172


def make_legendre_zero(p: int) -> np.ndarray:
    """Standard Legendre symbol (x/p) in {-1, 0, +1} with (0/p) = 0."""
    arr = np.zeros(p, dtype=np.int64)
    exp = (p - 1) // 2
    for x in range(1, p):
        arr[x] = 1 if pow(x, exp, p) == 1 else -1
    return arr


def make_modified_jacobi_period(p: int, q: int, sp: int = -1, sq: int = 1, s0: int = 1) -> np.ndarray:
    """Modified Jacobi sequence of period N = p * q with values in {-1, +1}."""
    N = p * q
    lp = make_legendre_zero(p)
    lq = make_legendre_zero(q)
    idx = np.arange(N, dtype=np.int64)
    mp = idx % p
    mq = idx % q
    s = lp[mp] * lq[mq]
    s[(mp == 0) & (mq != 0)] = sp
    s[(mq == 0) & (mp != 0)] = sq
    s[(mp == 0) & (mq == 0)] = s0
    return s.astype(np.float64)


@torch.no_grad()
def compute_exact_deltas_f64(arr: np.ndarray, device: torch.device) -> tuple[np.ndarray, int, float]:
    L = len(arr)
    S = torch.from_numpy(arr.astype(np.float64)).unsqueeze(0).to(device)
    N_fft = next_pow2(2 * L)
    E, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float64)
    A = compute_A_from_S(S, N_fft).to(torch.int64)
    Sf = torch.fft.rfft(S, n=N_fft)
    Cf = torch.fft.rfft(C, n=N_fft)
    W = torch.round(torch.fft.irfft(2.0 * Sf * Cf.real, n=N_fft)[:, :L]).to(torch.int64)
    deltas = (4 * (L - 1) + 8 * A - 4 * S.to(torch.int64) * W)[0].cpu().numpy()
    E_val = int(E[0].item())
    F_val = (L * L) / (2.0 * E_val)
    return deltas, E_val, F_val


def run_theory_benchmark(root: pathlib.Path, device: torch.device) -> dict[str, Any]:
    """Run controlled Modified Jacobi antipodal well + skewness + waterfall benchmark up to L ~ 210k."""
    pairs = [
        # Same-class p == q (mod 4) => chi_{pq}(-1) = +1
        (37, 41, "same_mod4_1_1"),
        (43, 47, "same_mod4_3_3"),
        (101, 109, "same_mod4_1_1"),
        (103, 107, "same_mod4_3_3"),
        (229, 233, "same_mod4_1_1"),
        (223, 227, "same_mod4_3_3"),
        (433, 449, "same_mod4_1_1"),
        (439, 443, "same_mod4_3_3"),
        # Opposite-class p != q (mod 4) => chi_{pq}(-1) = -1 (including twin primes)
        (29, 31, "twin_prime_1_3"),
        (41, 43, "twin_prime_1_3"),
        (101, 103, "twin_prime_1_3"),
        (107, 109, "twin_prime_3_1"),
        (227, 229, "twin_prime_3_1"),
        (431, 433, "twin_prime_3_1"),
        (443, 449, "opp_mod4_3_1"),
    ]
    rows: list[dict[str, Any]] = []
    print("=== 1. MODIFIED JACOBI ANTIPODAL SQUARE-WELL & SKEWNESS BENCHMARK ===", flush=True)
    for p, q, family in pairs:
        N = p * q
        L = int(math.floor((1.0 + BCJ_T_OPT) * N))
        r = int(math.floor(BCJ_F_OPT * N))
        lo_a = 2 * N - L - 2 * r + 1
        hi_a = N - 2 * r
        chi_m1 = (1 if p % 4 == 1 else -1) * (1 if q % 4 == 1 else -1)

        base = make_modified_jacobi_period(p, q, sp=-1, sq=1, s0=1)
        idx = (r + np.arange(L, dtype=np.int64)) % N
        arr = base[idx]
        deltas, e0, f0 = compute_exact_deltas_f64(arr, device)
        dn = deltas / (4.0 * L)
        h = min(int(math.floor(L ** (2.0 / 3.0))), hi_a - lo_a + 1)
        jump_l = float(dn[lo_a : lo_a + h].mean() - dn[lo_a - h : lo_a].mean())
        jump_r = float(dn[hi_a - h + 1 : hi_a + 1].mean() - dn[hi_a + 1 : hi_a + 1 + h].mean())
        win = dn[lo_a : hi_a + 1]
        w_mean = float(win.mean())
        w_std = float(win.std())
        w_skew = float(np.mean(((win - w_mean) / w_std) ** 3))
        w_neg = float((win < 0).mean())

        pol_S, pol_E = gpu_steepest_descent_f64(arr[None, :], device, max_steps=1200)
        ef = int(pol_E[0])
        ff = (L * L) / (2.0 * ef)
        diffs = np.flatnonzero(arr.astype(np.float32) != pol_S[0])
        zd_mask = (idx % p == 0) | (idx % q == 0)
        flips_zd = int(np.sum(zd_mask[diffs])) if len(diffs) else 0
        flips_in = int(np.sum((~zd_mask[diffs]) & (diffs >= lo_a) & (diffs <= hi_a))) if len(diffs) else 0
        flips_out = int(np.sum((~zd_mask[diffs]) & ((diffs < lo_a) | (diffs > hi_a)))) if len(diffs) else 0

        row = {
            "p": p,
            "q": q,
            "N": N,
            "L": L,
            "r": r,
            "family": family,
            "chi_neg1": chi_m1,
            "is_twin_prime": (q - p == 2),
            "antipodal_window": [int(lo_a), int(hi_a)],
            "h_window": h,
            "jump_left": round(jump_l, 5),
            "jump_right": round(jump_r, 5),
            "win_mean": round(w_mean, 5),
            "win_std": round(w_std, 5),
            "win_skew": round(w_skew, 5),
            "win_neg_frac": round(w_neg, 6),
            "raw_E": e0,
            "raw_F": round(f0, 6),
            "waterfall_E": ef,
            "waterfall_F": round(ff, 6),
            "delta_F": round(ff - f0, 6),
            "flips_total": int(len(diffs)),
            "flips_zero_divisor": flips_zd,
            "flips_in_antipodal": flips_in,
            "flips_out_antipodal": flips_out,
        }
        rows.append(row)
        print(
            f"  ({p:3d}x{q:3d}) {family:14s} chi(-1)={chi_m1:+d} L={L:6d} | "
            f"dL={jump_l:+.4f} dR={jump_r:+.4f} | skew={w_skew:+.3f} neg={100*w_neg:5.2f}% | "
            f"F:{f0:.4f}->{ff:.4f} | flips(zd/in/out)={flips_zd}/{flips_in}/{flips_out}",
            flush=True,
        )

    out = {
        "operating_point": {"t": BCJ_T_OPT, "f": BCJ_F_OPT, "theo_jump": round(-(1 + 2 * BCJ_T_OPT) / (2 * (1 + BCJ_T_OPT)), 6)},
        "results": rows,
    }
    out_path = root / "results" / "modified_jacobi_analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Modified Jacobi theory analysis -> {out_path}", flush=True)
    return out


@torch.no_grad()
def run_discovery_sweep(root: pathlib.Path, device: torch.device, min_L: int = 528, max_L: int = 2000) -> int:
    """Sweep Modified Jacobi (p == q mod 4) across L = 528..2000 and monotonically update archive."""
    print(f"\n=== 2. MODIFIED JACOBI WATERFALL DISCOVERY SWEEP (L={min_L}..{max_L}) ===", flush=True)
    ext = load_external_best(root / "reference_data")
    rec_path = root / "results" / "world_records_beaten.json"
    if rec_path.exists():
        data = json.loads(rec_path.read_text(encoding="utf-8"))
    else:
        data = {"new_world_records": {}, "log": []}
    recs = data["new_world_records"]

    primes = [x for x in sieve_primes(160) if x >= 13]
    prods: list[tuple[int, int, int]] = []
    for i, p in enumerate(primes):
        for q in primes[i + 1 :]:
            if (p % 4) == (q % 4) and 470 <= p * q <= 2000:
                prods.append((p * q, p, q))
    prods.sort()
    print(f"Testing {len(prods)} same-class composite periods N = p*q (p == q mod 4)...", flush=True)

    # Test all 8 sign conventions (sp, sq, s0) in {+1, -1}^3
    sign_convs = [(sp, sq, s0) for sp in (-1, 1) for sq in (-1, 1) for s0 in (-1, 1)]

    # Group candidate periods per target L
    by_L: dict[int, list[tuple[int, int, int]]] = {}
    for N, p, q in prods:
        l_lo = max(min_L, int(math.floor(1.025 * N)))
        l_hi = min(max_L, int(math.ceil(1.095 * N)))
        for L in range(l_lo, l_hi + 1):
            by_L.setdefault(L, []).append((N, p, q))

    template_cache: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    def get_tpl(p: int, q: int, sp: int, sq: int, s0: int) -> np.ndarray:
        k = (p, q, sp, sq, s0)
        if k not in template_cache:
            template_cache[k] = make_modified_jacobi_period(p, q, sp=sp, sq=sq, s0=s0)
        return template_cache[k]

    improved_existing = 0
    added_new = 0
    t0 = time.perf_counter()

    for L in sorted(by_L.keys()):
        if L not in ext:
            continue
        ext_E, ext_F, ext_src = ext[L]
        cur_E = recs[str(L)]["energy"] if str(L) in recs else ext_E

        cands: list[np.ndarray] = []
        tags: list[str] = []
        for N, p, q in by_L[L]:
            # Evaluate shifts in the BCJ band [0.18*N, 0.26*N]
            r_lo = max(1, int(0.18 * N))
            r_hi = min(N - 1, int(0.26 * N))
            rs = np.arange(r_lo, r_hi + 1, dtype=np.int64)
            idx = (rs[:, None] + np.arange(L, dtype=np.int64)[None, :]) % N
            for sp, sq, s0 in sign_convs:
                base = get_tpl(p, q, sp, sq, s0)
                sh = base[idx]
                # Score raw energies in exact float64
                Es = exact_energy_and_C(torch.from_numpy(sh).to(device))[0].cpu().numpy()
                k_keep = min(8, len(rs))
                top_i = np.argpartition(Es, k_keep - 1)[:k_keep]
                for ti in top_i:
                    cands.append(sh[int(ti)])
                    tags.append(f"mod_jacobi_wf:p={p},q={q},sp={sp:+d},sq={sq:+d},s0={s0:+d},r={int(rs[int(ti)])}")

        if not cands:
            continue
        batch_np = np.array(cands, dtype=np.float64)
        pol_S, pol_E = gpu_steepest_descent_f64(batch_np, device, max_steps=160)
        bi = int(np.argmin(pol_E))
        best_E = int(pol_E[bi])
        if best_E < cur_E:
            best_S = pol_S[bi]
            best_F = (L * L) / (2.0 * best_E)
            was_existing = str(L) in recs
            if was_existing:
                improved_existing += 1
            else:
                added_new += 1
            recs[str(L)] = {
                "length": L,
                "energy": best_E,
                "merit_factor": round(best_F, 6),
                "published_world_energy": ext_E,
                "published_world_merit": round(ext_F, 6),
                "published_world_source": ext_src,
                "energy_drop": ext_E - best_E,
                "merit_gain": round(best_F - ext_F, 6),
                "method": tags[bi],
                "sequence": pm1_to_sign_str(best_S),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if best_F >= 6.42 or not was_existing:
                print(
                    f"  L={L:4d}: E={best_E:6d} F={best_F:.6f} (vs {cur_E}, dE={best_E - cur_E:+d}) "
                    f"[{'UPGRADE' if was_existing else 'NEW'}] {tags[bi]}",
                    flush=True,
                )

    data["new_world_records"] = {str(k): recs[str(k)] for k in sorted(map(int, recs.keys()))}
    rec_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(
        f"Modified Jacobi sweep done in {time.perf_counter()-t0:.1f}s: "
        f"upgraded={improved_existing}, added_new={added_new}, total_records={len(recs)}.",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Modified Jacobi antipodal theory benchmark & discovery sweep")
    parser.add_argument("--theory-only", action="store_true", help="Only run the theory benchmark JSON (do not touch records)")
    parser.add_argument("--discovery-only", action="store_true", help="Only run the L=528..2000 discovery sweep")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    if not args.discovery_only:
        run_theory_benchmark(root, device)
    if not args.theory_only:
        run_discovery_sweep(root, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
