#!/usr/bin/env python3
"""
Expanded Algebraic Waterfall & Escape Engine (GPU) for LABS.

Explores three high-potential algebraic families + Guided Local Search (Dynamic Lag Weighting):
  1. Exhaustive ALL-SHIFT p == 1 (mod 4) Legendre Waterfalls:
     Instead of only polishing the top 12 raw shifts, runs GPU steepest descent on
     ALL p cyclic shifts (and single/wrap residue flips) of nearby p == 1 (mod 4) primes.
  2. All 48 Period-511 (and 60 Period-1023) Maximal-Length Sequences (m-sequences):
     Generates every primitive polynomial of degree 9 (period 511, optimal appended length ~540)
     and degree 10 (period 1023, optimal appended length ~1081), evaluates ALL cyclic shifts
     on GPU, and runs steepest descent + Run-Shift on top basins.
  3. Dynamic Lag Weighting (Guided Local Search, GLS) + Multi-Step Run-Shift Escape:
     Temporarily amplifies the weight on the largest |C_k| sidelobe spikes to deform
     trapped local minima, descends in the deformed landscape, then polishes back in exact E(S).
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

from gpu_engine import (
    apply_batched_flips,
    compute_A_from_S,
    compute_all_deltas_fft,
    exact_energy_and_C,
    next_pow2,
)
from legendre_waterfall import make_legendre, sieve_primes
from pmbc_engine import (
    canonical_key,
    eval_batch_energies,
    gpu_2flip_escape,
    gpu_local_tabu_polish,
    gpu_run_shift_escape,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    pm1_to_sign_str,
    save_new_record,
)


def gf2_poly_mod_pow_x(exp: int, poly: int, deg: int) -> int:
    """Compute x^exp mod poly in GF(2)[x], where poly has degree deg (bit deg set)."""
    res = 1
    base = 2  # x
    mask = (1 << deg) - 1
    e = exp
    while e > 0:
        if e & 1:
            # Multiply res * base mod poly
            prod = 0
            a, b = res, base
            while b:
                if b & 1:
                    prod ^= a
                a <<= 1
                if a & (1 << deg):
                    a ^= poly
                b >>= 1
            res = prod
        # Square base mod poly
        prod = 0
        a, b = base, base
        while b:
            if b & 1:
                prod ^= a
            a <<= 1
            if a & (1 << deg):
                a ^= poly
            b >>= 1
        base = prod
        e >>= 1
    return res & mask


def is_primitive_poly_gf2(poly: int, deg: int, prime_factors: list[int]) -> bool:
    """Check if binary polynomial of degree deg is primitive over GF(2)."""
    period = (1 << deg) - 1
    if gf2_poly_mod_pow_x(period, poly, deg) != 1:
        return False
    for q in prime_factors:
        if gf2_poly_mod_pow_x(period // q, poly, deg) == 1:
            return False
    return True


def find_primitive_polys(deg: int) -> list[int]:
    """Find all primitive polynomials of degree deg over GF(2)."""
    period = (1 << deg) - 1
    # Factor period
    n = period
    pfs: list[int] = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            pfs.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        pfs.append(n)

    polys: list[int] = []
    high = 1 << deg
    # Constant term must be 1 (odd poly) and even number of terms? No, odd number of terms (poly(1)=1)
    for low in range(1, high, 2):
        poly = high | low
        if bin(poly).count("1") % 2 == 0:
            continue
        if is_primitive_poly_gf2(poly, deg, pfs):
            polys.append(poly)
    return polys


def generate_mseq(poly: int, deg: int) -> np.ndarray:
    """Generate period (2^deg - 1) m-sequence in {-1, +1} float32 from primitive poly."""
    period = (1 << deg) - 1
    # poly = x^deg + c_{deg-1} x^{deg-1} + ... + c_0
    # LFSR feedback mask excluding x^deg
    taps = poly & ((1 << deg) - 1)
    state = 1
    out = np.empty(period, dtype=np.float32)
    for i in range(period):
        bit = state & 1
        out[i] = 1.0 if bit == 1 else -1.0
        # Parity of (state & taps)
        fb = bin(state & taps).count("1") & 1
        state = (state >> 1) | (fb << (deg - 1))
    return out


@torch.no_grad()
def compute_weighted_deltas_fft(
    S_f32: torch.Tensor,
    C_w_f32: torch.Tensor,
    w_f32: torch.Tensor,
    N_fft: int,
) -> torch.Tensor:
    """
    Compute exact weighted energy deltas for E_w(S) = sum_{k=1}^{L-1} w_k * C_k^2.
    Delta E_w(i) = 4 * sum_{k=1}^{L-1} w_k * [d_k^2 - s_i * C_k * (s_{i-k} + s_{i+k})]
    where d_k(i) = (s_{i-k} + s_{i+k}) / 2 -> actually:
      Delta C_k(i) = -2 s_i (s_{i-k} + s_{i+k})
      (C_k + dC_k)^2 - C_k^2 = 2 C_k dC_k + dC_k^2
      = -4 s_i C_k (s_{i-k} + s_{i+k}) + 4 (s_{i-k}^2 + s_{i+k}^2 + 2 s_{i-k} s_{i+k})
    where s_{i-k}^2 = 1 if i >= k else 0, s_{i+k}^2 = 1 if i+k < L else 0!
    Wait:
      sum_k w_k (s_{i-k}^2 + s_{i+k}^2) = sum_{k=1}^{i} w_k + sum_{k=1}^{L-1-i} w_k (purely static per i!)
      sum_k w_k s_{i-k} s_{i+k} = weighted self-convolution at 2*i!
    Let's compute the exact linear + quadratic terms via FFT for any weight vector w_k (B, L) (with w[:,0]=0).
    Actually for simplicity & speed when w_k = 1 + alpha_k (sparse penalties on a few lags K_pen):
      Delta E_w(i) = Delta E_base(i) + sum_{k in K_pen} alpha_k * (2*C_k*dC_k + dC_k^2)!
    That is O(B * L * |K_pen|) and 100% EXACT with ZERO extra FFTs!
    """
    raise NotImplementedError("Use sparse penalty delta helper below.")


@torch.no_grad()
def gpu_gls_escape(
    seeds: list[np.ndarray],
    device: torch.device,
    batch_size: int = 128,
    gls_rounds: int = 8,
    steps_per_round: int = 80,
    n_penalized_lags: int = 6,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Dynamic Lag Weighting (Guided Local Search) on GPU!
    When stuck in a local minimum, identifies the highest-energy sidelobe lags |C_k|
    (with stochastic diversity across walkers), adds temporary penalty alpha_k * C_k^2
    to deform the landscape, descends in the deformed landscape for `steps_per_round`
    steps, then restores true weights and runs exact 1-bit steepest descent!
    """
    if not seeds:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64)
    L = len(seeds[0])
    N_fft = next_pow2(2 * L)
    rng = np.random.default_rng(seed)

    S_np = np.empty((batch_size, L), dtype=np.float32)
    for b in range(batch_size):
        S_np[b] = seeds[b % len(seeds)].copy()

    S = torch.from_numpy(S_np).to(device)
    E, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float32)
    A = compute_A_from_S(S, N_fft)

    best_S_list: list[np.ndarray] = []
    bar = torch.arange(batch_size, device=device)
    pos_grid = torch.arange(L, device=device).unsqueeze(0)  # (1, L)

    # Diverse penalty strength per walker: alpha in [0.5, 4.0]
    alphas = torch.linspace(0.5, 4.0, batch_size, device=device)
    torch.manual_seed(seed)

    for rnd in range(gls_rounds):
        # Pick n_penalized_lags high-|C_k| lags per walker (weighted sampling from top-24 lags)
        absC = C.abs()
        absC[:, 0] = -1.0
        _, top24 = torch.topk(absC, k=min(24, L - 1), dim=1)  # (B, 24)
        # Randomly choose n_penalized_lags out of top 24 per walker
        perm = torch.argsort(torch.rand((batch_size, top24.shape[1]), device=device), dim=1)
        pen_lags = torch.gather(top24, 1, perm[:, :n_penalized_lags])  # (B, K)

        # Short tabu inside deformed phase to prevent 2-cycles
        tabu_until = torch.zeros((batch_size, L), dtype=torch.int32, device=device)
        BIG = 1e15

        for step in range(1, steps_per_round + 1):
            base_deltas = compute_all_deltas_fft(S, C, A, N_fft).to(torch.float32)  # (B, L)
            extra = torch.zeros_like(base_deltas)

            # Add sparse lag penalty delta for each of the K penalized lags
            for j in range(n_penalized_lags):
                k = pen_lags[:, j : j + 1]  # (B, 1)
                ck = C[bar, k.squeeze(1)].unsqueeze(1)  # (B, 1)
                idx_l = pos_grid - k
                vl = (idx_l >= 0).to(torch.float32)
                sl = S[bar.unsqueeze(1), idx_l.clamp(0, L - 1)] * vl

                idx_r = pos_grid + k
                vr = (idx_r < L).to(torch.float32)
                sr = S[bar.unsqueeze(1), idx_r.clamp(0, L - 1)] * vr

                dC = -2.0 * S * (sl + sr)
                extra.add_(2.0 * ck * dC + dC * dC)

            w_deltas = base_deltas + alphas.unsqueeze(1) * extra
            # Mask tabu
            blocked = tabu_until > step
            w_deltas = torch.where(blocked, torch.full_like(w_deltas, BIG), w_deltas)
            flip_idx = torch.argmin(w_deltas, dim=1)
            chosen_base_d = base_deltas[bar, flip_idx].to(torch.int32)
            apply_batched_flips(S, C, A, E, flip_idx, chosen_base_d)
            tabu_until[bar, flip_idx] = step + 6

            if step in (12, 25, 50, steps_per_round):
                best_S_list.append(S.cpu().numpy().copy())

        # Polish current states in TRUE energy and restart next round from best deformed/polished states
        pol_S_np, pol_E_np = gpu_steepest_descent_1flip(S.cpu().numpy(), device, max_steps=200)
        best_S_list.append(pol_S_np)
        # Keep top half of polished states + mix with original seeds for next round
        ord_p = np.argsort(pol_E_np)
        next_S = np.empty((batch_size, L), dtype=np.float32)
        half = batch_size // 2
        for b in range(half):
            next_S[b] = pol_S_np[ord_p[b % max(1, min(16, batch_size))]]
        for b in range(half, batch_size):
            next_S[b] = seeds[b % len(seeds)]
        S = torch.from_numpy(next_S).to(device)
        E, C64 = exact_energy_and_C(S)
        C = C64.to(torch.float32)
        A = compute_A_from_S(S, N_fft)

    all_S = np.concatenate(best_S_list, axis=0)
    # Deduplicate before final polish
    Es = eval_batch_energies(all_S, device, chunk=2048)
    ord_all = np.argsort(Es)
    seen: set[bytes] = set()
    uniq: list[np.ndarray] = []
    for idx in ord_all:
        ck = canonical_key(all_S[idx])
        if ck in seen:
            continue
        seen.add(ck)
        uniq.append(all_S[idx])
        if len(uniq) >= 256:
            break
    return gpu_steepest_descent_1flip(np.array(uniq, dtype=np.float32), device, max_steps=250)


@torch.no_grad()
def full_shift_waterfall_for_length(
    L: int,
    primes_1mod4: list[tuple[int, int, np.ndarray]],
    mseqs: list[tuple[int, np.ndarray]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    1. Run GPU 1-flip steepest descent on ALL p shifts of EVERY p == 1 (mod 4) prime in [0.88*L, 1.01*L]!
    2. Run GPU scoring on ALL cyclic shifts of all 48 period-511 (or 60 period-1023) m-sequences,
       and steepest descent on top 512 raw shifts + wrap-flips!
    """
    cand_arrs: list[np.ndarray] = []
    cand_tags: list[str] = []

    # 1. ALL shifts of p == 1 (mod 4) primes
    for p, s0, base in primes_1mod4:
        if p < int(0.88 * L) or p > int(1.01 * L):
            continue
        idx = (np.arange(p, dtype=np.int32)[:, None] + np.arange(L, dtype=np.int32)[None, :]) % p
        all_shifts = base[idx]  # (p, L)
        cand_arrs.append(all_shifts)
        cand_tags.extend([f"leg1m4(p={p},s0={s0:+d},r={r})" for r in range(p)])

    # 2. m-sequences (if period in [0.85*L, 1.02*L])
    mseq_best_arrs: list[np.ndarray] = []
    mseq_best_tags: list[str] = []
    mseq_best_E: list[int] = []
    for poly, mbase in mseqs:
        P = len(mbase)
        if P < int(0.85 * L) or P > int(1.02 * L):
            continue
        idx = (np.arange(P, dtype=np.int32)[:, None] + np.arange(L, dtype=np.int32)[None, :]) % P
        all_shifts = mbase[idx]  # (P, L)
        Es = eval_batch_energies(all_shifts, device, chunk=2048)
        top_k = min(16, P)
        tidx = np.argpartition(Es, top_k - 1)[:top_k]
        for r in tidx:
            mseq_best_E.append(int(Es[r]))
            mseq_best_arrs.append(all_shifts[r].copy())
            mseq_best_tags.append(f"mseq(P={P},poly={oct(poly)},r={int(r)})")

    if mseq_best_arrs:
        ord_m = np.argsort(mseq_best_E)[:512]
        cand_arrs.append(np.array([mseq_best_arrs[i] for i in ord_m], dtype=np.float32))
        cand_tags.extend([mseq_best_tags[i] for i in ord_m])

    if not cand_arrs:
        return np.empty((0, L), dtype=np.float32), np.empty(0, dtype=np.int64), []

    all_np = np.concatenate(cand_arrs, axis=0)

    # Descend in chunks of 1024 to stay fast and memory-safe on GPU
    pol_S_chunks: list[np.ndarray] = []
    pol_E_chunks: list[np.ndarray] = []
    for st in range(0, all_np.shape[0], 1024):
        pS, pE = gpu_steepest_descent_1flip(all_np[st : st + 1024], device, max_steps=300)
        pol_S_chunks.append(pS)
        pol_E_chunks.append(pE)

    pol_S = np.concatenate(pol_S_chunks, axis=0)
    pol_E = np.concatenate(pol_E_chunks, axis=0)

    # Deduplicate and return top 32
    order = np.argsort(pol_E)
    out_S: list[np.ndarray] = []
    out_E: list[int] = []
    out_tags: list[str] = []
    seen: set[bytes] = set()
    for i in order:
        ck = canonical_key(pol_S[i])
        if ck in seen:
            continue
        seen.add(ck)
        out_S.append(pol_S[i])
        out_E.append(int(pol_E[i]))
        out_tags.append(cand_tags[i])
        if len(out_S) >= 32:
            break

    return np.array(out_S, dtype=np.float32), np.array(out_E, dtype=np.int64), out_tags


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-Shift Waterfall + m-sequence + GLS Escape Engine")
    parser.add_argument("--lengths", type=str, default="540,541,542,543,544,545,546,547,554")
    parser.add_argument("--do-gls", action="store_true", help="Also run Guided Local Search (Dynamic Lag Weighting)")
    parser.add_argument("--do-runshift", action="store_true", help="Also run Run-Shift + 2-flip on top basins")
    parser.add_argument("--save-seeds", action="store_true", help="Merge top basins into waterfall_seeds.json")
    args = parser.parse_args()

    lengths: list[int] = []
    for part in args.lengths.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            lengths.extend(range(int(a), int(b) + 1))
        elif part:
            lengths.append(int(part))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    records_path = results_dir / "world_records_beaten.json"

    world_best, pools = load_exact_world_records(root, device)

    min_L, max_L = min(lengths), max(lengths)
    primes = [p for p in sieve_primes(int(max_L * 1.02) + 10) if p >= int(min_L * 0.86) and p % 4 == 1]
    primes_1mod4: list[tuple[int, int, np.ndarray]] = []
    for p in primes:
        for s0 in (1, -1):
            primes_1mod4.append((p, s0, make_legendre(p, s0)))

    mseqs: list[tuple[int, np.ndarray]] = []
    if min_L <= 600 and max_L >= 510:
        polys9 = find_primitive_polys(9)
        for poly in polys9:
            mseqs.append((poly, generate_mseq(poly, 9)))
        print(f"Generated {len(polys9)} primitive degree-9 m-sequences (period 511).", flush=True)
    if max_L >= 1020:
        polys10 = find_primitive_polys(10)
        for poly in polys10:
            mseqs.append((poly, generate_mseq(poly, 10)))
        print(f"Generated {len(polys10)} primitive degree-10 m-sequences (period 1023).", flush=True)

    print(
        f"Running full-shift waterfall on {torch.cuda.get_device_name(0)}: "
        f"{len(lengths)} lengths, {len(primes)} primes (1 mod 4), {len(mseqs)} m-seqs",
        flush=True,
    )

    wf_path = results_dir / "waterfall_seeds.json"
    wf_data = json.loads(wf_path.read_text(encoding="utf-8")) if wf_path.exists() else {}

    t0 = time.perf_counter()
    hits = 0

    for L in lengths:
        tL = time.perf_counter()
        pS, pE, tags = full_shift_waterfall_for_length(L, primes_1mod4, mseqs, device)

        # Combine with existing pool seeds for GLS / Run-Shift
        pool_arrs = [pS[i] for i in range(min(12, len(pE)))]
        pool_Es = [int(pE[i]) for i in range(min(12, len(pE)))]
        pool_tags = [tags[i] for i in range(min(12, len(pE)))]

        if L in pools:
            for e, a in pools[L][:4]:
                pool_arrs.append(a)
                pool_Es.append(e)
                pool_tags.append("existing_pool")

        if args.do_runshift and pool_arrs:
            for idx_top in range(min(4, len(pool_arrs))):
                rS, rE = gpu_run_shift_escape(pool_arrs[idx_top], device, top_k=64)
                for j in range(min(8, len(rE))):
                    pool_arrs.append(rS[j])
                    pool_Es.append(int(rE[j]))
                    pool_tags.append(f"runshift({pool_tags[idx_top]})")

        if args.do_gls and pool_arrs:
            # Sort & pick top 8 diverse seeds for GLS
            ord_s = np.argsort(pool_Es)
            gls_seeds = []
            seen_g: set[bytes] = set()
            for ii in ord_s:
                ck = canonical_key(pool_arrs[ii])
                if ck not in seen_g:
                    seen_g.add(ck)
                    gls_seeds.append(pool_arrs[ii])
                    if len(gls_seeds) >= 8:
                        break
            gS, gE = gpu_gls_escape(gls_seeds, device, batch_size=128, gls_rounds=8, steps_per_round=60, seed=2026 + L)
            for j in range(min(12, len(gE))):
                pool_arrs.append(gS[j])
                pool_Es.append(int(gE[j]))
                pool_tags.append("gls_escape")

        # Sort & dedup final candidates for L
        ord_f = np.argsort(pool_Es)
        seen_f: set[bytes] = set()
        fin_S, fin_E, fin_tags = [], [], []
        for ii in ord_f:
            ck = canonical_key(pool_arrs[ii])
            if ck in seen_f:
                continue
            seen_f.add(ck)
            fin_S.append(pool_arrs[ii])
            fin_E.append(pool_Es[ii])
            fin_tags.append(pool_tags[ii])
            if len(fin_S) >= 16:
                break

        if args.save_seeds and fin_S:
            wf_data[str(L)] = [
                {
                    "energy": int(fin_E[i]),
                    "merit_factor": round((L * L) / (2.0 * int(fin_E[i])), 6),
                    "tag": fin_tags[i],
                    "sequence": pm1_to_sign_str(fin_S[i]),
                }
                for i in range(min(12, len(fin_S)))
            ]

        best_E = fin_E[0]
        best_F = (L * L) / (2.0 * best_E)
        wb = world_best.get(L)
        wb_E = wb["energy"] if wb else 10**18
        wb_F = wb["merit_factor"] if wb else 0.0

        dt = time.perf_counter() - tL
        if wb is not None and best_E < wb_E:
            hits += 1
            save_new_record(records_path, results_dir, L, fin_S[0], best_E, wb, f"deep_wf:{fin_tags[0]}")
            print(
                f"  L={L:4d}: E={best_E:6d} F={best_F:.6f} (beats {wb_E:6d} / {wb_F:.5f}, "
                f"-{wb_E - best_E} E) [{fin_tags[0]}] ({dt:.1f}s) *** NEW WORLD RECORD ***",
                flush=True,
            )
        else:
            print(
                f"  L={L:4d}: E={best_E:6d} F={best_F:.6f} (world {wb_E:6d} / {wb_F:.5f}, "
                f"gap +{best_E - wb_E} E) [{fin_tags[0]}] ({dt:.1f}s)",
                flush=True,
            )

    if args.save_seeds:
        wf_path.write_text(json.dumps(wf_data, indent=2), encoding="utf-8")

    print(f"\nDone in {time.perf_counter()-t0:.1f}s. New world records beaten: {hits}/{len(lengths)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
