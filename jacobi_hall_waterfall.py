#!/usr/bin/env python3
"""
Twin-Prime Modified Jacobi & Hall's Sextic Residue Waterfall Engine (GPU).

Both families have flat periodic autocorrelation (R_k = -1):
  1. Twin-Prime Modified Jacobi of period N = p*(p+2) = 29 * 31 = 899 (F -> 6.342061...
     asymptotically, though finite-size O(1/p) deficits and chi_{pq}(-1) = -1 keep it below Legendre),
     testing all sign conventions on the p-divisible, q-divisible, and zero residues + ALL 899 shifts.
  2. Hall's Sextic Residue Difference-Set Sequences for Hall primes p = 4*a^2 + 27
     (p = 811 at a = 14 -> L ~ 830..885; p = 1051 at a = 16 -> L ~ 1060..1100),
     testing both s0 in {+1, -1} + ALL p shifts + GPU steepest descent.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

from pmbc_engine import (
    canonical_key,
    eval_batch_energies,
    gpu_run_shift_escape,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    pm1_to_sign_str,
    save_new_record,
)
from sidelnikov_waterfall import find_primitive_root_prime


def make_twin_prime_jacobi(p: int, q: int, s_p: int, s_q: int, s_0: int) -> np.ndarray:
    """Build Modified Jacobi sequence of period N = p * q with sign conventions (s_p, s_q, s_0)."""
    N = p * q
    exp_p = (p - 1) // 2
    exp_q = (q - 1) // 2
    chi_p = [0] + [1 if pow(x, exp_p, p) == 1 else -1 for x in range(1, p)]
    chi_q = [0] + [1 if pow(x, exp_q, q) == 1 else -1 for x in range(1, q)]
    arr = np.empty(N, dtype=np.float32)
    for t in range(N):
        rp, rq = t % p, t % q
        if rp == 0 and rq == 0:
            arr[t] = float(s_0)
        elif rp == 0:
            arr[t] = float(s_p)
        elif rq == 0:
            arr[t] = float(s_q)
        else:
            arr[t] = float(chi_p[rp] * chi_q[rq])
    return arr


def make_hall_sextic(p: int, s0: int) -> np.ndarray:
    """Build Hall's sextic residue sequence for prime p = 4*a^2 + 27 == 1 (mod 6)."""
    g0 = find_primitive_root_prime(p)
    # Find primitive root g such that 3 lies in coset C_1 (i.e. ind_g(3) == 1 mod 6)
    g = None
    for d in range(1, p - 1):
        import math
        if math.gcd(d, p - 1) != 1:
            continue
        cand = pow(g0, d, p)
        # Find discrete log of 3 base cand mod 6
        cur = 1
        idx3 = -1
        for k in range(p - 1):
            if cur == 3:
                idx3 = k
                break
            cur = (cur * cand) % p
        if idx3 % 6 == 1:
            g = cand
            break
    assert g is not None, f"Could not orient Hall primitive root for p={p}"

    D = set()
    cur = 1
    for k in range(p - 1):
        if (k % 6) in (0, 1, 3):
            D.add(cur)
        cur = (cur * g) % p

    arr = np.full(p, -1.0, dtype=np.float32)
    arr[0] = float(s0)
    for x in D:
        arr[x] = 1.0
    return arr


def verify_periodic_flatness(arr: np.ndarray, label: str) -> None:
    P = len(arr)
    f = np.fft.rfft(arr.astype(np.float64))
    rk = np.round(np.fft.irfft(f * np.conj(f), n=P)).astype(np.int64)[1:]
    print(f"  [{label}] period={P}, periodic R_k min={rk.min()} max={rk.max()} (unique={len(set(rk.tolist()))})", flush=True)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    records_path = results_dir / "world_records_beaten.json"
    wf_path = results_dir / "waterfall_seeds.json"
    wf_data = json.loads(wf_path.read_text(encoding="utf-8")) if wf_path.exists() else {}

    world_best, _ = load_exact_world_records(root, device)

    # 1. Build Twin-Prime Jacobi (29 * 31 = 899) templates
    templates: list[tuple[str, int, int, np.ndarray]] = []
    # Standard flat convention: s_p=-1, s_q=+1, s_0=+1 (or flipped) -> test all 8 combinations of (s_p, s_q, s_0)!
    for sp in (1, -1):
        for sq in (1, -1):
            for s0 in (1, -1):
                arr = make_twin_prime_jacobi(29, 31, sp, sq, s0)
                if sp == -1 and sq == 1 and s0 == 1:
                    verify_periodic_flatness(arr, "Jacobi 29x31 std")
                templates.append((f"jacobi(899,sp={sp:+d},sq={sq:+d},s0={s0:+d})", 915, 980, arr))

    # 2. Build Hall's Sextic Residue templates (p = 811, p = 1051)
    for p_hall, L_lo, L_hi in [(811, 825, 890), (1051, 1065, 1100)]:
        for s0 in (1, -1):
            arr = make_hall_sextic(p_hall, s0)
            if s0 == 1:
                verify_periodic_flatness(arr, f"Hall p={p_hall}")
            templates.append((f"hall(p={p_hall},s0={s0:+d})", L_lo, L_hi, arr))

    # Group target lengths
    target_Ls = sorted({L for _, lo, hi, _ in templates for L in range(lo, hi + 1)})
    print(f"Sweeping {len(target_Ls)} lengths with Twin-Prime Jacobi (899) & Hall Sextic (811, 1051)...", flush=True)

    hits = 0
    t0 = time.perf_counter()
    for L in target_Ls:
        cands = []
        tags = []
        for label, lo, hi, base in templates:
            if not (lo <= L <= hi):
                continue
            P = len(base)
            idx = (np.arange(P, dtype=np.int32)[:, None] + np.arange(L, dtype=np.int32)[None, :]) % P
            all_sh = base[idx]
            Es = eval_batch_energies(all_sh, device, chunk=2048)
            k_keep = min(32, P)
            tidx = np.argpartition(Es, k_keep - 1)[:k_keep]
            for r in tidx:
                cands.append(all_sh[int(r)])
                tags.append(f"{label},r={int(r)}")

        if not cands:
            continue
        batch_np = np.array(cands, dtype=np.float32)
        pol_S, pol_E = gpu_steepest_descent_1flip(batch_np, device, max_steps=250)
        bi = int(np.argmin(pol_E))
        best_E = int(pol_E[bi])
        best_S = pol_S[bi]
        best_tag = tags[bi]
        best_F = (L * L) / (2.0 * best_E)

        # Save top 6 into waterfall_seeds.json
        ord_p = np.argsort(pol_E)
        ex = wf_data.get(str(L), [])
        for ii in ord_p[:6]:
            ex.append(
                {
                    "energy": int(pol_E[ii]),
                    "merit_factor": round((L * L) / (2.0 * int(pol_E[ii])), 6),
                    "tag": tags[int(ii)],
                    "sequence": pm1_to_sign_str(pol_S[int(ii)]),
                }
            )
        ex.sort(key=lambda x: x["energy"])
        wf_data[str(L)] = ex[:16]

        wb = world_best.get(L)
        if wb is not None and best_E < wb["energy"]:
            hits += 1
            save_new_record(records_path, results_dir, L, best_S, best_E, wb, f"jacobi_hall_wf:{best_tag}")
            print(
                f"  L={L:4d}: E={best_E:6d} F={best_F:.6f} (beats {wb['energy']} / {wb['merit_factor']:.5f}, "
                f"-{wb['energy'] - best_E} E) [{best_tag}] *** NEW WORLD RECORD ***",
                flush=True,
            )

    wf_path.write_text(json.dumps(wf_data, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s. Beat world records at {hits} lengths!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
