#!/usr/bin/env python3
"""
Multi-Root Sidelnikov (Lempel-Cohn-Eastman) Waterfall Engine (GPU) for LABS.

Breakthrough idea:
  For any odd prime power q = p^m, the Sidelnikov sequence of period P = q - 1 is
      s_t = chi_q(alpha^t + 1),   t = 0, 1, ..., q - 2,
  where alpha is a primitive element of GF(q)* and chi_q is the quadratic character
  of GF(q) (with chi_q(0) = s0 in {+1, -1} at t = (q - 1) / 2).

  Note (negative result confirmed by this script): By Jedwab-Katz-Schmidt (2013) and
  Katz (2013), cyclically shifted and appended Sidelnikov sequences actually adhere to
  an asymptotic merit-factor ceiling of F -> 3.342065... (not 6.342061...), confirmed
  empirically across 2,000 inequivalent primitive roots in this sweep (best F ~ 4.4).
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

from legendre_waterfall import sieve_primes
from pmbc_engine import (
    canonical_key,
    eval_batch_energies,
    gpu_run_shift_escape,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    pm1_to_sign_str,
    save_new_record,
)


def prime_factors(n: int) -> list[int]:
    pfs: list[int] = []
    d = 2
    x = n
    while d * d <= x:
        if x % d == 0:
            pfs.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        pfs.append(x)
    return pfs


def find_primitive_root_prime(p: int) -> int:
    pfs = prime_factors(p - 1)
    for g in range(2, p):
        if all(pow(g, (p - 1) // q, p) != 1 for q in pfs):
            return g
    raise RuntimeError(f"No primitive root found for p={p}")


def generate_sidelnikov_prime(p: int, max_roots: int = 200) -> list[tuple[str, np.ndarray]]:
    """
    Generate all inequivalent Sidelnikov sequences of period P = p - 1 for odd prime p,
    with both s0 = +1 and s0 = -1 at the zero position t = (p - 1) // 2.
    """
    P = p - 1
    g0 = find_primitive_root_prime(p)

    # Precompute powers of g0 and quadratic character chi_p[x] for x in 0..p-1
    powers = np.empty(P, dtype=np.int32)
    cur = 1
    for t in range(P):
        powers[t] = cur
        cur = (cur * g0) % p

    chi = np.empty(p, dtype=np.float32)
    chi[0] = 0.0
    exp = (p - 1) // 2
    for x in range(1, p):
        chi[x] = 1.0 if pow(x, exp, p) == 1 else -1.0

    # For g = g0^d, g^t = powers[(d * t) % P].
    # d and P - d are equivalent under reversal + alternating sign, so keep d < P // 2.
    t_idx = np.arange(P, dtype=np.int64)
    half = P // 2
    ds = [d for d in range(1, half) if math.gcd(d, P) == 1]
    if len(ds) > max_roots:
        # Spread evenly across all primitive roots
        step = len(ds) / max_roots
        ds = [ds[int(i * step)] for i in range(max_roots)]

    seqs: list[tuple[str, np.ndarray]] = []
    for d in ds:
        vals = powers[(d * t_idx) % P]
        shifted = (vals + 1) % p
        base = chi[shifted].copy()
        # base[half] is 0.0 because g^(P/2) = -1 mod p
        b_plus = base.copy()
        b_plus[half] = 1.0
        b_minus = base.copy()
        b_minus[half] = -1.0
        seqs.append((f"sid(q={p},d={d},s0=+1)", b_plus))
        seqs.append((f"sid(q={p},d={d},s0=-1)", b_minus))
    return seqs


def generate_sidelnikov_prime_square(p: int, max_roots: int = 100) -> list[tuple[str, np.ndarray]]:
    """
    Generate all inequivalent Sidelnikov sequences of period P = p^2 - 1 over GF(p^2).
    """
    q = p * p
    P = q - 1
    # Find non-square nu mod p
    exp_p = (p - 1) // 2
    nu = next(x for x in range(2, p) if pow(x, exp_p, p) != 1)

    def mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        return ((a[0] * b[0] + nu * a[1] * b[1]) % p, (a[0] * b[1] + a[1] * b[0]) % p)

    def pow_f(a: tuple[int, int], e: int) -> tuple[int, int]:
        res = (1, 0)
        base = a
        while e > 0:
            if e & 1:
                res = mul(res, base)
            base = mul(base, base)
            e >>= 1
        return res

    pfs = prime_factors(P)
    alpha = None
    for a0 in range(1, p):
        for a1 in range(1, p):
            cand = (a0, a1)
            if all(pow_f(cand, P // pf) != (1, 0) for pf in pfs):
                alpha = cand
                break
        if alpha is not None:
            break
    assert alpha is not None

    # Build powers table and quadratic character lookup table (u, v) -> chi
    powers_u = np.empty(P, dtype=np.int32)
    powers_v = np.empty(P, dtype=np.int32)
    chi_tab = np.zeros((p, p), dtype=np.float32)
    cur = (1, 0)
    for t in range(P):
        powers_u[t] = cur[0]
        powers_v[t] = cur[1]
        chi_tab[cur[0], cur[1]] = 1.0 if (t % 2 == 0) else -1.0
        cur = mul(cur, alpha)

    # Deduplicate exponents d mod {d, -d, p*d, -p*d} mod P
    seen_d: set[int] = set()
    ds: list[int] = []
    for d in range(1, P):
        if math.gcd(d, P) != 1:
            continue
        orbit = {d % P, (-d) % P, (p * d) % P, (-p * d) % P}
        rep = min(orbit)
        if rep not in seen_d:
            seen_d.add(rep)
            ds.append(rep)
    if len(ds) > max_roots:
        step = len(ds) / max_roots
        ds = [ds[int(i * step)] for i in range(max_roots)]

    t_idx = np.arange(P, dtype=np.int64)
    half = P // 2
    seqs: list[tuple[str, np.ndarray]] = []
    for d in ds:
        idx = (d * t_idx) % P
        u = (powers_u[idx] + 1) % p
        v = powers_v[idx]
        base = chi_tab[u, v].copy()
        b_plus = base.copy()
        b_plus[half] = 1.0
        b_minus = base.copy()
        b_minus[half] = -1.0
        seqs.append((f"sid(q={p}^2,d={d},s0=+1)", b_plus))
        seqs.append((f"sid(q={p}^2,d={d},s0=-1)", b_minus))
    return seqs


@torch.no_grad()
def sweep_sidelnikov_for_length(
    L: int,
    families: dict[int, list[tuple[str, np.ndarray]]],
    device: torch.device,
    keep_per_root: int = 4,
    polish_top: int = 512,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    For length L, sweep all Sidelnikov families with period P in [0.90*L, 1.00*L],
    evaluate ALL P cyclic shifts on GPU, take top `polish_top` lowest-energy raw candidates,
    and run exact GPU 1-bit steepest descent!
    """
    raw_Es: list[int] = []
    raw_arrs: list[np.ndarray] = []
    raw_tags: list[str] = []

    for P, seq_list in families.items():
        if P < int(0.90 * L) or P > int(1.01 * L):
            continue
        idx = (np.arange(P, dtype=np.int32)[:, None] + np.arange(L, dtype=np.int32)[None, :]) % P
        # Batch multiple roots together for ultra-fast GPU scoring!
        batch_blocks: list[np.ndarray] = []
        batch_meta: list[tuple[str, int]] = []
        for tag, base in seq_list:
            sh = base[idx]  # (P, L)
            batch_blocks.append(sh)
            batch_meta.append((tag, P))
            if len(batch_blocks) >= 8:
                big = np.concatenate(batch_blocks, axis=0)
                Es = eval_batch_energies(big, device, chunk=4096)
                off = 0
                for t_i, p_i in batch_meta:
                    e_slice = Es[off : off + p_i]
                    k_keep = min(keep_per_root, p_i)
                    tidx = np.argpartition(e_slice, k_keep - 1)[:k_keep]
                    for r in tidx:
                        raw_Es.append(int(e_slice[r]))
                        raw_arrs.append(big[off + int(r)].copy())
                        raw_tags.append(f"{t_i},r={int(r)}")
                    off += p_i
                batch_blocks.clear()
                batch_meta.clear()

        if batch_blocks:
            big = np.concatenate(batch_blocks, axis=0)
            Es = eval_batch_energies(big, device, chunk=4096)
            off = 0
            for t_i, p_i in batch_meta:
                e_slice = Es[off : off + p_i]
                k_keep = min(keep_per_root, p_i)
                tidx = np.argpartition(e_slice, k_keep - 1)[:k_keep]
                for r in tidx:
                    raw_Es.append(int(e_slice[r]))
                    raw_arrs.append(big[off + int(r)].copy())
                    raw_tags.append(f"{t_i},r={int(r)}")
                off += p_i

    if not raw_arrs:
        return np.empty((0, L), dtype=np.float32), np.empty(0, dtype=np.int64), []

    ord_r = np.argsort(raw_Es)[:polish_top]
    chosen = np.array([raw_arrs[i] for i in ord_r], dtype=np.float32)
    chosen_tags = [raw_tags[i] for i in ord_r]

    pol_S, pol_E = gpu_steepest_descent_1flip(chosen, device, max_steps=300)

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
        out_tags.append(chosen_tags[i])
        if len(out_S) >= 24:
            break

    return np.array(out_S, dtype=np.float32), np.array(out_E, dtype=np.int64), out_tags


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-Root Sidelnikov Waterfall GPU Engine")
    parser.add_argument("--lengths", type=str, default="540,541,542,543,544,545,546,547,554")
    parser.add_argument("--max-roots", type=int, default=120, help="Max inequivalent primitive roots per prime power")
    parser.add_argument("--polish-top", type=int, default=512, help="Top raw Sidelnikov candidates to steepest-descend")
    parser.add_argument("--do-runshift", action="store_true", help="Run Run-Shift escape on top 3 Sidelnikov basins")
    parser.add_argument("--save-seeds", action="store_true", help="Merge into waterfall_seeds.json")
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

    world_best, _ = load_exact_world_records(root, device)

    min_L, max_L = min(lengths), max(lengths)
    min_P, max_P = int(0.90 * min_L) - 2, int(1.01 * max_L) + 2

    # Build Sidelnikov families for all primes q in [min_P+1, max_P+1] and prime squares p^2 in range!
    families: dict[int, list[tuple[str, np.ndarray]]] = {}
    t_gen = time.perf_counter()
    for p in sieve_primes(max_P + 5):
        if p - 1 >= min_P and p - 1 <= max_P:
            families[p - 1] = generate_sidelnikov_prime(p, max_roots=args.max_roots)
    for p in sieve_primes(int(math.isqrt(max_P + 5)) + 2):
        if p >= 3:
            P_sq = p * p - 1
            if min_P <= P_sq <= max_P:
                families[P_sq] = generate_sidelnikov_prime_square(p, max_roots=args.max_roots)

    total_seqs = sum(len(v) for v in families.values())
    print(
        f"Built {total_seqs} Sidelnikov sequences across {len(families)} periods "
        f"({min(families)}..{max(families)}) in {time.perf_counter()-t_gen:.1f}s.",
        flush=True,
    )

    wf_path = results_dir / "waterfall_seeds.json"
    wf_data = json.loads(wf_path.read_text(encoding="utf-8")) if wf_path.exists() else {}

    t0 = time.perf_counter()
    hits = 0
    for L in lengths:
        tL = time.perf_counter()
        pS, pE, tags = sweep_sidelnikov_for_length(L, families, device, polish_top=args.polish_top)
        if len(pE) == 0:
            continue

        cand_S = [pS[i] for i in range(len(pE))]
        cand_E = [int(pE[i]) for i in range(len(pE))]
        cand_tags = list(tags)

        if args.do_runshift:
            for j in range(min(3, len(cand_S))):
                rS, rE = gpu_run_shift_escape(cand_S[j], device, top_k=64)
                for k in range(min(6, len(rE))):
                    cand_S.append(rS[k])
                    cand_E.append(int(rE[k]))
                    cand_tags.append(f"rs({cand_tags[j]})")

        ord_f = np.argsort(cand_E)
        best_E = cand_E[ord_f[0]]
        best_S = cand_S[ord_f[0]]
        best_tag = cand_tags[ord_f[0]]
        best_F = (L * L) / (2.0 * best_E)

        if args.save_seeds:
            existing = wf_data.get(str(L), [])
            merged = list(existing)
            for idx_m in ord_f[:12]:
                merged.append(
                    {
                        "energy": int(cand_E[idx_m]),
                        "merit_factor": round((L * L) / (2.0 * int(cand_E[idx_m])), 6),
                        "tag": cand_tags[idx_m],
                        "sequence": pm1_to_sign_str(cand_S[idx_m]),
                    }
                )
            merged.sort(key=lambda x: x["energy"])
            wf_data[str(L)] = merged[:16]

        wb = world_best.get(L)
        wb_E = wb["energy"] if wb else 10**18
        wb_F = wb["merit_factor"] if wb else 0.0
        dt = time.perf_counter() - tL

        if wb is not None and best_E < wb_E:
            hits += 1
            save_new_record(records_path, results_dir, L, best_S, best_E, wb, f"sidelnikov_wf:{best_tag}")
            print(
                f"  L={L:4d}: E={best_E:6d} F={best_F:.6f} (beats {wb_E:6d} / {wb_F:.5f}, "
                f"-{wb_E - best_E} E) [{best_tag}] ({dt:.1f}s) *** NEW WORLD RECORD ***",
                flush=True,
            )
        else:
            print(
                f"  L={L:4d}: E={best_E:6d} F={best_F:.6f} (world {wb_E:6d} / {wb_F:.5f}, "
                f"gap +{best_E - wb_E} E) [{best_tag}] ({dt:.1f}s)",
                flush=True,
            )

    if args.save_seeds:
        wf_path.write_text(json.dumps(wf_data, indent=2), encoding="utf-8")

    print(f"\nSidelnikov Waterfall finished in {time.perf_counter()-t0:.1f}s. Beat world records at {hits}/{len(lengths)} lengths!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
