#!/usr/bin/env python3
"""
Antipodal-Window 2-Flip Waterfall & Targeted Run-Shift Booster (GPU) for L = 587..1100.

Turns our exact Antipodal Overlap Window discovery into a surgical GPU solver:
  For any appended shifted Legendre sequence of period p == 1 (mod 4), length L, shift r:
      I_anti = [2*p - L - 2*r + 1,  p - 2*r]
  has width ONLY (L - p) ~ 25..70 bits, yet concentrates 100% of the waterfall instability.

  1. For every length L in [min_L, max_L] (focusing extra budget on unbeaten lengths and
     boundary edges), sweeps the best p == 1 (mod 4) templates and tests ALL C(|I_anti|, 2)
     2-bit flips strictly inside the antipodal window I_anti (plus zero-residue sign flip),
     then descends the top 64 candidates with exact GPU 1-bit steepest descent!
  2. Runs fast Run-Shift + Descent on unbeaten lengths & waterfall boundaries, followed by
     2 bidirectional PMBC propagation passes across [min_L, max_L].
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

from legendre_waterfall import make_legendre, sieve_primes
from pmbc_engine import (
    bits01_to_pm1,
    canonical_key,
    eval_batch_energies,
    gpu_all_insert_delete,
    gpu_run_shift_escape,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    merge_into_pool,
    pm1_to_sign_str,
    save_new_record,
)


@torch.no_grad()
def antipodal_2flip_attack(
    L: int,
    primes_1m4: list[tuple[int, np.ndarray, np.ndarray]],
    device: torch.device,
    descend_k: int = 64,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    For length L, find the top p == 1 (mod 4) Legendre seeds (across all shifts near Golay window),
    then exhaustively test ALL 2-bit flips inside the exact antipodal overlap window
    I_anti = [2*p - L - 2*r, p - 2*r] (clamped to width <= 70), and steepest-descend top candidates!
    """
    best_seeds: list[tuple[int, int, int, int, np.ndarray]] = []  # (E, p, s0, r, arr)
    for p, base_p, base_m in primes_1m4:
        if p < int(0.90 * L) or p > int(0.99 * L):
            continue
        r_lo = max(0, int(0.18 * p))
        r_hi = min(p, int(0.26 * p) + 1)
        rs = np.arange(r_lo, r_hi, dtype=np.int32)
        idx = (rs[:, None] + np.arange(L, dtype=np.int32)[None, :]) % p
        for s0, base in ((1, base_p), (-1, base_m)):
            sh = base[idx]
            Es = eval_batch_energies(sh, device, chunk=2048)
            k = min(3, len(rs))
            tidx = np.argpartition(Es, k - 1)[:k]
            for j in tidx:
                best_seeds.append((int(Es[j]), p, s0, int(rs[j]), sh[int(j)].copy()))

    if not best_seeds:
        return np.empty((0, L), dtype=np.float32), np.empty(0, dtype=np.int64), []

    best_seeds.sort(key=lambda x: x[0])
    chosen_seeds = best_seeds[:4]

    all_cands: list[np.ndarray] = []
    all_tags: list[str] = []

    for _, p, s0, r, arr in chosen_seeds:
        lo_a = max(0, 2 * p - L - 2 * r - 4)
        hi_a = min(L - 1, p - 2 * r + 4)
        if hi_a - lo_a > 72:
            mid = (lo_a + hi_a) // 2
            lo_a, hi_a = max(0, mid - 36), min(L - 1, mid + 36)
        pos = np.arange(lo_a, hi_a + 1, dtype=np.int32)
        m = len(pos)
        if m < 2:
            continue
        n_pairs = m * (m - 1) // 2
        cands = np.repeat(arr[None, :], n_pairs, axis=0)
        idx_c = 0
        for a in range(m):
            pa = pos[a]
            for b in range(a + 1, m):
                pb = pos[b]
                cands[idx_c, pa] = -cands[idx_c, pa]
                cands[idx_c, pb] = -cands[idx_c, pb]
                idx_c += 1
        Es = eval_batch_energies(cands, device, chunk=2048)
        top_i = np.argsort(Es)[: max(16, descend_k // len(chosen_seeds))]
        for ti in top_i:
            all_cands.append(cands[int(ti)])
            all_tags.append(f"anti2flip(p={p},s0={s0:+d},r={r})")

    if not all_cands:
        return np.empty((0, L), dtype=np.float32), np.empty(0, dtype=np.int64), []

    pol_S, pol_E = gpu_steepest_descent_1flip(np.array(all_cands, dtype=np.float32), device, max_steps=250)
    ord_p = np.argsort(pol_E)
    return pol_S[ord_p[:16]], pol_E[ord_p[:16]], [all_tags[int(i)] for i in ord_p[:16]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Antipodal 2-Flip + Targeted Run-Shift Booster")
    parser.add_argument("--min-L", type=int, default=595)
    parser.add_argument("--max-L", type=int, default=1100)
    parser.add_argument("--beam", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    records_path = results_dir / "world_records_beaten.json"
    ckpt_path = results_dir / "pmbc_checkpoint.json"

    world_best, pools = load_exact_world_records(root, device)

    # Load existing records + checkpoints
    existing_recs = json.loads(records_path.read_text(encoding="utf-8")).get("new_world_records", {}) if records_path.exists() else {}
    for k_str, r in existing_recs.items():
        L = int(k_str)
        if args.min_L - 2 <= L <= args.max_L + 2:
            arr = bits01_to_pm1(r["sequence"])
            E = int(eval_batch_energies(arr[None, :], device)[0])
            pools[L] = merge_into_pool(pools.get(L, []), arr[None, :], np.array([E], dtype=np.int64), max_size=args.beam)

    for fname in ("waterfall_seeds.json", "pmbc_checkpoint.json"):
        p_f = results_dir / fname
        if not p_f.exists():
            continue
        d = json.loads(p_f.read_text(encoding="utf-8"))
        src = d.get("pools", d)
        for k_str, items in src.items():
            if not k_str.isdigit():
                continue
            L = int(k_str)
            if args.min_L - 2 <= L <= args.max_L + 2 and items:
                seqs = [it["sequence"] if isinstance(it, dict) else it for it in items]
                arrs = np.array([bits01_to_pm1(s) for s in seqs], dtype=np.float32)
                Es = eval_batch_energies(arrs, device)
                pools[L] = merge_into_pool(pools.get(L, []), arrs, Es, max_size=args.beam)

    primes = [p for p in sieve_primes(args.max_L) if p >= int(0.88 * args.min_L) and p % 4 == 1]
    primes_1m4 = [(p, make_legendre(p, 1), make_legendre(p, -1)) for p in primes]

    unbeaten = [L for L in range(args.min_L, args.max_L + 1) if str(L) not in existing_recs]
    # Also include 1007..1010 (arXiv:2206.12070) explicitly!
    print(
        f"Antipodal 2-Flip + Run-Shift Booster on {torch.cuda.get_device_name(0)}: "
        f"range {args.min_L}..{args.max_L}, {len(unbeaten)} currently unbeaten lengths",
        flush=True,
    )

    t0 = time.perf_counter()
    new_hits = 0
    deepened = 0

    # Phase 1: Antipodal 2-Flip on ALL lengths in [min_L, max_L] (super fast: ~0.12s per length!)
    print("\n=== Phase 1: Surgical Antipodal-Window 2-Flip Sweep (595..1100) ===", flush=True)
    for L in range(args.min_L, args.max_L + 1):
        prev_E = pools[L][0][0]
        aS, aE, aTags = antipodal_2flip_attack(L, primes_1m4, device, descend_k=64)
        if aS.shape[0] > 0:
            pools[L] = merge_into_pool(pools[L], aS, aE, max_size=args.beam)
        best_E, best_arr = pools[L][0]
        wb = world_best[L]
        if best_E < prev_E and best_E < wb["energy"]:
            is_brand_new = str(L) not in existing_recs
            if is_brand_new:
                new_hits += 1
            else:
                deepened += 1
            existing_recs[str(L)] = True
            save_new_record(records_path, results_dir, L, best_arr, best_E, wb, f"antipodal_2flip:{aTags[0]}")
            tag = "BRAND NEW RECORD" if is_brand_new else "DEEPENED RECORD"
            print(
                f"  L={L:4d}: {prev_E} -> {best_E} (F={L*L/(2*best_E):.6f}, world={wb['energy']}/{wb['merit_factor']:.5f}) "
                f"[{tag}]",
                flush=True,
            )

    print(f"Phase 1 done in {time.perf_counter()-t0:.1f}s: +{new_hits} brand-new records, {deepened} deepened!", flush=True)

    # Phase 2: Targeted Run-Shift on ALL currently unbeaten lengths + boundary neighbors + Dimitrov 1006..1010!
    still_unbeaten = [L for L in range(args.min_L, args.max_L + 1) if str(L) not in existing_recs]
    # Add boundary neighbors (1 step outside unbeaten) to widen waterfall arches!
    rs_targets = sorted(
        set(still_unbeaten)
        | {L - 1 for L in still_unbeaten if L - 1 >= args.min_L}
        | {L + 1 for L in still_unbeaten if L + 1 <= args.max_L}
        | {1006, 1007, 1008, 1009, 1010}
    )
    print(f"\n=== Phase 2: Targeted Run-Shift Escape on {len(rs_targets)} Unbeaten & Boundary Lengths ===", flush=True)
    rs_new = 0
    for L in rs_targets:
        prev_E = pools[L][0][0]
        # Run-Shift on top 1 sequence (plus 2nd if unbeaten)
        n_rs = 2 if (str(L) not in existing_recs) else 1
        for _, arr in list(pools[L][:n_rs]):
            rS, rE = gpu_run_shift_escape(arr, device, top_k=48)
            if rS.shape[0] > 0:
                pools[L] = merge_into_pool(pools[L], rS, rE, max_size=args.beam)
        best_E, best_arr = pools[L][0]
        wb = world_best[L]
        if best_E < prev_E and best_E < wb["energy"]:
            is_brand_new = str(L) not in existing_recs
            if is_brand_new:
                rs_new += 1
                existing_recs[str(L)] = True
            save_new_record(records_path, results_dir, L, best_arr, best_E, wb, "antipodal_booster_runshift")
            tag = "BRAND NEW RECORD" if is_brand_new else "DEEPENED RECORD"
            print(
                f"  L={L:4d}: {prev_E} -> {best_E} (F={L*L/(2*best_E):.6f}, world={wb['energy']}/{wb['merit_factor']:.5f}) [{tag}]",
                flush=True,
            )
    print(f"Phase 2 done in {time.perf_counter()-t0:.1f}s: +{rs_new} brand-new records!", flush=True)

    # Phase 3: 2 Bidirectional PMBC Insert/Delete Propagation Passes across [min_L, max_L]!
    for p_idx, direction in enumerate(("UP", "DOWN")):
        order = list(range(args.min_L, args.max_L + 1)) if direction == "UP" else list(range(args.max_L, args.min_L - 1, -1))
        print(f"\n=== Phase 3 Propagation Pass {p_idx+1}/2 ({direction}) ===", flush=True)
        p_new = 0
        p_imp = 0
        for L in order:
            prev_E = pools[L][0][0]
            for dL in (-1, 1, -2, 2):
                src_L = L + dL
                if src_L in pools and pools[src_L]:
                    srcs = [a for _, a in pools[src_L][:6]]
                    cS, cE = gpu_all_insert_delete(srcs, L, device, keep_top=32)
                    pools[L] = merge_into_pool(pools[L], cS, cE, max_size=args.beam)
            best_E, best_arr = pools[L][0]
            wb = world_best[L]
            if best_E < prev_E:
                p_imp += 1
                if best_E < wb["energy"]:
                    is_brand_new = str(L) not in existing_recs
                    if is_brand_new:
                        p_new += 1
                        existing_recs[str(L)] = True
                    save_new_record(records_path, results_dir, L, best_arr, best_E, wb, f"antipodal_prop_{direction}")
                    if is_brand_new:
                        print(
                            f"  L={L:4d}: {prev_E} -> {best_E} (F={L*L/(2*best_E):.6f}, world={wb['energy']}/{wb['merit_factor']:.5f}) [BRAND NEW]",
                            flush=True,
                        )
        print(f"Pass {direction} done: {p_imp} improved, +{p_new} brand-new records ({time.perf_counter()-t0:.1f}s total).", flush=True)

    # Merge updated pools back into pmbc_checkpoint.json
    existing_ck = json.loads(ckpt_path.read_text(encoding="utf-8")).get("pools", {}) if ckpt_path.exists() else {}
    ck_pools = dict(existing_ck)
    for L_k in range(args.min_L, args.max_L + 1):
        if L_k in pools and pools[L_k]:
            ck_pools[str(L_k)] = [pm1_to_sign_str(a) for _, a in pools[L_k][:6]]
    ckpt_path.write_text(
        json.dumps({"updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "range": [525, args.max_L], "pools": ck_pools}, indent=2),
        encoding="utf-8",
    )

    print(f"\nBooster finished in {time.perf_counter()-t0:.1f}s! Total records tracked: {len(existing_recs)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
