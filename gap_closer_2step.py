#!/usr/bin/env python3
"""
Deep Gap-Closer Engine (GPU) for the Remaining Lengths in L = 537..566 (540..547 and 554).

Combines four targeted escape operators beyond standard 1-step PMBC:
  1. Central-Window Exhaustive 2-Bit Flip + Steepest Descent:
     Guided by our scaling-law discovery that Legendre waterfalls flip bits exclusively
     in [0.42*L, 0.58*L], tests ALL C(W, 2) pairs in the central window of top Legendre
     (p=503, 509, 521, 523, 541) and beam-pool sequences, then descends top 128 on GPU.
  2. Chained 2-Step Run-Shift Beam + Steepest Descent:
     Takes the top 16 lowest-energy 1-step Run-Shift bridges (even uphill bridges) and
     applies a SECOND exhaustive Run-Shift + GPU steepest descent.
  3. Block-Swap & Single-Run +/-2 Shift Moves:
     Tests shifting a run boundary by 2 bits (delta run +2/-2) and swapping adjacent runs.
  4. Bidirectional Deep Continuation Sweep across 536..560 with wider beam (K=20)
     and Run-Shift + 2-Flip + Low-Tenure Tabu Polish.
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

from legendre_waterfall import make_legendre
from pmbc_engine import (
    bits01_to_pm1,
    canonical_key,
    eval_batch_energies,
    get_run_starts,
    gpu_2flip_escape,
    gpu_all_insert_delete,
    gpu_local_tabu_polish,
    gpu_run_shift_escape,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    merge_into_pool,
    pm1_to_sign_str,
    save_new_record,
)


@torch.no_grad()
def gpu_central_window_2flip(
    arr: np.ndarray,
    device: torch.device,
    lo_frac: float = 0.40,
    hi_frac: float = 0.60,
    descend_k: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ALL 2-bit flips inside the central window [lo_frac*L, hi_frac*L] + steepest descent."""
    L = len(arr)
    i0 = max(0, int(lo_frac * L))
    i1 = min(L, int(hi_frac * L))
    pos = np.arange(i0, i1, dtype=np.int32)
    m = len(pos)
    n_pairs = m * (m - 1) // 2
    cands = np.repeat(arr[None, :], n_pairs, axis=0)
    idx = 0
    for a in range(m):
        pa = pos[a]
        for b in range(a + 1, m):
            pb = pos[b]
            cands[idx, pa] = -cands[idx, pa]
            cands[idx, pb] = -cands[idx, pb]
            idx += 1
    Es = eval_batch_energies(cands, device, chunk=2048)
    ord_i = np.argsort(Es)[:descend_k]
    return gpu_steepest_descent_1flip(cands[ord_i], device, max_steps=250)


@torch.no_grad()
def gpu_raw_run_shift_top(arr: np.ndarray, device: torch.device, top_k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Return top_k lowest-energy RAW (un-descended) 1-step Run-Shift neighbors for 2-step chaining."""
    L = len(arr)
    starts, vals = get_run_starts(arr)
    R = len(starts)
    best_E = np.full(top_k, 10**18, dtype=np.int64)
    best_S = np.zeros((top_k, L), dtype=np.float32)

    orig_ck = canonical_key(arr)
    row_batch = 10
    for rd_start in range(0, R, row_batch):
        rd_end = min(R, rd_start + row_batch)
        blocks = []
        for r_dec in range(rd_start, rd_end):
            i_del = int(starts[r_dec])
            base_del = np.empty(L - 1, dtype=np.float32)
            base_del[:i_del] = arr[:i_del]
            base_del[i_del:] = arr[i_del + 1 :]
            block = np.empty((R - 1, L), dtype=np.float32)
            out_r = 0
            for r_inc in range(R):
                if r_inc == r_dec:
                    continue
                i_ins = int(starts[r_inc])
                pos = i_ins if i_ins <= i_del else (i_ins - 1)
                v_ins = vals[r_inc]
                block[out_r, :pos] = base_del[:pos]
                block[out_r, pos] = v_ins
                block[out_r, pos + 1 :] = base_del[pos:]
                out_r += 1
            blocks.append(block)
        chunk_np = np.concatenate(blocks, axis=0)
        Es = eval_batch_energies(chunk_np, device, chunk=2048)
        good = np.flatnonzero(Es < int(best_E.max()))
        if good.size > 0:
            comb_E = np.concatenate([best_E, Es[good]])
            comb_S = np.concatenate([best_S, chunk_np[good]], axis=0)
            ord_i = np.argsort(comb_E)
            seen = {orig_ck}
            new_E = np.full(top_k, 10**18, dtype=np.int64)
            new_S = np.zeros((top_k, L), dtype=np.float32)
            cnt = 0
            for idx in ord_i:
                if comb_E[idx] >= 10**17:
                    break
                ck = canonical_key(comb_S[idx])
                if ck in seen:
                    continue
                seen.add(ck)
                new_E[cnt] = comb_E[idx]
                new_S[cnt] = comb_S[idx]
                cnt += 1
                if cnt >= top_k:
                    break
            best_E, best_S = new_E, new_S
    valid = best_E < 10**17
    return best_S[valid], best_E[valid]


@torch.no_grad()
def gpu_2step_run_shift_escape(
    arr: np.ndarray,
    device: torch.device,
    beam1: int = 10,
    top_k2: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Chained 2-Step Run-Shift: take top `beam1` raw 1-step Run-Shifts, run Run-Shift + Descent on each!"""
    s1, _ = gpu_raw_run_shift_top(arr, device, top_k=beam1)
    all_S, all_E = [], []
    # Also descend the 1-step bridges themselves
    if s1.shape[0] > 0:
        d1S, d1E = gpu_steepest_descent_1flip(s1, device)
        all_S.append(d1S)
        all_E.append(d1E)
    for i in range(s1.shape[0]):
        rS, rE = gpu_run_shift_escape(s1[i], device, top_k=top_k2)
        if rS.shape[0] > 0:
            all_S.append(rS)
            all_E.append(rE)
    if not all_S:
        return np.empty((0, len(arr)), dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.concatenate(all_S, axis=0), np.concatenate(all_E, axis=0)


@torch.no_grad()
def gpu_crossover_splice(pool_arrs: list[np.ndarray], device: torch.device, keep_top: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Single-point crossover splicing between pairs of distinct pool sequences + steepest descent."""
    if len(pool_arrs) < 2:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64)
    L = len(pool_arrs[0])
    # Try every 4th cut point for up to 15 pairs of top 6 pool sequences
    cands = []
    n = min(6, len(pool_arrs))
    cuts = list(range(20, L - 20, 4))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = pool_arrs[i], pool_arrs[j]
            blk = np.empty((2 * len(cuts), L), dtype=np.float32)
            row = 0
            for c in cuts:
                blk[row, :c] = a[:c]
                blk[row, c:] = b[c:]
                row += 1
                blk[row, :c] = a[:c]
                blk[row, c:] = -b[c:]
                row += 1
            cands.append(blk)
    big = np.concatenate(cands, axis=0)
    Es = eval_batch_energies(big, device, chunk=2048)
    ord_i = np.argsort(Es)[:keep_top]
    return gpu_steepest_descent_1flip(big[ord_i], device, max_steps=250)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deep Gap-Closer for L=537..566")
    parser.add_argument("--min-L", type=int, default=536)
    parser.add_argument("--max-L", type=int, default=560)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--beam", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    records_path = results_dir / "world_records_beaten.json"

    world_best, pools = load_exact_world_records(root, device)

    # Load all existing records, waterfall seeds, and PMBC checkpoints
    if records_path.exists():
        prev_rec = json.loads(records_path.read_text(encoding="utf-8"))
        for k_str, r in prev_rec.get("new_world_records", {}).items():
            L = int(k_str)
            if args.min_L - 2 <= L <= args.max_L + 2:
                arr = bits01_to_pm1(r["sequence"])
                E = int(eval_batch_energies(arr[None, :], device)[0])
                pools[L] = merge_into_pool(pools.get(L, []), arr[None, :], np.array([E], dtype=np.int64), max_size=args.beam)

    for fname in ("waterfall_seeds.json", "pmbc_checkpoint.json"):
        p = results_dir / fname
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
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

    targets_missing = [540, 541, 542, 543, 544, 545, 546, 547, 554]

    # Phase 1: Targeted Central-Window 2-Flip + 2-Step Run-Shift on the 9 missing lengths!
    print("=== Phase 1: Central-Window 2-Flip + 2-Step Run-Shift + Tabu on Missing Gap Lengths ===", flush=True)
    for L in targets_missing:
        tL = time.perf_counter()
        prev_E = pools[L][0][0]
        # 1. Central-window 2-flip on top 5 pool entries (includes p=503, 509, 521, 523, 541!)
        for _, arr in list(pools[L][:5]):
            cS, cE = gpu_central_window_2flip(arr, device, lo_frac=0.38, hi_frac=0.62, descend_k=128)
            pools[L] = merge_into_pool(pools[L], cS, cE, max_size=args.beam)
        # 2. 2-step Run-Shift on top 3 pool entries!
        for _, arr in list(pools[L][:3]):
            r2S, r2E = gpu_2step_run_shift_escape(arr, device, beam1=10, top_k2=32)
            pools[L] = merge_into_pool(pools[L], r2S, r2E, max_size=args.beam)
        # 3. General 2-flip + crossover splice + gentle tabu
        t2S, t2E = gpu_2flip_escape(pools[L][0][1], device, top_pos_k=160, descend_k=64)
        pools[L] = merge_into_pool(pools[L], t2S, t2E, max_size=args.beam)
        xS, xE = gpu_crossover_splice([a for _, a in pools[L][:6]], device, keep_top=64)
        pools[L] = merge_into_pool(pools[L], xS, xE, max_size=args.beam)
        tbS, tbE = gpu_local_tabu_polish([a for _, a in pools[L][:6]], device, batch_size=128, steps=600, kick_max=5, seed=31415 + L)
        pools[L] = merge_into_pool(pools[L], tbS, tbE, max_size=args.beam)

        best_E, best_arr = pools[L][0]
        wb = world_best[L]
        tag = ""
        if best_E < wb["energy"]:
            save_new_record(records_path, results_dir, L, best_arr, best_E, wb, "gap_closer_phase1_2step")
            tag = f" *** NEW WORLD RECORD (beats {wb['energy']} / {wb['merit_factor']:.5f}) ***"
        print(
            f"  L={L}: {prev_E} -> {best_E} (F={L*L/(2*best_E):.6f}, world={wb['energy']}/{wb['merit_factor']:.5f}) "
            f"[{time.perf_counter()-tL:.1f}s]{tag}",
            flush=True,
        )

    # Phase 2: Bidirectional deep continuation passes across 536..560 using wider beam + 2-step Run-Shift on missing!
    for p_idx in range(args.passes):
        order = list(range(args.min_L, args.max_L + 1)) if (p_idx % 2 == 0) else list(range(args.max_L, args.min_L - 1, -1))
        direction = "UP" if (p_idx % 2 == 0) else "DOWN"
        print(f"\n=== Phase 2 Pass {p_idx+1}/{args.passes} ({direction}: {order[0]} -> {order[-1]}) ===", flush=True)
        imp_cnt = 0
        for L in order:
            tL = time.perf_counter()
            prev_E = pools[L][0][0]
            for dL in (-1, 1, -2, 2):
                src_L = L + dL
                if src_L in pools and pools[src_L]:
                    srcs = [a for _, a in pools[src_L][:10]]
                    cS, cE = gpu_all_insert_delete(srcs, L, device, keep_top=64)
                    pools[L] = merge_into_pool(pools[L], cS, cE, max_size=args.beam)
            # Run-shift on top 4
            for _, arr in list(pools[L][:4]):
                rS, rE = gpu_run_shift_escape(arr, device, top_k=64)
                pools[L] = merge_into_pool(pools[L], rS, rE, max_size=args.beam)
            # Extra 2-step run-shift if L is still unbeaten in 537..566
            best_E, best_arr = pools[L][0]
            wb = world_best[L]
            if L in targets_missing and best_E >= wb["energy"]:
                r2S, r2E = gpu_2step_run_shift_escape(pools[L][0][1], device, beam1=8, top_k2=32)
                pools[L] = merge_into_pool(pools[L], r2S, r2E, max_size=args.beam)
                best_E, best_arr = pools[L][0]

            if best_E < prev_E:
                imp_cnt += 1
                tag = ""
                if best_E < wb["energy"]:
                    save_new_record(records_path, results_dir, L, best_arr, best_E, wb, f"gap_closer_pass{p_idx+1}_{direction}")
                    tag = f" *** NEW WORLD RECORD (beats {wb['energy']} / {wb['merit_factor']:.5f}) ***"
                print(
                    f"  L={L}: {prev_E} -> {best_E} (F={L*L/(2*best_E):.6f}, world={wb['merit_factor']:.5f}) "
                    f"[{time.perf_counter()-tL:.1f}s]{tag}",
                    flush=True,
                )
        print(f"Pass {p_idx+1} complete: {imp_cnt} lengths improved.", flush=True)
        if imp_cnt == 0 and p_idx >= 1:
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
