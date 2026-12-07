#!/usr/bin/env python3
"""
Targeted Attack on Even-Length & Local-Dip Published Records in L = 450..527
(arXiv:2409.07222, arXiv:2607.09688 Vega A100 Supercomputer & mdayan8/labs-continuation).

Why this works:
  Supercomputer skew-symmetric solvers only optimize ODD lengths (where oddE = 0).
  Even lengths right next to record odd peaks (like L = 452 next to 451 at F=8.055,
  L = 460 next to 461 at 7.828, L = 454 next to 455 at 7.936, L = 508/510 next to 509,
  L = 524 next to 525) show sharp -0.13 to -0.24 merit-factor dips!

  Applies our full multi-operator GPU escape suite directly to those dips:
    1. Exhaustive all-position insert/delete from L-1, L+1, L-2, L+2 (and ALL L-1/L+1 pairs!)
    2. Exhaustive 1-step & chained 2-step Run-Shift + Steepest Descent
    3. Exhaustive 2-bit flip escape (top 180 lowest-delta positions)
    4. Guided Local Search (Dynamic Lag Weighting) + Low-Tenure Local GPU Tabu Polish
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import torch

from gap_closer_2step import gpu_2step_run_shift_escape
from mseq_and_full_waterfall import gpu_gls_escape
from pmbc_engine import (
    canonical_key,
    eval_batch_energies,
    gpu_2flip_escape,
    gpu_all_insert_delete,
    gpu_local_tabu_polish,
    gpu_run_shift_escape,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    merge_into_pool,
    save_new_record,
)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    records_path = results_dir / "world_records_beaten.json"

    world_best, pools = load_exact_world_records(root, device)

    # Identify top 20 sharpest local dips in 450..527 (including even dips and weak odd lengths)
    dips = []
    for L in range(450, 528):
        if L not in world_best:
            continue
        nb_max = max(
            world_best[L - 1]["merit_factor"] if (L - 1) in world_best else 0.0,
            world_best[L + 1]["merit_factor"] if (L + 1) in world_best else 0.0,
        )
        dips.append((nb_max - world_best[L]["merit_factor"], L))
    dips.sort(reverse=True)
    targets = [L for _, L in dips[:22]]

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"Attacking top {len(targets)} dips in L=450..527 on {dev_name}: {targets}",
        flush=True,
    )

    t0 = time.perf_counter()
    hits = 0

    for L in targets:
        tL = time.perf_counter()
        wb = world_best[L]
        wb_E = int(wb["energy"])
        wb_F = float(wb["merit_factor"])
        pool = list(pools.get(L, []))

        # 1. All-position insert/delete from L-1, L+1, L-2, L+2
        for dL in (-1, 1, -2, 2):
            src_L = L + dL
            if src_L in pools and pools[src_L]:
                srcs = [a for _, a in pools[src_L][:6]]
                cS, cE = gpu_all_insert_delete(srcs, L, device, keep_top=64)
                pool = merge_into_pool(pool, cS, cE, max_size=20)

        # 2. 1-step Run-Shift on top 5 pool entries
        for _, arr in list(pool[:5]):
            rS, rE = gpu_run_shift_escape(arr, device, top_k=64)
            pool = merge_into_pool(pool, rS, rE, max_size=20)

        # 3. Chained 2-step Run-Shift on top 2 pool entries
        for _, arr in list(pool[:2]):
            r2S, r2E = gpu_2step_run_shift_escape(arr, device, beam1=10, top_k2=32)
            pool = merge_into_pool(pool, r2S, r2E, max_size=20)

        # 4. 2-flip escape on top 2 pool entries
        for _, arr in list(pool[:2]):
            f2S, f2E = gpu_2flip_escape(arr, device, top_pos_k=180, descend_k=64)
            pool = merge_into_pool(pool, f2S, f2E, max_size=20)

        # 5. Guided Local Search (Dynamic Lag Weighting) + Low-Tenure GPU Tabu
        gS, gE = gpu_gls_escape([a for _, a in pool[:6]], device, batch_size=128, gls_rounds=10, steps_per_round=70, seed=4500 + L)
        pool = merge_into_pool(pool, gS, gE, max_size=20)

        tbS, tbE = gpu_local_tabu_polish([a for _, a in pool[:6]], device, batch_size=128, steps=800, kick_max=5, seed=8888 + L)
        pool = merge_into_pool(pool, tbS, tbE, max_size=20)

        pools[L] = pool
        best_E, best_arr = pool[0]
        best_F = (L * L) / (2.0 * best_E)
        tag = ""
        if best_E < wb_E:
            hits += 1
            save_new_record(records_path, results_dir, L, best_arr, best_E, wb, "supercomputer_dip_attack")
            tag = f" *** BEAT SUPERCOMPUTER RECORD ({wb['source']}, -{wb_E - best_E} E, +{best_F - wb_F:.5f} F) ***"
        print(
            f"  L={L:3d}: best E={best_E:5d} F={best_F:.6f} (world {wb_E:5d} / {wb_F:.5f}, {wb['source']}) "
            f"[{time.perf_counter()-tL:.1f}s]{tag}",
            flush=True,
        )

    print(f"\nDip attack finished in {time.perf_counter()-t0:.1f}s. Beat {hits}/{len(targets)} records in L=450..527!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
