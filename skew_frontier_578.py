#!/usr/bin/env python3
"""
Seeded Skew-Symmetric Frontier Engine (CPU 16-core SIMD SAW + GPU Relaxation).

Targets breaking F > 7.0 at L = 578, 579, 580+ (longest sequences in history above F = 7.0!)
and improving L = 574..586 by exploiting a key structural observation:
  - L = 573 (E=22,558, F=7.2774) and L = 575 (E=22,999, F=7.1878) are 100% skew-symmetric (oddE = 0).
  - By contrast, the published L = 577 (oddE=556) and L = 579 (oddE=1,664) records broke
    skew-symmetry! Keeping oddE = 0 via skew-symmetric half-space continuation + multi-wave
    16-core SIMD Self-Avoiding Walk (SAW) searches in half the dimension (m ~ 290) at 100k+ steps/s.
  - Every improved odd skew-symmetric basin at L = 577, 579, 581 is then relaxed to neighboring
    even lengths (L = 576, 578, 580, 582) using GPU all-position insert/delete + steepest descent
    + Run-Shift + Guided Local Search!
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

from pmbc_engine import (
    bits01_to_pm1,
    canonical_key,
    eval_batch_energies,
    gpu_all_insert_delete,
    gpu_run_shift_escape,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    pm1_to_sign_str,
    save_new_record,
)
from mseq_and_full_waterfall import gpu_gls_escape
from saw_engine import exact_energy_full, expand_skew, run_saw_batch


def is_skew_symmetric(arr: np.ndarray) -> bool:
    L = len(arr)
    if L % 2 == 0:
        return False
    mid = L // 2
    for j in range(1, mid + 1):
        expected = arr[mid - j] if (j % 2 == 0) else -arr[mid - j]
        if arr[mid + j] != expected:
            return False
    return True


def seq_to_half(arr: np.ndarray) -> np.ndarray:
    """Extract first m = (L+1)//2 elements of a skew-symmetric odd sequence as int32."""
    m = (len(arr) + 1) // 2
    return np.array([1 if x > 0 else -1 for x in arr[:m]], dtype=np.int32)


def all_skew_extensions(half: np.ndarray) -> np.ndarray:
    """
    Generate ALL skew-preserving +2 extensions of `half` (m -> m+1) by inserting +1 or -1
    at ANY position 0..m (not just the outer endpoint!).
    """
    m = len(half)
    out = np.empty((2 * (m + 1), m + 1), dtype=np.int32)
    row = 0
    for pos in range(m + 1):
        for val in (1, -1):
            out[row, :pos] = half[:pos]
            out[row, pos] = val
            out[row, pos + 1 :] = half[pos:]
            row += 1
    return out


def all_skew_deletions(half: np.ndarray) -> np.ndarray:
    """Generate ALL skew-preserving -2 deletions of `half` (m -> m-1)."""
    m = len(half)
    out = np.empty((m, m - 1), dtype=np.int32)
    for pos in range(m):
        out[pos, :pos] = half[:pos]
        out[pos, pos:] = half[pos + 1 :]
    return out


def score_halves_gpu(halves: np.ndarray, device: torch.device) -> np.ndarray:
    """Expand skew halves to full float32 sequences and score exact energies on GPU."""
    B, m = halves.shape
    L = 2 * m - 1
    full = np.empty((B, L), dtype=np.float32)
    for i in range(B):
        full[i] = expand_skew(halves[i]).astype(np.float32)
    return eval_batch_energies(full, device, chunk=2048)


def dedup_halves(halves: np.ndarray, energies: np.ndarray, max_keep: int = 16) -> tuple[list[np.ndarray], list[int]]:
    order = np.argsort(energies)
    out_h: list[np.ndarray] = []
    out_e: list[int] = []
    seen: set[bytes] = set()
    for idx in order:
        h = halves[idx]
        # Canonicalize negation via first bit
        h_can = -h if h[0] < 0 else h
        k = (h_can > 0).astype(np.uint8).tobytes()
        if k in seen:
            continue
        seen.add(k)
        out_h.append(h.copy())
        out_e.append(int(energies[idx]))
        if len(out_h) >= max_keep:
            break
    return out_h, out_e


def main() -> int:
    parser = argparse.ArgumentParser(description="Seeded Skew-Symmetric Frontier Attack (L=575..583)")
    parser.add_argument("--steps", type=int, default=250000, help="SAW steps per walker per wave")
    parser.add_argument("--stagnation", type=int, default=60000, help="Early stop stagnation per walker")
    parser.add_argument("--waves", type=int, default=3, help="Multi-wave elite SAW rounds per odd length")
    parser.add_argument("--batch", type=int, default=32, help="Walkers per wave (multiple of 16 CPU cores)")
    parser.add_argument("--seed", type=int, default=7777)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    records_path = results_dir / "world_records_beaten.json"

    world_best, pools = load_exact_world_records(root, device)

    # Extract skew-symmetric seeds at L = 573 and L = 575
    skew_pools: dict[int, list[tuple[int, np.ndarray]]] = {}
    for L in (573, 575):
        wb = world_best[L]
        arr = bits01_to_pm1(wb["sequence"])
        assert is_skew_symmetric(arr), f"Expected L={L} to be skew-symmetric!"
        h = seq_to_half(arr)
        skew_pools[L] = [(int(wb["energy"]), h)]
        print(f"Loaded skew seed L={L}: E={wb['energy']} F={wb['merit_factor']:.6f}", flush=True)

    # Warm up Numba JIT once
    _ = run_saw_batch(np.array([skew_pools[575][0][1]], dtype=np.int32), 100, 1, 50)

    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()

    # Step UP through odd lengths: 577, 579, 581, 583
    for L in (577, 579, 581):
        tL = time.perf_counter()
        m = (L + 1) // 2
        prev_L = L - 2

        # Generate ALL skew-preserving extensions from top 4 elites at L - 2
        ext_list = [all_skew_extensions(h) for _, h in skew_pools[prev_L][:4]]
        all_ext = np.concatenate(ext_list, axis=0)
        ext_E = score_halves_gpu(all_ext, device)
        elites_h, elites_e = dedup_halves(all_ext, ext_E, max_keep=16)

        print(
            f"\n=== Skew-SAW Frontier L={L} (m={m}) | best raw skew-ext E={elites_e[0]} "
            f"F={(L*L)/(2*elites_e[0]):.6f} | world E={world_best[L]['energy']} F={world_best[L]['merit_factor']:.6f} ===",
            flush=True,
        )

        # Multi-wave 16-core SIMD SAW!
        for wave in range(1, args.waves + 1):
            starts = np.empty((args.batch, m), dtype=np.int32)
            # First min(len(elites), batch//3) are unperturbed elites, rest are gently kicked (1..8 bits)
            n_pure = min(len(elites_h), max(4, args.batch // 4))
            for b in range(n_pure):
                starts[b] = elites_h[b]
            for b in range(n_pure, args.batch):
                base = elites_h[b % min(8, len(elites_h))].copy()
                k = int(rng.integers(1, 9))
                pos = rng.choice(m, size=k, replace=False)
                base[pos] = -base[pos]
                starts[b] = base

            oh, oe, os_arr = run_saw_batch(
                starts, args.steps, args.seed + L * 10007 + wave * 997, args.stagnation
            )
            # Merge into elites
            comb_h = np.concatenate([np.array(elites_h, dtype=np.int32), oh], axis=0)
            comb_e = np.concatenate([np.array(elites_e, dtype=np.int64), oe], axis=0)
            elites_h, elites_e = dedup_halves(comb_h, comb_e, max_keep=16)

            best_e = elites_e[0]
            best_f = (L * L) / (2.0 * best_e)
            tot_steps = int(os_arr.sum())
            tag = ""
            if best_e < world_best[L]["energy"]:
                full_arr = expand_skew(elites_h[0]).astype(np.float32)
                save_new_record(
                    records_path, results_dir, L, full_arr, best_e, world_best[L],
                    f"skew_saw_frontier(wave={wave},steps={args.steps})"
                )
                tag = f" *** NEW WORLD RECORD (beats {world_best[L]['energy']} / {world_best[L]['merit_factor']:.5f}) ***"
            print(
                f"  [L={L} wave {wave}/{args.waves}] best E={best_e} F={best_f:.6f} "
                f"steps={tot_steps:,} [{time.perf_counter()-tL:.1f}s]{tag}",
                flush=True,
            )

        skew_pools[L] = list(zip(elites_e, elites_h))

    # Also do a DOWNWARD pass: 581 -> 579 -> 577 (deletions can discover lower basins!)
    for L in (579, 577):
        m = (L + 1) // 2
        del_list = [all_skew_deletions(h) for _, h in skew_pools[L + 2][:6]]
        all_del = np.concatenate(del_list, axis=0)
        del_E = score_halves_gpu(all_del, device)
        d_h, d_e = dedup_halves(all_del, del_E, max_keep=16)
        oh, oe, _ = run_saw_batch(np.array(d_h, dtype=np.int32), args.steps, args.seed + L * 33331, args.stagnation)
        comb_h = np.concatenate([np.array([h for _, h in skew_pools[L]], dtype=np.int32), oh], axis=0)
        comb_e = np.concatenate([np.array([e for e, _ in skew_pools[L]], dtype=np.int64), oe], axis=0)
        elites_h, elites_e = dedup_halves(comb_h, comb_e, max_keep=16)
        skew_pools[L] = list(zip(elites_e, elites_h))
        if elites_e[0] < world_best[L]["energy"]:
            full_arr = expand_skew(elites_h[0]).astype(np.float32)
            save_new_record(records_path, results_dir, L, full_arr, elites_e[0], world_best[L], "skew_saw_frontier_down")
            print(
                f"  [DOWN L={L}] NEW WORLD RECORD E={elites_e[0]} F={(L*L)/(2*elites_e[0]):.6f}!",
                flush=True,
            )

    # Now relax ALL skew pools (575, 577, 579, 581) into even & odd lengths 576, 577, 578, 579, 580, 581, 582
    # using GPU all-position insert/delete + Run-Shift + Guided Local Search!
    print("\n=== GPU Relaxation & Escape into L=576..582 (Targeting F > 7.0 at L=578!) ===", flush=True)
    full_pools: dict[int, list[tuple[int, np.ndarray]]] = {}
    for L in range(575, 583):
        items: list[tuple[int, np.ndarray]] = []
        if L in pools:
            items.extend(pools[L][:6])
        if L in skew_pools:
            for e, h in skew_pools[L][:12]:
                items.append((e, expand_skew(h).astype(np.float32)))
        full_pools[L] = items

    for target_L in (576, 577, 578, 579, 580, 581, 582):
        t_t = time.perf_counter()
        cands_S: list[np.ndarray] = [a for _, a in full_pools.get(target_L, [])]
        cands_E: list[int] = [e for e, _ in full_pools.get(target_L, [])]

        for dL in (-1, 1, -2, 2):
            src_L = target_L + dL
            if src_L in full_pools and full_pools[src_L]:
                srcs = [a for _, a in full_pools[src_L][:8]]
                cS, cE = gpu_all_insert_delete(srcs, target_L, device, keep_top=64)
                for j in range(len(cE)):
                    cands_S.append(cS[j])
                    cands_E.append(int(cE[j]))

        # Deduplicate top 16
        ord_i = np.argsort(cands_E)
        seen: set[bytes] = set()
        top_S, top_E = [], []
        for ii in ord_i:
            ck = canonical_key(cands_S[ii])
            if ck in seen:
                continue
            seen.add(ck)
            top_S.append(cands_S[ii])
            top_E.append(cands_E[ii])
            if len(top_S) >= 16:
                break

        # Run-Shift on top 4 + GLS on top 8!
        for j in range(min(4, len(top_S))):
            rS, rE = gpu_run_shift_escape(top_S[j], device, top_k=64)
            for k in range(min(8, len(rE))):
                top_S.append(rS[k])
                top_E.append(int(rE[k]))

        gS, gE = gpu_gls_escape(top_S[:8], device, batch_size=128, gls_rounds=10, steps_per_round=70, seed=9000 + target_L)
        for k in range(min(12, len(gE))):
            top_S.append(gS[k])
            top_E.append(int(gE[k]))

        ord_f = np.argsort(top_E)
        best_e = top_E[ord_f[0]]
        best_a = top_S[ord_f[0]]
        best_f = (target_L * target_L) / (2.0 * best_e)

        # Save back into full_pools for next length
        seen2: set[bytes] = set()
        fp = []
        for ii in ord_f:
            ck = canonical_key(top_S[ii])
            if ck in seen2:
                continue
            seen2.add(ck)
            fp.append((top_E[ii], top_S[ii]))
            if len(fp) >= 12:
                break
        full_pools[target_L] = fp

        wb = world_best[target_L]
        tag = ""
        if best_e < wb["energy"]:
            save_new_record(records_path, results_dir, target_L, best_a, best_e, wb, "skew_frontier_578_gpu_relax")
            tag = f" *** NEW WORLD RECORD (beats {wb['energy']} / {wb['merit_factor']:.5f}) ***"
        print(
            f"  L={target_L}: best E={best_e:5d} F={best_f:.6f} (world {wb['energy']} / {wb['merit_factor']:.5f}) "
            f"[{time.perf_counter()-t_t:.1f}s]{tag}",
            flush=True,
        )

    print(f"\nSkew Frontier Attack complete in {time.perf_counter()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
