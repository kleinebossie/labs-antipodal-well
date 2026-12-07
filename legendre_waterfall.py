#!/usr/bin/env python3
"""
Legendre Waterfall Discovery Engine (GPU).

Discovered during PMBC runs: changing the zero-residue sign s0 = -1 (or modifying
1 periodic residue of a Legendre sequence before wrapping/appending to length L)
breaks the rigid algebraic lock of the classical Borwein-Choi-Jedwab appended
Legendre construction and triggers deep 1-bit steepest-descent waterfalls
(e.g., -304 to -520 energy drops right inside the open 537..566 gap!).

For every target length L in [min_L, max_L]:
  1. Sweeps all primes p in [0.84*L, 1.03*L], both s0 in {+1, -1}, and all shifts r in [0, p-1].
  2. Takes the top K_plus (s0=+1) and top K_minus (s0=-1) candidates by raw energy.
  3. Also tests single-residue periodic modifications on the best prime templates.
  4. Runs exact GPU 1-bit steepest descent on ALL candidates in parallel.
  5. Saves all new verified world records to results/world_records_beaten.json and
     exports top polished basins per length to results/waterfall_seeds.json for PMBC.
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

from gpu_engine import exact_energy_and_C
from pmbc_engine import (
    canonical_key,
    eval_batch_energies,
    gpu_steepest_descent_1flip,
    load_exact_world_records,
    pm1_to_sign_str,
    save_new_record,
)


def sieve_primes(limit: int) -> list[int]:
    is_p = [True] * (limit + 1)
    is_p[0] = is_p[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if is_p[i]:
            for j in range(i * i, limit + 1, i):
                is_p[j] = False
    return [i for i, ok in enumerate(is_p) if ok]


def make_legendre(p: int, s0: int) -> np.ndarray:
    arr = np.empty(p, dtype=np.float32)
    arr[0] = float(s0)
    exp = (p - 1) // 2
    for i in range(1, p):
        arr[i] = 1.0 if pow(i, exp, p) == 1 else -1.0
    return arr


@torch.no_grad()
def sweep_length_waterfall(
    L: int,
    primes_data: list[tuple[int, int, np.ndarray]],
    device: torch.device,
    top_per_sign: int = 128,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Generate all shifted/appended Legendre candidates for length L, score raw energy on GPU,
    keep top_per_sign for s0=+1 and top_per_sign for s0=-1, and run GPU 1-bit steepest descent!
    """
    best_by_sign: dict[int, list[tuple[int, np.ndarray, str]]] = {1: [], -1: []}

    for p, s0, base in primes_data:
        if p < int(0.84 * L) or p > int(1.03 * L):
            continue
        # Build all p shifts (p, L) in numpy
        idx = (np.arange(p, dtype=np.int32)[:, None] + np.arange(L, dtype=np.int32)[None, :]) % p
        all_shifts = base[idx]  # (p, L) float32
        Es = eval_batch_energies(all_shifts, device, chunk=2048)

        # Keep top 24 shifts from this (p, s0)
        k_keep = min(24, p)
        top_idx = np.argpartition(Es, k_keep - 1)[:k_keep]
        for r in top_idx:
            best_by_sign[s0].append((int(Es[r]), all_shifts[r].copy(), f"leg(p={p},s0={s0:+d},r={int(r)})"))

    # Select top_per_sign from each sign, then polish ALL together with GPU 1-bit steepest descent!
    chosen_arrs: list[np.ndarray] = []
    chosen_tags: list[str] = []
    for s0 in (1, -1):
        items = best_by_sign[s0]
        items.sort(key=lambda x: x[0])
        for _, arr, tag in items[:top_per_sign]:
            chosen_arrs.append(arr)
            chosen_tags.append(tag)

    # Also test periodic single-residue flips on the top 2 raw templates (flips bit at u and u+p)!
    all_raw = best_by_sign[1][:2] + best_by_sign[-1][:2]
    for _, arr, tag in all_raw:
        # Parse p from tag
        p_val = int(tag.split("p=")[1].split(",")[0])
        overlap = L - p_val
        if overlap > 0:
            # Flipping a residue u that wraps around (0 <= u < overlap) flips BOTH arr[u] and arr[u + p_val]!
            for u in range(overlap):
                c = arr.copy()
                c[u] = -c[u]
                c[u + p_val] = -c[u + p_val]
                chosen_arrs.append(c)
                chosen_tags.append(f"{tag}+wrapflip({u})")

    batch_np = np.array(chosen_arrs, dtype=np.float32)
    pol_S, pol_E = gpu_steepest_descent_1flip(batch_np, device, max_steps=300)

    # Deduplicate and sort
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
    parser = argparse.ArgumentParser(description="Legendre Waterfall GPU Discovery Engine")
    parser.add_argument("--min-L", type=int, default=525)
    parser.add_argument("--max-L", type=int, default=610)
    parser.add_argument("--top-per-sign", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    records_path = results_dir / "world_records_beaten.json"
    seeds_path = results_dir / "waterfall_seeds.json"

    world_best, _ = load_exact_world_records(root, device)

    primes = [p for p in sieve_primes(int(args.max_L * 1.05) + 10) if p >= int(args.min_L * 0.82)]
    primes_data: list[tuple[int, int, np.ndarray]] = []
    for p in primes:
        for s0 in (1, -1):
            primes_data.append((p, s0, make_legendre(p, s0)))

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"Legendre Waterfall Sweep on {dev_name}: "
        f"L={args.min_L}..{args.max_L}, {len(primes)} primes, top={args.top_per_sign}/sign + wrap-flips",
        flush=True,
    )

    t0 = time.perf_counter()
    waterfall_seeds: dict[str, list[dict[str, Any]]] = (
        json.loads(seeds_path.read_text(encoding="utf-8")) if seeds_path.exists() else {}
    )
    hits = 0

    for L in range(args.min_L, args.max_L + 1):
        pS, pE, tags = sweep_length_waterfall(L, primes_data, device, top_per_sign=args.top_per_sign)
        waterfall_seeds[str(L)] = [
            {
                "energy": int(pE[i]),
                "merit_factor": round((L * L) / (2.0 * int(pE[i])), 6),
                "tag": tags[i],
                "sequence": pm1_to_sign_str(pS[i]),
            }
            for i in range(min(12, len(pE)))
        ]

        best_E = int(pE[0])
        best_F = (L * L) / (2.0 * best_E)
        wb = world_best.get(L)
        wb_E = wb["energy"] if wb else 10**18
        wb_F = wb["merit_factor"] if wb else 0.0

        if wb is not None and best_E < wb_E:
            hits += 1
            save_new_record(records_path, results_dir, L, pS[0], best_E, wb, f"legendre_waterfall:{tags[0]}")
            print(
                f"  L={L:3d}: E={best_E:5d} F={best_F:.6f} (beats {wb_E:5d} / {wb_F:.5f}, "
                f"+{best_F - wb_F:.5f}) [{tags[0]}] *** NEW WORLD RECORD ***",
                flush=True,
            )
        else:
            if 537 <= L <= 566 or L >= 587:
                print(
                    f"  L={L:3d}: E={best_E:5d} F={best_F:.6f} (world {wb_E:5d} / {wb_F:.5f}) [{tags[0]}]",
                    flush=True,
                )

    seeds_path.write_text(json.dumps(waterfall_seeds, indent=2), encoding="utf-8")
    print(f"\nWaterfall sweep finished in {time.perf_counter()-t0:.1f}s. Beat world records at {hits} lengths!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
