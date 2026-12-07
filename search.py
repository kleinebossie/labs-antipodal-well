#!/usr/bin/env python3
"""
Starter search scaffold for Low Autocorrelation Binary Sequences (LABS).

Implements fast O(L) incremental autocorrelation updates for single-bit flips
with Tabu Search and optional shifted-Legendre initialization. Designed as a
clean foundation to extend with Numba/PyTorch GPU parallel tempering, memetic
search, or continuation heuristics.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np


def compute_autocorr(seq: np.ndarray) -> np.ndarray:
    """Return C[1..L-1] where C[k] = sum_{i=0}^{L-1-k} seq[i] * seq[i+k]."""
    n = len(seq)
    c = np.zeros(n, dtype=np.int64)
    for k in range(1, n):
        c[k] = int(np.dot(seq[: n - k], seq[k:]))
    return c


def flip_delta_energy(seq: np.ndarray, c: np.ndarray, idx: int) -> int:
    """Exact energy change from flipping seq[idx] -> -seq[idx] in O(L) time."""
    n = len(seq)
    s_i = int(seq[idx])
    delta = 0
    for k in range(1, n):
        dc = 0
        if idx - k >= 0:
            dc -= 2 * int(seq[idx - k]) * s_i
        if idx + k < n:
            dc -= 2 * s_i * int(seq[idx + k])
        if dc != 0:
            delta += dc * (2 * int(c[k]) + dc)
    return delta


def apply_flip(seq: np.ndarray, c: np.ndarray, idx: int) -> None:
    """Flip seq[idx] and update C[1..L-1] in place in O(L) time."""
    n = len(seq)
    s_i = int(seq[idx])
    for k in range(1, n):
        if idx - k >= 0:
            c[k] -= 2 * int(seq[idx - k]) * s_i
        if idx + k < n:
            c[k] -= 2 * s_i * int(seq[idx + k])
    seq[idx] = -s_i


def init_sequence(length: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "legendre":
        # Works best when length is prime; falls back to quadratic residues mod length
        base = np.ones(length, dtype=np.int64)
        for i in range(1, length):
            base[i] = 1 if pow(i, (length - 1) // 2, length) == 1 else -1
        shift = int(round(0.2211 * length))
        return np.roll(base, -shift)
    return rng.choice(np.array([-1, 1], dtype=np.int64), size=length)


def tabu_search(
    length: int,
    steps: int,
    init_mode: str,
    seed: int,
    tabu_min: int | None = None,
    tabu_max: int | None = None,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    seq = init_sequence(length, init_mode, rng)
    c = compute_autocorr(seq)
    energy = int(np.dot(c[1:], c[1:]))

    best_seq = seq.copy()
    best_energy = energy

    t_min = tabu_min if tabu_min is not None else max(3, length // 10)
    t_max = tabu_max if tabu_max is not None else max(t_min + 2, length // 5)
    tabu_until = np.zeros(length, dtype=np.int64)

    for step in range(1, steps + 1):
        best_move = -1
        best_delta = 10**18
        for idx in range(length):
            d = flip_delta_energy(seq, c, idx)
            is_tabu = tabu_until[idx] > step
            if is_tabu and (energy + d >= best_energy):
                continue
            if d < best_delta:
                best_delta = d
                best_move = idx

        if best_move == -1:
            break

        apply_flip(seq, c, best_move)
        energy += best_delta
        tabu_until[best_move] = step + int(rng.integers(t_min, t_max + 1))

        if energy < best_energy:
            best_energy = energy
            best_seq = seq.copy()

    return best_seq, best_energy


def main() -> int:
    parser = argparse.ArgumentParser(description="Starter LABS Tabu Search scaffold")
    parser.add_argument("--length", type=int, default=541, help="Sequence length L")
    parser.add_argument("--steps", type=int, default=500, help="Tabu search steps per restart")
    parser.add_argument("--restarts", type=int, default=1, help="Number of restarts")
    parser.add_argument("--init", choices=["random", "legendre"], default="legendre")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    overall_best_seq = None
    overall_best_e = 10**18

    for r in range(args.restarts):
        seq, e = tabu_search(args.length, args.steps, args.init, args.seed + r)
        f = (args.length * args.length) / (2.0 * e) if e > 0 else float("inf")
        print(f"[restart {r + 1}/{args.restarts}] L={args.length} E={e} F={f:.6f}")
        if e < overall_best_e:
            overall_best_e = e
            overall_best_seq = seq

    assert overall_best_seq is not None
    elapsed = time.perf_counter() - t0
    best_f = (args.length * args.length) / (2.0 * overall_best_e)
    out_dir = pathlib.Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tabu_L{args.length}_E{overall_best_e}.json"
    out_path.write_text(
        json.dumps(
            {
                "name": f"Tabu search L={args.length} ({args.steps} steps x {args.restarts})",
                "length": args.length,
                "energy": overall_best_e,
                "sequence": "".join("+" if x > 0 else "-" for x in overall_best_seq.tolist()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done in {elapsed:.2f}s. Best: E={overall_best_e}, F={best_f:.6f} -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
