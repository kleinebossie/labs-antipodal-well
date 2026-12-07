#!/usr/bin/env python3
"""
Sweep exact Appended Shifted Legendre sequences (Borwein-Choi-Jedwab 2004)
across the entire Dec 2026 open gap L in [537, 566] (and optionally any custom range).

For each target length L, tests all primes p in [L - 80, L + 20], both s_0 in {+1, -1},
and all cyclic shifts r in [0, p-1], using Numba JIT + FFT-exact integer verification.

Saves the best algebraic baseline per length to results/state.json and exports
individual JSON files for the top starter lengths.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
from numba import njit, prange


def sieve_primes(limit: int) -> list[int]:
    is_p = [True] * (limit + 1)
    is_p[0] = is_p[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if is_p[i]:
            for j in range(i * i, limit + 1, i):
                is_p[j] = False
    return [i for i, ok in enumerate(is_p) if ok]


def make_legendre(p: int, s0: int) -> np.ndarray:
    seq = np.empty(p, dtype=np.int64)
    seq[0] = s0
    exp = (p - 1) // 2
    for i in range(1, p):
        seq[i] = 1 if pow(i, exp, p) == 1 else -1
    return seq


@njit(cache=True)
def energy_exact(seq: np.ndarray) -> int:
    n = seq.shape[0]
    total = 0
    for k in range(1, n):
        ck = 0
        for i in range(n - k):
            ck += seq[i] * seq[i + k]
        total += ck * ck
    return total


@njit(parallel=True, cache=True)
def best_shift_for_prime_and_L(base: np.ndarray, target_L: int) -> tuple[int, int]:
    """Return (best_energy, best_shift) over all cyclic shifts r in [0, p-1]."""
    p = base.shape[0]
    energies = np.empty(p, dtype=np.int64)
    for r in prange(p):
        seq = np.empty(target_L, dtype=np.int64)
        for i in range(target_L):
            seq[i] = base[(i + r) % p]
        energies[r] = energy_exact(seq)
    best_e = energies[0]
    best_r = 0
    for r in range(1, p):
        if energies[r] < best_e:
            best_e = energies[r]
            best_r = r
    return best_e, best_r


def load_or_init_state(state_path: pathlib.Path) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {
        "problem": "LABS (Low Autocorrelation Binary Sequences)",
        "target_range": [537, 566],
        "updated_utc": "",
        "best_by_length": {},
        "history": [],
    }


def main() -> int:
    t0 = time.perf_counter()
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    state_path = results_dir / "state.json"
    state = load_or_init_state(state_path)

    min_L, max_L = 537, 566
    # Appended Legendre peaks around L / p ~= 1.057 (so p ~= 508..536 for L=537..566).
    # We sweep a wide prime window [460, 577] to be thorough.
    primes = [p for p in sieve_primes(580) if p >= 460]
    bases: list[tuple[int, int, np.ndarray]] = []
    for p in primes:
        for s0 in (1, -1):
            bases.append((p, s0, make_legendre(p, s0)))

    print(f"Sweeping {len(bases)} Legendre bases across L={min_L}..{max_L} (compiling Numba JIT first)...")

    # Warmup JIT
    _ = best_shift_for_prime_and_L(bases[0][2], min_L)

    for L in range(min_L, max_L + 1):
        best_e = 10**18
        best_meta: dict[str, Any] = {}
        best_seq_arr = None

        for p, s0, base in bases:
            # Check primes within [0.85*L, 1.02*L] — optimal is ~0.946*L
            if p < int(0.85 * L) or p > int(1.02 * L):
                continue
            e, r = best_shift_for_prime_and_L(base, L)
            if e < best_e:
                best_e = int(e)
                best_meta = {"prime": p, "s0": s0, "shift": int(r), "ratio_L_over_p": round(L / p, 5)}
                best_seq_arr = np.array([base[(i + r) % p] for i in range(L)], dtype=np.int64)

        assert best_seq_arr is not None
        f_val = (L * L) / (2.0 * best_e)
        seq_str = "".join("+" if x > 0 else "-" for x in best_seq_arr.tolist())
        key = str(L)
        prev = state["best_by_length"].get(key)
        if prev is None or best_e < int(prev["energy"]):
            state["best_by_length"][key] = {
                "length": L,
                "energy": best_e,
                "merit_factor": round(f_val, 6),
                "method": f"appended_legendre(p={best_meta['prime']}, s0={best_meta['s0']}, r={best_meta['shift']})",
                "skew_symmetric": False,
                "sequence": seq_str,
                "algebraic_floor_energy": best_e,
                "algebraic_floor_merit": round(f_val, 6),
            }
        else:
            state["best_by_length"][key]["algebraic_floor_energy"] = best_e
            state["best_by_length"][key]["algebraic_floor_merit"] = round(f_val, 6)

        print(
            f"L={L}: best appended Legendre E={best_e:5d}  F={f_val:.6f}  "
            f"(p={best_meta['prime']}, s0={best_meta['s0']:+d}, r={best_meta['shift']})"
        )

    state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["history"].append(
        {
            "timestamp_utc": state["updated_utc"],
            "event": "algebraic_legendre_sweep",
            "range": [min_L, max_L],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Also save L=541 algebraic starter JSON for easy verification
    rec541 = state["best_by_length"]["541"]
    p541 = results_dir / f"appended_legendre_L541_E{rec541['energy']}.json"
    p541.write_text(
        json.dumps(
            {
                "name": rec541["method"],
                "length": 541,
                "energy": rec541["energy"],
                "sequence": rec541["sequence"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_f_all = max(v["merit_factor"] for v in state["best_by_length"].values())
    min_f_all = min(v["merit_factor"] for v in state["best_by_length"].values())
    print(
        f"\nSweep complete in {time.perf_counter() - t0:.2f}s. "
        f"Algebraic floor across L={min_L}..{max_L}: F in [{min_f_all:.4f}, {best_f_all:.4f}]."
    )
    print(f"State saved to {state_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
