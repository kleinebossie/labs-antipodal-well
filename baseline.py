#!/usr/bin/env python3
"""
Generate exact starter baselines for Low Autocorrelation Binary Sequences (LABS)
using ONLY the Python standard library (zero third-party dependencies):
  1. Barker sequence at L=13 (E=6, F=169/12 ~= 14.0833, proven optimal in OEIS A102780).
  2. Best cyclically shifted (unappended) Legendre sequence at prime L=541 (right inside
     the open gap L in [537, 566], achieving E=25982, F=5.6324; unappended shifted Legendre
     sequences approach F -> 6.0 asymptotically, whereas appended Legendre approaches 6.3421).
"""
from __future__ import annotations

import json
import pathlib
import sys


def compute_energy_exact(seq: list[int]) -> int:
    """Exact integer aperiodic autocorrelation energy via pure-Python integer arithmetic."""
    n = len(seq)
    total = 0
    for k in range(1, n):
        ck = sum(seq[i] * seq[i + k] for i in range(n - k))
        total += ck * ck
    return total


def legendre_sequence(p: int) -> list[int]:
    """Legendre symbol sequence of prime length p with s_0 = +1."""
    seq = [1] * p
    exp = (p - 1) // 2
    for i in range(1, p):
        seq[i] = 1 if pow(i, exp, p) == 1 else -1
    return seq


def seq_to_str(seq: list[int]) -> str:
    return "".join("+" if x > 0 else "-" for x in seq)


def main() -> int:
    out_dir = pathlib.Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Barker L=13 (proven optimal, OEIS A102780: E=6)
    barker = [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]
    e_barker = compute_energy_exact(barker)
    f_barker = (13 * 13) / (2.0 * e_barker)
    p1 = out_dir / "barker_L13_E6.json"
    p1.write_text(
        json.dumps(
            {
                "name": "Barker-13 (proven optimal)",
                "length": 13,
                "energy": e_barker,
                "merit_factor": round(f_barker, 6),
                "sequence": seq_to_str(barker),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {p1}: L=13, E={e_barker}, F={f_barker:.6f}")

    # 2. Best cyclically shifted Legendre sequence at prime L=541 (inside open gap 537..566)
    p = 541
    base = legendre_sequence(p)
    best_e = 10**18
    best_r = 0
    best_seq: list[int] = []
    # Optimal shift is near p/4 ~ 135; scan a generous window around p/4
    for r in range(105, 165):
        cand = base[r:] + base[:r]
        e = compute_energy_exact(cand)
        if e < best_e:
            best_e = e
            best_r = r
            best_seq = cand

    f_best = (p * p) / (2.0 * best_e)
    p2 = out_dir / f"legendre_L{p}_E{best_e}.json"
    p2.write_text(
        json.dumps(
            {
                "name": f"Shifted Legendre L={p} (shift r={best_r})",
                "length": p,
                "shift": best_r,
                "energy": best_e,
                "merit_factor": round(f_best, 6),
                "sequence": seq_to_str(best_seq),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {p2}: L={p}, shift={best_r}, E={best_e}, F={f_best:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
