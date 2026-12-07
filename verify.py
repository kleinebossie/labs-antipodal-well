#!/usr/bin/env python3
"""
100% Exact Integer / Rational Verifier for Low Autocorrelation Binary Sequences (LABS).

Checks with zero floating-point ambiguity:
  1. Sequence is non-empty and every entry is strictly in {-1, +1}
     (accepts list of ints [-1, 1, ...] or string of '+'/'-' characters).
  2. Computes exact aperiodic autocorrelations:
         C_k = sum_{i=0}^{L-1-k} s_i * s_{i+k},   k = 1 .. L-1
  3. Computes exact sidelobe energy E(S) = sum_{k=1}^{L-1} C_k^2,
     exact Peak Sidelobe Level PSL = max_{k>=1} |C_k|,
     and exact rational Merit Factor F(S) = L^2 / (2 * E(S)).
  4. Checks skew-symmetry (for odd L) and compares against verified OEIS A102780
     proven optima and Dec 2026 open-gap thresholds.
"""
from __future__ import annotations

import fractions
import json
import operator
import pathlib
import sys
from typing import Any

# Proven global minimum energies from OEIS A102780 (exact exhaustive results)
OEIS_A102780_OPTIMA: dict[int, int] = {
    1: 0,
    2: 1,
    3: 1,
    4: 2,
    5: 2,
    6: 7,
    7: 3,
    8: 8,
    9: 12,
    10: 13,
    11: 5,
    12: 10,
    13: 6,
    14: 19,
    15: 15,
    16: 24,
    17: 32,
    18: 25,
    19: 29,
    20: 26,
    66: 257,
}

# Classical asymptotic shifted-Legendre merit factor reference
LEGENDRE_REF_F = 6.34206
OPEN_GAP_MIN_L = 537
OPEN_GAP_MAX_L = 566
OPEN_GAP_TARGET_F = 7.0


def parse_sequence(raw: Any) -> list[int]:
    if isinstance(raw, str):
        cleaned = raw.strip().replace(" ", "").replace("\n", "").replace("\r", "")
        if not cleaned:
            raise ValueError("sequence string is empty")
        seq: list[int] = []
        for idx, ch in enumerate(cleaned):
            if ch == "+":
                seq.append(1)
            elif ch == "-":
                seq.append(-1)
            else:
                raise ValueError(f"invalid character {ch!r} at index {idx}; expected '+' or '-'")
        return seq

    if isinstance(raw, list):
        if len(raw) == 0:
            raise ValueError("sequence list is empty")
        seq = []
        for idx, val in enumerate(raw):
            if isinstance(val, bool) or val not in (-1, 1):
                raise ValueError(f"entry {idx} is {val!r}; expected -1 or +1")
            seq.append(int(val))
        return seq

    raise ValueError("sequence must be a list of {-1, +1} or a string of '+'/'-'")


def is_skew_symmetric(seq: list[int]) -> bool:
    n = len(seq)
    if n % 2 == 0:
        return False
    mid = n // 2
    for j in range(1, mid + 1):
        expected = seq[mid - j] if (j % 2 == 0) else -seq[mid - j]
        if seq[mid + j] != expected:
            return False
    return True


def verify_labs_sequence(payload: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    try:
        if "sequence" not in payload:
            raise ValueError("missing 'sequence' key")
        seq = parse_sequence(payload["sequence"])
        n = len(seq)
        if "length" in payload and int(payload["length"]) != n:
            raise ValueError(f"declared length {payload['length']} does not match sequence length {n}")
    except (TypeError, ValueError) as exc:
        return False, {"verified": False, "error": f"malformed payload: {exc}"}

    mul = operator.mul
    autocorr: list[int] = [sum(map(mul, seq, seq[k:])) for k in range(1, n)]

    energy = sum(c * c for c in autocorr)
    psl = max((abs(c) for c in autocorr), default=0)

    if energy == 0:
        merit_frac_str = "inf"
        merit_float = float("inf")
    else:
        merit_frac = fractions.Fraction(n * n, 2 * energy)
        merit_frac_str = f"{merit_frac.numerator}/{merit_frac.denominator}"
        merit_float = float(merit_frac)

    claimed_energy = payload.get("energy")
    if claimed_energy is not None and int(claimed_energy) != energy:
        return False, {
            "verified": False,
            "length": n,
            "energy": energy,
            "claimed_energy": int(claimed_energy),
            "error": f"energy mismatch: computed {energy}, payload claimed {claimed_energy}",
        }

    known_opt = OEIS_A102780_OPTIMA.get(n)
    if known_opt is not None:
        if energy < known_opt:
            status = "contradicts_known_optimum_check_table"
        elif energy == known_opt:
            status = "matches_proven_optimum"
        else:
            status = "suboptimal_baseline"
    elif OPEN_GAP_MIN_L <= n <= OPEN_GAP_MAX_L or n >= 578:
        if merit_float > OPEN_GAP_TARGET_F:
            status = "breaks_F_gt_7_frontier"
        elif merit_float > LEGENDRE_REF_F:
            status = "beats_legendre_baseline"
        else:
            status = "valid_baseline"
    else:
        status = "valid_sequence"

    report = {
        "verified": True,
        "length": n,
        "energy": energy,
        "peak_sidelobe_level": psl,
        "merit_factor_exact": merit_frac_str,
        "merit_factor": round(merit_float, 6) if merit_float != float("inf") else "inf",
        "skew_symmetric": is_skew_symmetric(seq),
        "oeis_a102780_optimum": known_opt,
        "benchmark_status": status,
    }
    return True, report


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python verify.py <sequence.json>")
        return 2
    try:
        payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"verified": False, "error": f"cannot read file: {exc}"}))
        return 1
    if not isinstance(payload, dict):
        print(json.dumps({"verified": False, "error": "payload must be a JSON object"}))
        return 1
    ok, report = verify_labs_sequence(payload)
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
