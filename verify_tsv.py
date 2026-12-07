#!/usr/bin/env python3
"""
Standalone Zero-Dependency Pure-Python Verifier for results/NEW_RECORDS.tsv.

Uses ONLY the Python standard library (zero NumPy, zero PyTorch, zero FFT, zero JSON).
Reads the publication-ready TSV file directly and independently verifies for EVERY row:
  1. Bitstring contains strictly '0' and '1' and has length exactly L.
  2. Recomputes exact integer autocorrelations C_k = sum_{i=0}^{L-1-k} s_i * s_{i+k}
     and exact sidelobe energy E = sum_{k=1}^{L-1} C_k^2, matching declared E identically.
  3. Recomputes exact rational merit factor F = L^2 / (2*E) via fractions.Fraction,
     matching declared F to 6 decimal places.
  4. Verifies strict record improvement: E < previous_best_E, drop_E == -(previous_best_E - E),
     and consistent gain_F.

Usage:
    python verify_tsv.py [path/to/NEW_RECORDS.tsv]
"""
from __future__ import annotations

import fractions
import operator
import pathlib
import sys
import time


def exact_energy_01(bits: str) -> int:
    seq = [1 if ch == "1" else -1 for ch in bits]
    n = len(seq)
    mul = operator.mul
    total = 0
    for k in range(1, n):
        ck = sum(map(mul, seq, seq[k:]))
        total += ck * ck
    return total


def main() -> int:
    if len(sys.argv) >= 2:
        tsv_path = pathlib.Path(sys.argv[1])
    else:
        tsv_path = pathlib.Path(__file__).resolve().parent / "results" / "NEW_RECORDS.tsv"

    if not tsv_path.exists():
        print(f"ERROR: file not found: {tsv_path}")
        return 2

    t0 = time.perf_counter()
    passed = 0
    failed = 0
    seen_L: set[int] = set()

    for lineno, raw_line in enumerate(tsv_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 10:
            print(f"FAIL line {lineno}: expected 10 tab-separated columns, got {len(parts)}")
            failed += 1
            continue

        try:
            L = int(parts[0])
            E_decl = int(parts[1])
            F_decl = float(parts[2])
            prev_E = int(parts[3])
            prev_F = float(parts[4])
            gain_F_decl = float(parts[5])
            drop_E_decl = int(parts[6])
        except ValueError as exc:
            print(f"FAIL line {lineno}: malformed numeric field ({exc})")
            failed += 1
            continue

        bits = parts[9].strip()

        if L in seen_L:
            print(f"FAIL line {lineno}: duplicate length L={L}")
            failed += 1
            continue
        seen_L.add(L)

        if len(bits) != L or not (set(bits) <= {"0", "1"}):
            print(f"FAIL L={L}: invalid bitstring (len={len(bits)})")
            failed += 1
            continue

        E_exact = exact_energy_01(bits)
        if E_exact <= 0 or E_exact != E_decl:
            print(f"FAIL L={L}: exact E={E_exact} != declared E={E_decl}")
            failed += 1
            continue

        F_exact = float(fractions.Fraction(L * L, 2 * E_exact))
        if abs(F_exact - F_decl) > 1e-6:
            print(f"FAIL L={L}: exact F={F_exact:.6f} != declared F={F_decl:.6f}")
            failed += 1
            continue

        if E_exact >= prev_E:
            print(f"FAIL L={L}: E={E_exact} does not beat prev_E={prev_E}")
            failed += 1
            continue

        if drop_E_decl != -(prev_E - E_exact):
            print(f"FAIL L={L}: drop_E={drop_E_decl} != -{prev_E - E_exact}")
            failed += 1
            continue

        if abs((F_exact - prev_F) - gain_F_decl) > 2e-6:
            print(f"FAIL L={L}: gain_F={gain_F_decl:.6f} != {F_exact - prev_F:.6f}")
            failed += 1
            continue

        passed += 1

    dt = time.perf_counter() - t0
    print(f"STANDALONE TSV VERIFICATION ({tsv_path.name}): {passed} PASSED, {failed} FAILED in {dt:.1f}s")
    return 0 if (failed == 0 and passed > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
