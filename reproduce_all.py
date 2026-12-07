#!/usr/bin/env python3
"""
One-Command Verification & Reproduction Runner for the LABS Research Package.

Modes:
  --mode verify (default, ~50s, STRICTLY READ-ONLY / NON-MUTATING):
      1. Pure-Python exact integer certification of ALL certified records in
         results/world_records_beaten.json + independent re-verification of all
         beaten reference sequence bitstrings + byte-for-byte check against
         results/NEW_RECORDS.tsv (`certify_all_records.py --check`).
      2. Standalone zero-dependency pure-Python verification of results/NEW_RECORDS.tsv.
      3. Numerical verification of Theorems 1-2, Proposition 1 (6-prime disjoint residual
         check + mesoscopic edge jumps), Unified Empirical Law 1 (Legendre + Modified Jacobi),
         and pure-int64 direct-sum waterfall cross-check up to L = 211,575 (`verify_theorem.py`).
      4. Smoke-tests figure generation into a temporary directory (never mutating tracked PNGs).

  --mode full (~20 min on single CUDA GPU; pass --clean to archive prior checkpoints first):
      Re-runs the complete discovery pipeline from scratch (Legendre waterfalls for 525..1100,
      PMBC continuation, extended 1101..2000 sweep, Modified Jacobi p == q (mod 4) waterfall
      sweep & theory benchmark, baseline audit, uniform scaling & spatial barrier profile up to
      L = 211,575), exports results/NEW_RECORDS.tsv and regenerates all three figures in results/,
      then runs the read-only verification checks.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time


def run_step(label: str, cmd: list[str], cwd: pathlib.Path) -> None:
    print(f"\n{'='*72}\n[STEP] {label}\n  cmd: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd))
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {label}")
    print(f"[OK] {label} finished in {time.perf_counter()-t0:.1f}s.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="One-command LABS verification & reproduction runner")
    parser.add_argument("--mode", choices=["verify", "full"], default="verify")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="In --mode full, archive prior checkpoints, loose new_record JSONs, and generated baselines before regenerating",
    )
    args = parser.parse_args()

    py = sys.executable
    lab_dir = pathlib.Path(__file__).resolve().parent
    t_all = time.perf_counter()

    if args.mode == "full":
        if args.clean:
            res_dir = lab_dir / "results"
            ref_dir = lab_dir / "reference_data"
            backup_dir = res_dir / f"backup_{time.strftime('%Y%m%d_%H%M%S')}"
            moved = 0
            for fname in (
                "world_records_beaten.json",
                "pmbc_checkpoint.json",
                "waterfall_seeds.json",
                "waterfall_scaling_law.json",
                "midpoint_mechanism.json",
                "modified_jacobi_analysis.json",
            ):
                fp = res_dir / fname
                if fp.exists():
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(fp), str(backup_dir / fname))
                    moved += 1
                    print(f"[CLEAN] Backed up {fp.name} -> {backup_dir / fname}", flush=True)
            for fp in sorted(res_dir.glob("new_record_L*_E*.json")):
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(fp), str(backup_dir / fp.name))
                moved += 1
            for gen_name in ("legendre_baseline_both_signs_528_1100.tsv", "legendre_baseline_1101_2000.tsv"):
                gen_base = ref_dir / gen_name
                if gen_base.exists():
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(gen_base), str(backup_dir / gen_base.name))
                    moved += 1
                    print(f"[CLEAN] Backed up {gen_base.name} -> {backup_dir / gen_base.name}", flush=True)
            if moved == 0:
                print("[CLEAN] No prior checkpoints found to back up.", flush=True)

        run_step("0. Exhaustive +-1 Classical BCJ Legendre Baseline (L=528..1100)", [py, "build_bcj_baseline_528_1100.py"], lab_dir)
        run_step("1. Legendre Waterfall Sweep (L=525..1100)", [py, "legendre_waterfall.py", "--min-L", "525", "--max-L", "1100", "--top-per-sign", "160"], lab_dir)
        run_step("2. PMBC Continuation (L=525..599, with Run-Shift)", [py, "pmbc_engine.py", "--min-L", "525", "--max-L", "599", "--passes", "4", "--beam", "12", "--run-shift-top", "3"], lab_dir)
        run_step("3. PMBC Continuation (L=600..1100)", [py, "pmbc_engine.py", "--min-L", "600", "--max-L", "1100", "--passes", "2", "--beam", "6", "--run-shift-top", "0"], lab_dir)
        run_step("4. Extended Frontier Sweep (L=1101..2000)", [py, "extend_frontier_1101_2000.py", "--min-L", "1101", "--max-L", "2000", "--beam", "5"], lab_dir)
        run_step("5. Modified Jacobi (p == q mod 4) Waterfall & Theory Benchmark", [py, "modified_jacobi_waterfall.py"], lab_dir)
        run_step("6. Exhaustive Baseline Audit (L=528..2000)", [py, "audit_baselines.py"], lab_dir)
        run_step("7. Uniform Antipodal Barrier Profile & Scaling Law to L=211,575", [py, "derive_midpoint_mechanism.py"], lab_dir)
        run_step("8. Sync JSON Metadata & Export Certified TSV (results/NEW_RECORDS.tsv)", [py, "certify_all_records.py", "--sync-json"], lab_dir)
        run_step("9. Regenerate Publication Figures (results/*.png)", [py, "plot_results.py"], lab_dir)
        # Clean up loose per-length scratch JSONs written by PMBC (all certified records live in world_records_beaten.json & NEW_RECORDS.tsv)
        for scratch_fp in (lab_dir / "results").glob("new_record_L*_E*.json"):
            scratch_fp.unlink()

    run_step("A. Independent Pure-Integer Certification Check (Read-Only)", [py, "certify_all_records.py", "--check"], lab_dir)
    run_step("B. Standalone Zero-Dependency TSV Verification (NEW_RECORDS.tsv)", [py, "verify_tsv.py"], lab_dir)
    run_step("C. Exact Numerical Verification of Theorems, Proposition 1 & Modified Jacobi", [py, "verify_theorem.py"], lab_dir)
    with tempfile.TemporaryDirectory(prefix="labs_fig_verify_") as tmp_dir:
        run_step("D. Smoke-Test Figure Generation (Non-Mutating Temp Dir)", [py, "plot_results.py", "--out-dir", tmp_dir], lab_dir)

    print(f"\nALL STEPS PASSED in {time.perf_counter()-t_all:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
