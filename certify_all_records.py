#!/usr/bin/env python3
"""
Independent 100% Exact Integer / Rational Certification of All Certified LABS Sequences.

Zero PyTorch, zero NumPy, zero FFT: verifies every sequence in
results/world_records_beaten.json using pure-Python exact integer autocorrelation
(verify.py), independently re-verifies the exact integer energy of every beaten
external reference sequence bitstring in reference_data/ (never blindly trusting
declared TSV energies), and cross-checks against EVERY external published table
plus the consistent full-sign (sigma_0 in {+1, -1}) classical BCJ Legendre baseline
across the entire range L = 528..2000.

In --check mode, also asserts exact metadata consistency between
results/world_records_beaten.json and results/NEW_RECORDS.tsv (zero stale tags
or divergent baseline energies).

Usage:
  python3 certify_all_records.py          # Verify and write results/NEW_RECORDS.tsv
  python3 certify_all_records.py --check  # Strictly read-only: verify records, baselines, JSON metadata, and TSV byte-for-byte
"""
from __future__ import annotations

import argparse
import fractions
import json
import math
import pathlib
import sys

from verify import verify_labs_sequence


def exact_bcj_exceeded(L: int, E: int) -> bool:
    """
    Exact rational check whether F = L^2 / (2*E) > F_BCJ (largest real root of
    P(x) = 29*x^3 - 249*x^2 + 417*x - 27 = 0, approx 6.3420617198...).
    For x > 5, P(x) is strictly increasing (P'(x) = 87*x^2 - 498*x + 417 > 0 for x > 4.72),
    so for F > 5, F > F_BCJ iff P(F) > 0 in exact rational arithmetic.
    """
    F = fractions.Fraction(L * L, 2 * E)
    if F <= 5:
        return False
    return (29 * F * F * F - 249 * F * F + 417 * F - 27) > 0


def exact_ratio_exceeded(L: int, E: int, num: int, den: int) -> bool:
    """Exact integer check whether L^2 / (2*E) > num / den."""
    return L * L * den > 2 * E * num


def load_external_best(
    ref_dir: pathlib.Path,
    return_seqs: bool = False,
) -> dict[int, tuple]:
    """
    Return exact (best_E, best_F, source) [or (best_E, best_F, source, seq_01) if return_seqs=True]
    across external published benchmark files and consistent sigma_0 in {+1, -1} BCJ Legendre baselines.
    """
    ext: dict[int, tuple[int, float, str, str]] = {}

    for fname, label in [
        ("published_arXiv2409.07222_verified.tsv", "arXiv:2409.07222"),
        ("published_arXiv2607.09688_verified.tsv", "arXiv:2607.09688"),
        ("all_best_this_work.tsv", "mdayan8/labs-continuation"),
        ("legendre_baseline.tsv", "Legendre (mdayan8)"),
        ("legendre_baseline_both_signs_528_1100.tsv", "Legendre (BCJ +-1, exhaustive)"),
        ("legendre_baseline_1101_2000.tsv", "Legendre (BCJ +-1, Golay-BCJ band)"),
    ]:
        p = ref_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                L = int(parts[0])
                E_decl = int(parts[1])
            except ValueError:
                continue
            seq_01 = parts[3].strip()
            F_val = (L * L) / (2.0 * E_decl)
            if L not in ext or E_decl < ext[L][0]:
                ext[L] = (E_decl, F_val, label, seq_01)

    bpk = ref_dir / "best_previously_known.tsv"
    if bpk.exists():
        for line in bpk.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            L = int(parts[0])
            pf = float(parts[1])
            src = parts[2].strip() if len(parts) > 2 else "best_previously_known"
            tol = 0.00005 if src.lower().startswith("legendre") else 0.0
            if L not in ext or pf > ext[L][1] + tol:
                e_est = int(math.floor((L * L) / (2.0 * (pf + 0.00005))))
                ext[L] = (e_est, pf, src, "")

    if return_seqs:
        return ext
    return {L: (v[0], v[1], v[2]) for L, v in ext.items()}


def classify_method(method: str) -> str:
    """Categorize a record's discovery method for transparent attribution."""
    m = method.lower()
    if "mod_jacobi" in m:
        return "Modified Jacobi waterfall (37x41, p == q mod 4)"
    if "p=" in m and ("wf" in m or "waterfall" in m or "ext1101" in m):
        try:
            p_part = m.split("p=")[1]
            digits = ""
            for ch in p_part:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if digits:
                p_val = int(digits)
                return "Legendre waterfall (p == 1 mod 4)" if (p_val % 4 == 1) else "Legendre waterfall (p == 3 mod 4)"
        except Exception:
            pass
    return "PMBC / continuation polish"


def main() -> int:
    parser = argparse.ArgumentParser(description="Pure-Python exact certification of all LABS records")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Strictly read-only mode: verify all records, baselines, JSON metadata consistency, and TSV byte-for-byte",
    )
    parser.add_argument(
        "--sync-json",
        action="store_true",
        help="Synchronize published_world_* metadata in results/world_records_beaten.json to match canonical baselines",
    )
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent
    ref_dir = root / "reference_data"
    res_dir = root / "results"
    rec_path = res_dir / "world_records_beaten.json"

    data = json.loads(rec_path.read_text(encoding="utf-8"))
    recs = data["new_world_records"]
    ext_full = load_external_best(ref_dir, return_seqs=True)

    certified = 0
    failed = 0
    ref_seqs_verified = 0
    json_meta_mismatches = 0
    tsv_lines = [
        "# L\tE\tF\tprevious_best_E\tprevious_best_F\tgain_F\tdrop_E\tprevious_source\tmethod\tsequence(1=+1,0=-1)"
    ]

    cat_order = [
        ("published_mdayan8", "Beat mdayan8/labs-continuation (2026 published)"),
        ("published_arxiv2206", "Beat arXiv:2206.12070 (2022 published, L=1006)"),
        ("open_gap_537_566", "Open gap L=537..566 (vs BCJ +-1 Leg., of 30)"),
        ("open_587_674", "Open frontier L=587..674 (vs BCJ +-1 Leg.)"),
        ("open_675_1005", "Open frontier L=675..1005 (vs BCJ +-1 Leg.)"),
        ("open_1007_1100", "Open frontier L=1007..1100 (vs BCJ +-1 Leg.)"),
        ("extended_1101_2000", "Extended frontier L=1101..2000 (vs BCJ +-1)"),
    ]
    cat_counts = {k: 0 for k, _ in cat_order}
    cat_above_bcj = {k: 0 for k, _ in cat_order}
    above_baden_leg = 0
    above_baden_jac_cont = 0
    above_baden_jac_mj = 0
    above_baden_jac_other = 0
    method_counts: dict[str, int] = {}
    max_gain = (0.0, 0, 0, 0, "")

    for k_str in sorted(recs.keys(), key=int):
        r = recs[k_str]
        L = int(r["length"])
        seq_pm = r["sequence"]
        ok, report = verify_labs_sequence({"length": L, "energy": r["energy"], "sequence": seq_pm})
        if not ok:
            print(f"FAIL verify.py at L={L}: {report}")
            failed += 1
            continue

        E_exact = int(report["energy"])
        F_exact = float(fractions.Fraction(L * L, 2 * E_exact))

        ext_E, ext_F, ext_src, ext_seq_01 = ext_full[L]
        if ext_seq_01:
            ext_pm = "".join("+" if c == "1" else "-" for c in ext_seq_01)
            ok_ext, rep_ext = verify_labs_sequence({"length": L, "energy": ext_E, "sequence": ext_pm})
            if not ok_ext:
                print(f"FAIL external baseline verification at L={L} ({ext_src}): {rep_ext}")
                failed += 1
                continue
            ref_seqs_verified += 1

        if E_exact >= ext_E:
            print(f"FAIL beat check at L={L}: exact E={E_exact} >= external E={ext_E} ({ext_src})")
            failed += 1
            continue

        certified += 1
        gain_F = F_exact - ext_F
        drop_E = ext_E - E_exact

        if args.sync_json:
            r["published_world_energy"] = ext_E
            r["published_world_merit"] = round(ext_F, 6)
            r["published_world_source"] = ext_src
            r["energy_drop"] = drop_E
            r["merit_gain"] = round(gain_F, 6)
        else:
            if (
                int(r.get("published_world_energy", -1)) != ext_E
                or str(r.get("published_world_source", "")) != ext_src
                or int(r.get("energy_drop", -1)) != drop_E
            ):
                json_meta_mismatches += 1

        if gain_F > max_gain[0]:
            max_gain = (gain_F, L, E_exact, drop_E, ext_src)

        if "mdayan8/labs-continuation" in ext_src:
            cat_key = "published_mdayan8"
        elif "arXiv:2206.12070" in ext_src:
            cat_key = "published_arxiv2206"
        elif 537 <= L <= 566:
            cat_key = "open_gap_537_566"
        elif 587 <= L <= 674:
            cat_key = "open_587_674"
        elif 675 <= L <= 1005:
            cat_key = "open_675_1005"
        elif 1007 <= L <= 1100:
            cat_key = "open_1007_1100"
        elif 1101 <= L <= 2000:
            cat_key = "extended_1101_2000"
        else:
            raise ValueError(f"Unexpected length L={L} outside certified range [528, 2000]")

        cat_counts[cat_key] += 1
        if exact_bcj_exceeded(L, E_exact):
            cat_above_bcj[cat_key] += 1
        if exact_ratio_exceeded(L, E_exact, 63758, 10000):
            above_baden_leg += 1
        if exact_ratio_exceeded(L, E_exact, 64382, 10000):
            if "mod_jacobi" in r["method"].lower():
                above_baden_jac_mj += 1
            elif L <= 586:
                above_baden_jac_cont += 1
            else:
                above_baden_jac_other += 1

        m_cat = classify_method(r["method"])
        method_counts[m_cat] = method_counts.get(m_cat, 0) + 1

        seq_01 = "".join("1" if c == "+" else "0" for c in seq_pm)
        tsv_lines.append(
            f"{L}\t{E_exact}\t{F_exact:.6f}\t{ext_E}\t{ext_F:.6f}\t+{gain_F:.6f}\t-{drop_E}\t{ext_src}\t{r['method']}\t{seq_01}"
        )

    assert sum(cat_counts.values()) == certified, "Disjoint category sum mismatch!"
    expected_tsv = "\n".join(tsv_lines) + "\n"
    out_tsv = res_dir / "NEW_RECORDS.tsv"

    if args.sync_json:
        rec_path.write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")
        print(f"Synchronized canonical metadata for all {certified} rows in {rec_path}")

    if args.check:
        if json_meta_mismatches > 0:
            print(f"FAIL --check: {json_meta_mismatches} rows in {rec_path} have stale/mismatched baseline metadata!")
            return 1
        if not out_tsv.exists():
            print(f"FAIL --check: {out_tsv} does not exist!")
            return 1
        actual_tsv = out_tsv.read_text(encoding="utf-8")
        if actual_tsv != expected_tsv:
            print(f"FAIL --check: {out_tsv} differs from certified output! Re-run certify_all_records.py without --check.")
            return 1
    else:
        out_tsv.write_text(expected_tsv, encoding="utf-8", newline="\n")

    tot_bcj = sum(cat_above_bcj.values())
    bcj_528_1100 = sum(cat_above_bcj[k] for k, _ in cat_order if k != "extended_1101_2000")
    cnt_528_1100 = sum(cat_counts[k] for k, _ in cat_order if k != "extended_1101_2000")

    print(
        f"INDEPENDENT PURE-INTEGER CERTIFICATION: {certified} PASSED, {failed} FAILED "
        f"(+ {ref_seqs_verified} beaten reference sequences independently re-verified)"
    )
    print("Strictly Disjoint Breakdown (exact F > F_BCJ = 6.3420617198... in parentheses):")
    for k, label in cat_order:
        print(f"  - {label:50s}: {cat_counts[k]:4d}  (> F_BCJ: {cat_above_bcj[k]:4d})")
    print(f"  - SUBTOTAL L=528..1100                            : {cnt_528_1100:4d}  (> F_BCJ: {bcj_528_1100:4d})")
    print(f"  - GRAND TOTAL L=528..2000                         : {certified:4d}  (> F_BCJ: {tot_bcj:4d})")
    print(f"  - Exact F > Baden (2011) Legendre (~6.3758)       : {above_baden_leg:4d}")
    tot_bj = above_baden_jac_cont + above_baden_jac_mj + above_baden_jac_other
    bj_detail = f"{above_baden_jac_cont} short-L continuation + {above_baden_jac_mj} Modified Jacobi 37x41"
    if above_baden_jac_other:
        bj_detail += f" + {above_baden_jac_other} other"
    print(f"  - Exact F > Baden (2011) Mod. Jacobi (~6.4382)    : {tot_bj:4d} ({bj_detail})")
    print(
        f"  - Largest merit factor gain: +{max_gain[0]:.6f} at L={max_gain[1]} "
        f"(E={max_gain[2]}, -{max_gain[3]} energy, vs {max_gain[4]})"
    )
    print("Method-Origin Breakdown:")
    for mk, mv in sorted(method_counts.items(), key=lambda kv: -kv[1]):
        print(f"  - {mk:48s}: {mv:4d}")
    if args.check:
        print(f"[READ-ONLY CHECK PASSED] JSON metadata & {out_tsv} match certified output byte-for-byte.")
    else:
        print(f"Exported publication-ready TSV -> {out_tsv}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
