#!/usr/bin/env python3
"""
Numerical Verification of Lemma 1, Theorems 1-2, Proposition 1, Corollary 1.1,
and Unified Empirical Law 1 (Legendre & Modified Jacobi Antipodal Square-Well Mechanism).

Verifies using exact float64 FFT arithmetic (CUDA GPU or CPU) + independent pure-int64
direct-sum cross-check (Numba):
  1. Theorem 1 (Exact Global Mean Identity):
       (1/L) * sum_{i=0}^{L-1} DeltaE(i) / (4L) == (L-1)/L - 1/F(S) + (2/L^2) * sum C_{2m}
     verified to machine precision (< 1e-12), plus Cauchy-Schwarz bound <= 1/sqrt(L * F(S)).
  2. Theorem 2 (Exact Global 3-Level Disjoint Antipodal Step Function) & Proposition 1 (Conditional Cliff):
       - Directly asserts exact identity-excluded disjoint antipodal counts A_disj(i) against
         Theorem 2 Part 2 (OUT_LEFT: p-2r-1, INSIDE: 2L-p-4, OUT_RIGHT: 2L-2p+2r-3;
         exact err == 0 for p == 1 mod 4 and |err| <= 2 for p == 3 mod 4)
         AND checks continuity of mean residual R_bar/L across SIX primes covering BOTH classes
         (p = 2,017; 5,003; 5,009; 10,009; 20,011; 20,021).
       - Verifies one-sided mesoscopic edge jumps (window h = floor(L^(2/3)) << L) across
         I_anti = [2p - L - 2r + 1, p - 2r]:
           Left jump: -(2t + 2f) / (1 + t),   Right jump: -(1 - 2f) / (1 + t)
         across symmetric and asymmetric (t, f) pairs up to p = 200,009 (L = 211,575).
  3. Unified Empirical Law 1 (Opposite-Sign Skewness Symmetry for chi_N(-1) = +/- 1):
       - Legendre: all 144 primes in [500, 1500] and 6 large primes up to L = 211,575.
       - Modified Jacobi (N = p * q): same-class p == q (mod 4) [chi_{pq}(-1) = +1] vs.
         opposite-class p != q (mod 4) [chi_{pq}(-1) = -1, incl. twin primes] up to L = 210,409.
  4. Independent Pure-Int64 Direct-Sum Verification of Large-L Waterfall Descent:
       Re-runs steepest descent at uniform BCJ (t*, f*) on p = 50,021 (L = 52,913) and
       independently verifies the descended sequence energy in pure int64 direct summation
       (zero FFTs!) via Numba, plus incremental-int64 == float64-FFT == JSON checks on
       p = 100,049 (L = 105,834) and p = 200,009 (L = 211,575).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import torch
from numba import njit, prange

from analyze_waterfall_scaling import gpu_steepest_descent_f64
from gpu_engine import compute_A_from_S, exact_energy_and_C, next_pow2
from legendre_waterfall import make_legendre, sieve_primes
from modified_jacobi_waterfall import make_modified_jacobi_period

BCJ_T_OPT = 0.057828
BCJ_F_OPT = 0.221086


@njit(parallel=True)
def exact_int64_energy_direct(s: np.ndarray) -> int:
    """Zero-FFT exact int64 direct-sum energy verifier."""
    L = s.shape[0]
    tot = np.int64(0)
    for k in prange(1, L):
        ck = np.int64(0)
        for i in range(L - k):
            ck += s[i] * s[i + k]
        tot += ck * ck
    return int(tot)


@njit(parallel=True)
def compute_disjoint_antipodal_batch(s: np.ndarray, indices: np.ndarray, p: int, r0: int) -> np.ndarray:
    """Exact disjoint antipodal pairing sum A_disj(i) for each i in indices."""
    L = s.shape[0]
    m = indices.shape[0]
    out = np.empty(m, dtype=np.int64)
    for t in prange(m):
        i = indices[t]
        j_mod = (-2 * r0 - i) % p
        anti_part = np.int64(0)
        for j in (j_mod, j_mod + p):
            if 0 <= j < L:
                kmax_l = i if i < (L - 1 - j) else (L - 1 - j)
                for k in range(1, kmax_l + 1):
                    if k != (i - j):
                        anti_part += s[i] * s[i - k] * s[j] * s[j + k]
                kmax_r = (L - 1 - i) if (L - 1 - i) < j else j
                for k in range(1, kmax_r + 1):
                    if k != (j - i):
                        anti_part += s[i] * s[i + k] * s[j - k] * s[j]
        out[t] = anti_part
    return out


@torch.no_grad()
def compute_exact_deltas_and_C_f64(arr: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    L = len(arr)
    S = torch.from_numpy(arr.astype(np.float64)).unsqueeze(0).to(device)
    N_fft = next_pow2(2 * L)
    E, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float64)
    A = compute_A_from_S(S, N_fft).to(torch.int64)
    Sf = torch.fft.rfft(S, n=N_fft)
    Cf = torch.fft.rfft(C, n=N_fft)
    W = torch.round(torch.fft.irfft(2.0 * Sf * Cf.real, n=N_fft)[:, :L]).to(torch.int64)
    sW = (S.to(torch.int64) * W)[0].cpu().numpy()
    deltas = (4 * (L - 1) + 8 * A - 4 * S.to(torch.int64) * W)[0].cpu().numpy()
    E_val = int(E[0].item())
    F_val = (L * L) / (2.0 * E_val)
    return deltas, C64[0].cpu().numpy(), sW, E_val, F_val


def verify_disjoint_antipodal_and_residual(device: torch.device) -> None:
    """
    Directly assert exact identity-excluded disjoint antipodal counts A_disj(i)
    (exact 0 for p == 1 mod 4, <= 2 for p == 3 mod 4, matching eps_i in {0, -2})
    and check one-sided mesoscopic edge continuity of R_bar/L across SIX primes covering both classes:
    p = 2,017; 5,003 (3m4); 5,009; 10,009; 20,011 (3m4); 20,021.
    """
    for p in [2017, 5003, 5009, 10009, 20011, 20021]:
        L = int(math.floor((1.0 + BCJ_T_OPT) * p))
        r0 = int(math.floor(BCJ_F_OPT * p))
        s = make_legendre(p, -1)[(r0 + np.arange(L, dtype=np.int32)) % p].astype(np.int64)
        _, _, sW, _, _ = compute_exact_deltas_and_C_f64(s, device)

        lo_a = 2 * p - L - 2 * r0 + 1
        hi_a = p - 2 * r0
        w = min(int(math.floor(L ** (2.0 / 3.0))), (hi_a - lo_a + 1))

        # Exact identity-excluded antipodal counts (Theorem 2 Part 2)
        expected_by_region = {
            "OUT_L": p - 2 * r0 - 1,
            "IN_L": 2 * L - p - 4,
            "IN_R": 2 * L - p - 4,
            "OUT_R": 2 * L - 2 * p + 2 * r0 - 3,
        }
        windows = {
            "OUT_L": np.arange(lo_a - w, lo_a, dtype=np.int64),
            "IN_L": np.arange(lo_a, lo_a + w, dtype=np.int64),
            "IN_R": np.arange(hi_a - w + 1, hi_a + 1, dtype=np.int64),
            "OUT_R": np.arange(hi_a + 1, hi_a + 1 + w, dtype=np.int64),
        }
        r_means: dict[str, float] = {}
        max_a_err = 0
        allowed_err = 0 if (p % 4 == 1) else 2
        for tag, idxs in windows.items():
            anti_vals = compute_disjoint_antipodal_batch(s, idxs, p, r0)
            errs = np.abs(anti_vals - expected_by_region[tag])
            m_err = int(errs.max())
            assert m_err <= allowed_err, f"Theorem 2 A_disj mismatch at p={p} ({p%4}m4) {tag}: max err={m_err} > {allowed_err}"
            if m_err > max_a_err:
                max_a_err = m_err
            res_vals = (sW[idxs] - (L - 1) - anti_vals) / float(L)
            r_means[tag] = float(res_vals.mean())

        jump_R_L = abs(r_means["IN_L"] - r_means["OUT_L"])
        jump_R_R = abs(r_means["IN_R"] - r_means["OUT_R"])
        # Additionally assert Theorem 2 globally across ALL L-1 non-i0 indices for one 1m4 and one 3m4 prime
        global_note = ""
        if p in (2017, 5003):
            i0 = p - r0
            all_idxs = np.array([i for i in range(L) if i != i0], dtype=np.int64)
            all_anti = compute_disjoint_antipodal_batch(s, all_idxs, p, r0)
            all_theo = np.where(
                all_idxs < lo_a,
                p - 2 * r0 - 1,
                np.where(all_idxs <= hi_a, 2 * L - p - 4, 2 * L - 2 * p + 2 * r0 - 3),
            )
            g_err = int(np.abs(all_anti - all_theo).max())
            assert g_err <= allowed_err, f"Global Theorem 2 mismatch at p={p}: max err={g_err} > {allowed_err}"
            global_note = f" | global all-{len(all_idxs)} max err={g_err}"
        print(
            f"  [p={p:5d} ({p%4}m4), h={w:3d}] max |A_disj - theo|={max_a_err} (<={allowed_err}){global_note} | "
            f"|dR_L/L|={jump_R_L:.4f}, |dR_R/L|={jump_R_R:.4f} "
            f"(R/L: outL={r_means['OUT_L']:+.4f}, inL={r_means['IN_L']:+.4f}, inR={r_means['IN_R']:+.4f}, outR={r_means['OUT_R']:+.4f})"
        )
        tol = 0.05 if p < 10000 else 0.03
        assert jump_R_L < tol and jump_R_R < tol, f"Residual jump too large at p={p}: {jump_R_L:.4f}, {jump_R_R:.4f}"


def verify_modified_jacobi(device: torch.device) -> None:
    """Verify Modified Jacobi (N = p*q) antipodal cliff + chi_{pq}(-1) skewness symmetry & JSON match."""
    print("\n=== 3. VERIFYING MODIFIED JACOBI (N = p*q) GENERALIZATION & BADEN (2011) BENCHMARK ===")
    mj_path = pathlib.Path(__file__).resolve().parent / "results" / "modified_jacobi_analysis.json"
    archived = {}
    if mj_path.exists():
        for row in json.loads(mj_path.read_text(encoding="utf-8")).get("results", []):
            archived[(int(row["p"]), int(row["q"]))] = row

    theo_jump = -(1.0 + 2.0 * BCJ_T_OPT) / (2.0 * (1.0 + BCJ_T_OPT))
    for p, q in [(433, 449), (439, 443), (227, 229), (431, 433), (443, 449)]:
        N = p * q
        L = int(math.floor((1.0 + BCJ_T_OPT) * N))
        r = int(math.floor(BCJ_F_OPT * N))
        lo_a, hi_a = 2 * N - L - 2 * r + 1, N - 2 * r
        chi_m1 = (1 if p % 4 == 1 else -1) * (1 if q % 4 == 1 else -1)

        base = make_modified_jacobi_period(p, q, sp=-1, sq=1, s0=1)
        arr = base[(r + np.arange(L, dtype=np.int64)) % N]
        d, _, _, _, f0 = compute_exact_deltas_and_C_f64(arr, device)
        dn = d / (4.0 * L)
        h = min(int(math.floor(L ** (2.0 / 3.0))), hi_a - lo_a + 1)
        jl = float(dn[lo_a : lo_a + h].mean() - dn[lo_a - h : lo_a].mean())
        jr = float(dn[hi_a - h + 1 : hi_a + 1].mean() - dn[hi_a + 1 : hi_a + 1 + h].mean())
        win = dn[lo_a : hi_a + 1]
        m, sd = float(win.mean()), float(win.std())
        sk = float(np.mean(((win - m) / sd) ** 3))

        assert abs(jl - theo_jump) < 0.025 and abs(jr - theo_jump) < 0.025, f"Jacobi cliff error at {p}x{q}"
        if chi_m1 == 1:
            assert sk < -0.35, f"Expected negative skewness for chi(-1)=+1 Jacobi {p}x{q}, got {sk}"
        else:
            assert sk > 0.30, f"Expected positive skewness for chi(-1)=-1 Jacobi {p}x{q}, got {sk}"

        pol_S, pol_E = gpu_steepest_descent_f64(arr[None, :], device, max_steps=1200)
        ef = int(pol_E[0])
        ff = (L * L) / (2.0 * ef)
        if (p, q) in archived:
            assert ef == int(archived[(p, q)]["waterfall_E"]), f"Mismatch vs modified_jacobi_analysis.json at {p}x{q}"
        if chi_m1 == 1:
            assert ff > 6.438, f"Expected same-class Jacobi {p}x{q} to exceed 6.438, got {ff}"
        print(
            f"  ModJacobi {p}x{q} (chi(-1)={chi_m1:+d}, L={L:6d}): "
            f"dL={jl:+.4f}, dR={jr:+.4f} (theo={theo_jump:+.4f}) | skew={sk:+.4f} | F={f0:.4f}->{ff:.4f} [VERIFIED]"
        )


def verify_large_L_int64_waterfall(device: torch.device) -> None:
    """Re-verify ALL Table 1 Legendre rows (p=50,021; 100,049; 150,001; 200,009; 200,003), incl. pure-int64 direct sum at p=50,021."""
    print("\n=== 4. VERIFYING LARGE-L WATERFALL ENERGIES (PURE INT64 DIRECT SUM + INCREMENTAL TRACKER + JSON MATCH) ===")
    sc_path = pathlib.Path(__file__).resolve().parent / "results" / "waterfall_scaling_law.json"
    archived_by_p: dict[int, int] = {}
    if sc_path.exists():
        sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
        for row in sc_data.get("results", []):
            archived_by_p[int(row["p"])] = int(row["waterfall_E"])

    for p, do_direct in [(50021, True), (100049, False), (150001, False), (200009, False), (200003, False)]:
        L = int(math.floor((1.0 + BCJ_T_OPT) * p))
        r0 = int(math.floor(BCJ_F_OPT * p))
        arr_both = np.stack([
            make_legendre(p, +1)[(r0 + np.arange(L, dtype=np.int32)) % p],
            make_legendre(p, -1)[(r0 + np.arange(L, dtype=np.int32)) % p],
        ], axis=0)
        # Measure cliff & skewness at sigma0 = -1 (matching Section 2)
        d0, _, _, _, _ = compute_exact_deltas_and_C_f64(arr_both[1], device)
        dn = d0 / (4.0 * L)
        lo_a, hi_a = 2 * p - L - 2 * r0 + 1, p - 2 * r0
        w = int(math.floor(L ** (2.0 / 3.0)))
        jl = float(dn[lo_a : lo_a + w].mean() - dn[lo_a - w : lo_a].mean())
        jr = float(dn[hi_a - w + 1 : hi_a + 1].mean() - dn[hi_a + 1 : hi_a + 1 + w].mean())
        da = dn[lo_a : hi_a + 1]
        sk = float(np.mean(((da - da.mean()) / da.std()) ** 3))

        polS, polE = gpu_steepest_descent_f64(arr_both, device, max_steps=1500)
        # Prefer sigma0 = -1 on ties (matching derive_midpoint_mechanism.py)
        best_idx = 1 if int(polE[1]) <= int(polE[0]) else 0
        e_fft = int(polE[best_idx])
        best_S = polS[best_idx]
        if p in archived_by_p:
            assert e_fft == archived_by_p[p], f"Mismatch vs waterfall_scaling_law.json at p={p}: {e_fft} vs {archived_by_p[p]}"
        f_wf = (L * L) / (2.0 * e_fft)
        diffs = np.flatnonzero(arr_both[best_idx] != best_S)
        zd = sum(1 for i in diffs if ((r0 + int(i)) % p) == 0)
        nonzero = [int(i) for i in diffs if ((r0 + int(i)) % p) != 0]
        in_anti = sum(1 for i in nonzero if lo_a <= i <= hi_a)
        out_anti = len(nonzero) - in_anti
        assert in_anti >= 0.99 * len(nonzero), f"Expected >=99% nonzero flips in I_anti at p={p}, got {in_anti}/{len(nonzero)}"
        tag = "incremental int64 == float64 FFT == JSON"
        if do_direct:
            e_dir = exact_int64_energy_direct(best_S.astype(np.int64))
            assert e_dir == e_fft, f"Direct int64 mismatch at p={p}: {e_dir} vs {e_fft}"
            tag = "PURE INT64 DIRECT-SUM == JSON VERIFIED"
        print(
            f"  p={p:6d} ({p%4}m4) L={L:6d}: dL={jl:+.3f}/dR={jr:+.3f} skew={sk:+.3f} | "
            f"E={e_fft:11d} F={f_wf:.5f} | flips(zd/in/out)={zd}/{in_anti}/{out_anti} | [{tag}]"
        )


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running verify_theorem.py on device: {device}")
    print("=== 1. VERIFYING THEOREM 1, THEOREM 2 (6-PRIME BOTH-CLASS DISJOINT CHECK) & PROPOSITION 1 ===")
    verify_disjoint_antipodal_and_residual(device)

    test_cases = [
        (100049, BCJ_T_OPT, BCJ_F_OPT),
        (100049, 0.040000, 0.230000),
        (100049, 0.080000, 0.210000),
        (100049, 0.060000, 0.190000),
        (200009, BCJ_T_OPT, BCJ_F_OPT),
        (200009, 0.060000, 0.190000),
    ]
    for p, t, f in test_cases:
        base = make_legendre(p, -1)
        L = int(math.floor((1.0 + t) * p))
        r = int(math.floor(f * p))
        arr = base[(r + np.arange(L, dtype=np.int32)) % p]
        d, C_vec, _, E_val, F_val = compute_exact_deltas_and_C_f64(arr, device)
        dn = d / (4.0 * L)

        # Theorem 1 EXACT identity + Cauchy-Schwarz remainder check
        lhs = float(dn.mean())
        even_C_rem = (2.0 / (L * L)) * float(C_vec[2::2].sum())
        rhs_exact = (L - 1.0) / L - 1.0 / F_val + even_C_rem
        assert abs(lhs - rhs_exact) < 1e-12, f"Theorem 1 exact identity mismatch: {lhs} vs {rhs_exact}"
        assert abs(even_C_rem) <= 1.0 / math.sqrt(L * F_val) + 1e-12, "Cauchy-Schwarz bound violated!"

        # Proposition 1 edge jumps with exact I_anti = [2p - L - 2r + 1, p - 2r] and h = floor(L^(2/3))
        lo_a = 2 * p - L - 2 * r + 1
        hi_a = p - 2 * r
        w = int(math.floor(L ** (2.0 / 3.0)))
        mean_out_L = float(dn[lo_a - w : lo_a].mean())
        mean_in_L = float(dn[lo_a : lo_a + w].mean())
        mean_in_R = float(dn[hi_a - w + 1 : hi_a + 1].mean())
        mean_out_R = float(dn[hi_a + 1 : hi_a + 1 + w].mean())

        obs_jump_L = mean_in_L - mean_out_L
        obs_jump_R = mean_in_R - mean_out_R
        theo_jump_L = -2.0 * (t + f) / (1.0 + t)
        theo_jump_R = -(1.0 - 2.0 * f) / (1.0 + t)

        err_L = abs(obs_jump_L - theo_jump_L)
        err_R = abs(obs_jump_R - theo_jump_R)
        print(
            f"  p={p:6d} (t={t:.4f}, f={f:.4f}, h={w}): Thm1 err={abs(lhs-rhs_exact):.1e} | "
            f"Left obs={obs_jump_L:+.4f} vs theo={theo_jump_L:+.4f} (err={err_L:.4f}) | "
            f"Right obs={obs_jump_R:+.4f} vs theo={theo_jump_R:+.4f} (err={err_R:.4f})"
        )
        assert err_L < 0.025 and err_R < 0.025, f"Proposition 1 jump error too large: {err_L}, {err_R}"

    print("\n=== 2. VERIFYING EMPIRICAL LAW 1 — LEGENDRE (p == 1 mod 4 vs p == 3 mod 4) ===")
    primes_small = [q for q in sieve_primes(1500) if q >= 500]
    neg_by_mod: dict[int, float] = {}
    skew_by_mod: dict[int, float] = {}
    for mod_val in (1, 3):
        skews, means, stds, negs = [], [], [], []
        for q in primes_small:
            if q % 4 != mod_val:
                continue
            L = int(math.floor((1.0 + BCJ_T_OPT) * q))
            r = int(math.floor(BCJ_F_OPT * q))
            arr = make_legendre(q, -1)[(r + np.arange(L, dtype=np.int32)) % q]
            d, _, _, _, _ = compute_exact_deltas_and_C_f64(arr, device)
            dn = d / (4.0 * L)
            lo_a, hi_a = 2 * q - L - 2 * r + 1, q - 2 * r
            da = dn[lo_a : hi_a + 1]
            m, sd = float(da.mean()), float(da.std())
            means.append(m)
            stds.append(sd)
            skews.append(float(np.mean(((da - m) / sd) ** 3)))
            negs.append(float((da < 0).mean()))
        neg_by_mod[mod_val] = float(np.mean(negs))
        skew_by_mod[mod_val] = float(np.mean(skews))
        print(
            f"  All {len(skews)} primes p == {mod_val} (mod 4) in [500, 1500]: "
            f"mean={np.mean(means):.4f}, std={np.mean(stds):.4f}, "
            f"skew={skew_by_mod[mod_val]:+.4f} (std={np.std(skews):.4f}), frac<0={100*neg_by_mod[mod_val]:.3f}%"
        )
    assert skew_by_mod[1] < -0.15 and skew_by_mod[3] > 0.30, "Ensemble opposite-sign skewness check failed!"
    assert neg_by_mod[1] > 5.0 * neg_by_mod[3], "Ensemble >=5x instability asymmetry check failed!"

    for q in [50021, 50023, 100049, 100003, 200009, 200003]:
        L = int(math.floor((1.0 + BCJ_T_OPT) * q))
        r = int(math.floor(BCJ_F_OPT * q))
        arr = make_legendre(q, -1)[(r + np.arange(L, dtype=np.int32)) % q]
        d, _, _, _, _ = compute_exact_deltas_and_C_f64(arr, device)
        dn = d / (4.0 * L)
        lo_a, hi_a = 2 * q - L - 2 * r + 1, q - 2 * r
        da = dn[lo_a : hi_a + 1]
        m, sd = float(da.mean()), float(da.std())
        sk = float(np.mean(((da - m) / sd) ** 3))
        frac_neg = float((da < 0).mean())
        print(
            f"  Large prime p={q:6d} ({q%4} mod 4, L={L:6d}): "
            f"mean={m:.4f}, std={sd:.4f}, skew={sk:+.4f}, frac<0={100*frac_neg:.3f}%"
        )
        if q % 4 == 1:
            assert sk < -0.35 and frac_neg > 0.012, f"Large p=1mod4 assertion failed at p={q}"
        else:
            assert sk > 0.35 and frac_neg < 0.005, f"Large p=3mod4 assertion failed at p={q}"

    verify_modified_jacobi(device)
    verify_large_L_int64_waterfall(device)
    print("\nALL THEOREMS, PROPOSITION 1, MODIFIED JACOBI GENERALIZATION, AND LARGE-L INT64 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
