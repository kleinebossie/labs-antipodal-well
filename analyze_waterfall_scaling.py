#!/usr/bin/env python3
"""
Mathematical Scaling-Law Study of the p == 1 (mod 4) Legendre Waterfall (L = 100 .. 4500).

Investigates:
  1. Why primes p == 1 (mod 4) experience dramatic steepest-descent energy waterfalls
     (often exceeding the Borwein-Choi-Jedwab asymptotic limit F = 6.342061...), whereas
     primes p == 3 (mod 4) sit in rigid local minima.
  2. Exact bit-flip anatomy: how many bits flip (k), whether the zero-residue position
     r + i == 0 (mod p) flips, and the normalized positions i / L of the extra flips
     (testing our hypothesis that non-zero flips cluster tightly around the midpoint L / 2!).
  3. Asymptotic scaling of the merit-factor uplift Delta F(L) = F_waterfall(L) - 6.342061
     from p ~ 100 up to p ~ 4000 using 100% exact float64 GPU FFT steepest descent.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

from gpu_engine import compute_A_from_S, exact_energy_and_C, next_pow2
from legendre_waterfall import make_legendre, sieve_primes

BCJ_ASYMP_F = 6.34206172


@torch.no_grad()
def gpu_steepest_descent_f64(arrs: np.ndarray, device: torch.device, max_steps: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """100% exact float64 GPU steepest descent safe for arbitrarily large L (tested up to L > 10,000)."""
    B, L = arrs.shape
    N_fft = next_pow2(2 * L)
    S = torch.from_numpy(arrs.astype(np.float64)).to(device)
    E, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float64)
    A = compute_A_from_S(S, N_fft).to(torch.int64)
    bar = torch.arange(B, device=device)
    k_grid = torch.arange(L, device=device).unsqueeze(0)

    for _ in range(max_steps):
        Sf = torch.fft.rfft(S, n=N_fft)
        Cf = torch.fft.rfft(C, n=N_fft)
        W = torch.fft.irfft(2.0 * Sf * Cf.real, n=N_fft)[:, :L]
        W_i64 = torch.round(W).to(torch.int64)
        S_i64 = S.to(torch.int64)
        deltas = 4 * (L - 1) + 8 * A - 4 * S_i64 * W_i64
        min_d, min_pos = deltas.min(dim=1)
        active = min_d < 0
        if not active.any():
            break

        act_idx = bar[active]
        p = min_pos[act_idx]  # (Ba,)
        s_p = S[act_idx, p]  # (Ba,)

        # Update C for active walkers
        p_col = p.unsqueeze(1)
        idx_l = p_col - k_grid
        vl = (idx_l >= 0) & (k_grid > 0)
        sl = S[act_idx.unsqueeze(1), idx_l.clamp(0, L - 1)] * vl.to(torch.float64)
        idx_r = p_col + k_grid
        vr = (idx_r < L) & (k_grid > 0)
        sr = S[act_idx.unsqueeze(1), idx_r.clamp(0, L - 1)] * vr.to(torch.float64)
        C[act_idx] -= 2.0 * s_p.unsqueeze(1) * (sl + sr)
        C[act_idx, 0] = 0.0

        # Update A for active walkers
        q = 2 * k_grid - p_col
        vq = (q >= 0) & (q < L) & (k_grid != p_col)
        sq = S[act_idx.unsqueeze(1), q.clamp(0, L - 1)].to(torch.int64)
        A[act_idx] -= 2 * s_p.to(torch.int64).unsqueeze(1) * sq * vq.to(torch.int64)

        S[act_idx, p] = -s_p
        E[act_idx] += min_d[act_idx]

    E_exact, _ = exact_energy_and_C(S)
    assert torch.equal(E_exact, E), f"Incremental int64 energy drift: max diff {(E_exact - E).abs().max().item()}"
    return S.cpu().numpy().astype(np.float32), E_exact.cpu().numpy()


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    out_path = root / "results" / "waterfall_scaling_law.json"

    all_p = sieve_primes(4200)
    # Sample representative p == 1 (mod 4) primes across 100 .. 4050
    targets = [
        101, 149, 197, 257, 313, 373, 409, 461,
        509, 521, 541, 569, 593, 613, 641,
        701, 769, 809, 881, 929, 1009, 1201,
        1409, 1601, 1801, 2017, 2521, 3001, 3517, 4001,
    ]
    primes_1 = [p for p in targets if p in all_p and p % 4 == 1]

    # Also test a few p == 3 (mod 4) controls
    controls_3 = [p for p in [503, 523, 719, 1019, 2003, 3011, 4003] if p in all_p and p % 4 == 3]

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Waterfall Scaling Law Study on {dev_name} ({len(primes_1)} p=1mod4 primes, {len(controls_3)} controls)", flush=True)
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for p in primes_1 + controls_3:
        m4 = p % 4
        # Scan ratios around optimal 1.045..1.060 (for large p, test 3 ratios and pick best)
        ratios = [1.040, 1.050, 1.057] if p <= 2100 else [1.048, 1.057]
        best_entry = None
        for ratio in ratios:
            L = int(round(p * ratio))
            # For speed at large p, evaluate raw energies of all p shifts around Golay window r/p in [0.16, 0.28]
            # (plus mirrored [0.72, 0.84], which is symmetric)
            r_lo = max(0, int(0.17 * p))
            r_hi = min(p, int(0.27 * p) + 1)
            rs = np.arange(r_lo, r_hi, dtype=np.int32)

            base_p = make_legendre(p, 1)
            base_m = make_legendre(p, -1)
            idx = (rs[:, None] + np.arange(L, dtype=np.int32)[None, :]) % p
            sh_p = base_p[idx]
            sh_m = base_m[idx]

            # Score raw energies in float64 chunks
            def eval_e(arr_np: np.ndarray) -> np.ndarray:
                out = np.empty(arr_np.shape[0], dtype=np.int64)
                ch_sz = 256 if L > 2000 else 1024
                for st in range(0, arr_np.shape[0], ch_sz):
                    t_s = torch.from_numpy(arr_np[st : st + ch_sz]).to(device)
                    ee, _ = exact_energy_and_C(t_s)
                    out[st : st + ch_sz] = ee.cpu().numpy()
                return out

            raw_ep = eval_e(sh_p)
            raw_em = eval_e(sh_m)

            # Take top 32 shifts from s0=+1 and top 32 from s0=-1 and run exact f64 steepest descent
            k_top = min(32, len(rs))
            top_p = np.argpartition(raw_ep, k_top - 1)[:k_top]
            top_m = np.argpartition(raw_em, k_top - 1)[:k_top]
            comb = np.concatenate([sh_p[top_p], sh_m[top_m]], axis=0)
            comb_r = np.concatenate([rs[top_p], rs[top_m]])
            comb_s0 = np.array([1] * k_top + [-1] * k_top)
            comb_raw = np.concatenate([raw_ep[top_p], raw_em[top_m]])

            pol_S, pol_E = gpu_steepest_descent_f64(comb, device, max_steps=120)
            bi = int(np.argmin(pol_E))
            e_pol = int(pol_E[bi])
            f_pol = (L * L) / (2.0 * e_pol)
            e_raw_best = int(min(raw_ep.min(), raw_em.min()))
            f_raw_best = (L * L) / (2.0 * e_raw_best)

            # Analyze flipped positions relative to s0=+1 template at the SAME shift r
            r_best = int(comb_r[bi])
            orig_plus = base_p[(r_best + np.arange(L, dtype=np.int32)) % p]
            diffs = np.flatnonzero(orig_plus != pol_S[bi])
            zero_flipped = any(((r_best + int(i)) % p) == 0 for i in diffs)
            nonzero_norm_pos = [round(int(i) / L, 4) for i in diffs if ((r_best + int(i)) % p) != 0]

            entry = {
                "p": p,
                "p_mod_4": m4,
                "L": L,
                "ratio": round(L / p, 5),
                "r_best": r_best,
                "r_over_p": round(r_best / p, 4),
                "raw_best_E": e_raw_best,
                "raw_best_F": round(f_raw_best, 6),
                "waterfall_E": e_pol,
                "waterfall_F": round(f_pol, 6),
                "delta_F_over_raw": round(f_pol - f_raw_best, 6),
                "delta_F_over_BCJ": round(f_pol - BCJ_ASYMP_F, 6),
                "num_flips_from_s0_plus": int(len(diffs)),
                "zero_residue_flipped": zero_flipped,
                "nonzero_flip_norm_positions": nonzero_norm_pos,
            }
            if best_entry is None or entry["waterfall_F"] > best_entry["waterfall_F"]:
                best_entry = entry

        assert best_entry is not None
        results.append(best_entry)
        print(
            f"  p={p:4d} ({m4}m4) L={best_entry['L']:4d}: rawF={best_entry['raw_best_F']:.5f} -> "
            f"wfF={best_entry['waterfall_F']:.5f} (dF_raw=+{best_entry['delta_F_over_raw']:.5f}, "
            f"dF_BCJ={best_entry['delta_F_over_BCJ']:+.5f}) flips={best_entry['num_flips_from_s0_plus']} "
            f"zero={best_entry['zero_residue_flipped']} mid_pos={best_entry['nonzero_flip_norm_positions']}",
            flush=True,
        )

    out_path.write_text(json.dumps({"results": results, "bcj_limit": BCJ_ASYMP_F}, indent=2), encoding="utf-8")
    print(f"\nScaling study saved to {out_path} in {time.perf_counter()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
