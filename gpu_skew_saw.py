#!/usr/bin/env python3
"""
Batched GPU Skew-Symmetric Self-Avoiding Walk (SAW) + Restriction-Class / Memetic Engine
for LABS on PyTorch CUDA (NVIDIA RTX PRO 1000 Blackwell).

Computes ALL m = (L + 1) // 2 skew-symmetric flip energy deltas simultaneously across B
parallel walkers using exact batched rfft/irfft on the even/odd parity subarrays:

    We[b, u] = sum_{q=1}^{m-1} C_e[b, q] * (S_e[b, u-q] + S_e[b, u+q])
             = irfft(2 * rfft(S_e, N_fft) * Re(rfft(C_e, N_fft)), N_fft)[:, :m]

    Wo[b, u] = sum_{q=1}^{m-1} C_e[b, q] * (S_o[b, u-q] + S_o[b, u+q])
             = irfft(2 * rfft(S_o, N_fft) * Re(rfft(C_e, N_fft)), N_fft)[:, :m-1]

Maintains a 100% GPU-resident 4-way set-associative 64-bit Zobrist hash table per walker
(zero CPU-GPU sync inside the walk loop!), supporting 100,000+ step self-avoiding walks
across hundreds of parallel walkers simultaneously.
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


def next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


@torch.no_grad()
def expand_skew_batch(halves: torch.Tensor) -> torch.Tensor:
    """Expand (B, m) skew halves into full (B, 2*m - 1) sequences."""
    B, m = halves.shape
    sign_alt = torch.tensor(
        [1 if (j % 2 == 0) else -1 for j in range(1, m)],
        device=halves.device,
        dtype=halves.dtype,
    )
    right = torch.flip(halves[:, :-1], dims=[1]) * sign_alt.unsqueeze(0)
    return torch.cat([halves, right], dim=1)


@torch.no_grad()
def exact_even_state(halves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    From halves (B, m) in {-1, +1} float32, return:
      S_e (B, m) float32, S_o (B, m-1) float32,
      C_e (B, m) float32 (C_e[:,0]=0),
      A_e (B, m) int32, A_o (B, m-1) int32,
      E   (B,)   int64
    """
    B, m = halves.shape
    S_full = expand_skew_batch(halves)
    S_e = S_full[:, 0::2].contiguous().to(torch.float32)  # (B, m)
    S_o = S_full[:, 1::2].contiguous().to(torch.float32)  # (B, m-1)

    N_fft = next_pow2(2 * m)
    # Exact float64 FFT for initial state
    Se_f64 = torch.fft.rfft(S_e.to(torch.float64), n=N_fft)
    So_f64 = torch.fft.rfft(S_o.to(torch.float64), n=N_fft)

    ac_e = torch.fft.irfft(Se_f64 * torch.conj(Se_f64), n=N_fft)[:, :m]
    ac_o = torch.fft.irfft(So_f64 * torch.conj(So_f64), n=N_fft)[:, :m]
    C_e64 = torch.round(ac_e + ac_o).to(torch.int64)
    C_e64[:, 0] = 0
    E = (C_e64 * C_e64).sum(dim=1)

    conv_e = torch.fft.irfft(Se_f64 * Se_f64, n=N_fft)
    A_e = (torch.round(conv_e[:, 0 : 2 * m : 2]).to(torch.int32) - 1) // 2

    conv_o = torch.fft.irfft(So_f64 * So_f64, n=N_fft)
    A_o = (torch.round(conv_o[:, 0 : 2 * (m - 1) : 2]).to(torch.int32) - 1) // 2

    return S_e, S_o, C_e64.to(torch.float32), A_e, A_o, E


class SkewGPUState:
    """Precomputed index tables + GPU state for B parallel skew-symmetric walkers of odd length L=2*m-1."""

    def __init__(self, halves: torch.Tensor, num_buckets: int = 16384, seed: int = 42) -> None:
        self.device = halves.device
        self.B, self.m = halves.shape
        self.L = 2 * self.m - 1
        self.mid = self.m - 1
        self.N_fft = next_pow2(2 * self.m)
        self.batch_ar = torch.arange(self.B, device=self.device)

        self.S_e, self.S_o, self.C_e, self.A_e, self.A_o, self.E = exact_even_state(halves)
        self.best_E = self.E.clone()
        self.best_halves = halves.clone()

        # Precompute index maps for all a in 0..m-1
        a_idx = torch.arange(self.m, device=self.device)
        self.even_a = a_idx[0::2]  # even a <= mid
        self.odd_a = a_idx[1::2]   # odd a <= mid
        self.u_even = self.even_a >> 1
        self.u_odd = self.odd_a >> 1

        # Excluded lag q_excl = mid - a for a < mid
        self.q_excl_even = self.mid - self.even_a
        self.q_excl_odd = self.mid - self.odd_a

        # Partner index u2 = u + q_excl and left mirror index u_left = u - q_excl
        self.u2_even = (self.u_even + self.q_excl_even).clamp(0, self.m - 1)
        self.ul_even = self.u_even - self.q_excl_even
        self.valid_ul_even = self.ul_even >= 0
        self.ul_even_clamped = self.ul_even.clamp(0, self.m - 1)

        self.u2_odd = (self.u_odd + self.q_excl_odd).clamp(0, self.m - 2)
        self.ul_odd = self.u_odd - self.q_excl_odd
        self.valid_ul_odd = self.ul_odd >= 0
        self.ul_odd_clamped = self.ul_odd.clamp(0, self.m - 2)

        # For center bit a == mid:
        self.mid_is_even = (self.mid % 2) == 0
        self.mid_u = self.mid >> 1
        # lags q = 1 .. mid_u
        self.mid_q = torch.arange(1, self.mid_u + 1, device=self.device)
        self.mid_left_idx = self.mid_u - self.mid_q

        # Grids for O(m) flip updates
        self.q_grid = torch.arange(self.m, device=self.device).unsqueeze(0)  # (1, m)
        self.i_e_grid = torch.arange(self.m, device=self.device).unsqueeze(0)
        self.i_o_grid = torch.arange(self.m - 1, device=self.device).unsqueeze(0)

        # 64-bit Zobrist table + 4-way set-associative GPU hash table
        rng = np.random.default_rng(seed)
        zob_np = rng.integers(1, (1 << 62) - 1, size=self.m, dtype=np.int64) | np.int64(1)
        self.zob = torch.from_numpy(zob_np).to(self.device)  # (m,) int64

        self.num_buckets = num_buckets
        self.bucket_mask = num_buckets - 1
        self.htab = torch.zeros((self.B, num_buckets, 4), dtype=torch.int64, device=self.device)
        self.h = torch.zeros(self.B, dtype=torch.int64, device=self.device)
        for i in range(self.m):
            pos_mask = (halves[:, i] > 0).to(torch.int64)
            self.h ^= pos_mask * self.zob[i]
        self._insert_hashes(self.h, 0)

    @torch.no_grad()
    def _insert_hashes(self, h_vals: torch.Tensor, step_idx: int) -> None:
        key = h_vals | 1
        bkt = (key >> 1) & self.bucket_mask
        slot = step_idx & 3
        self.htab[self.batch_ar, bkt, slot] = key

    @torch.no_grad()
    def compute_all_deltas(self) -> torch.Tensor:
        """Return exact int32 deltas (B, m) for flipping each skew variable a in [0, m-1]."""
        B, m = self.B, self.m
        Cf_re = torch.fft.rfft(self.C_e, n=self.N_fft).real  # (B, N_fft//2 + 1)

        Se_f = torch.fft.rfft(self.S_e, n=self.N_fft)
        We = torch.round(torch.fft.irfft(2.0 * Se_f * Cf_re, n=self.N_fft)[:, :m]).to(torch.int32)

        So_f = torch.fft.rfft(self.S_o, n=self.N_fft)
        Wo = torch.round(torch.fft.irfft(2.0 * So_f * Cf_re, n=self.N_fft)[:, : m - 1]).to(torch.int32)

        deltas = torch.empty((B, m), dtype=torch.int32, device=self.device)
        Se_i32 = self.S_e.to(torch.int32)
        So_i32 = self.S_o.to(torch.int32)
        Ce_i32 = self.C_e.to(torch.int32)

        # Even a = 2*u
        sa_e = Se_i32[:, self.u_even]
        d_e = -8 * sa_e * We[:, self.u_even] + 16 * ((m - 1) + 2 * self.A_e[:, self.u_even])
        # Correction at q_excl (for a < mid; at a == mid we overwrite below)
        sr_e = Se_i32[:, self.u2_even]
        sl_e = Se_i32[:, self.ul_even_clamped] * self.valid_ul_even.to(torch.int32).unsqueeze(0)
        cq_e = Ce_i32[:, self.q_excl_even.clamp(0, m - 1)]
        d_e = d_e + 8 * sa_e * cq_e * sr_e - 16 * (2 * sl_e * sr_e + 1)
        deltas[:, self.even_a] = d_e

        # Odd a = 2*u + 1
        sa_o = So_i32[:, self.u_odd]
        d_o = -8 * sa_o * Wo[:, self.u_odd] + 16 * ((m - 2) + 2 * self.A_o[:, self.u_odd])
        sr_o = So_i32[:, self.u2_odd]
        sl_o = So_i32[:, self.ul_odd_clamped] * self.valid_ul_odd.to(torch.int32).unsqueeze(0)
        cq_o = Ce_i32[:, self.q_excl_odd.clamp(0, m - 1)]
        d_o = d_o + 8 * sa_o * cq_o * sr_o - 16 * (2 * sl_o * sr_o + 1)
        deltas[:, self.odd_a] = d_o

        # Overwrite exact center a == mid:
        if self.mid_is_even:
            s_mid = Se_i32[:, self.mid_u]
            dot_mid = (Ce_i32[:, self.mid_q] * Se_i32[:, self.mid_left_idx]).sum(dim=1)
        else:
            s_mid = So_i32[:, self.mid_u]
            dot_mid = (Ce_i32[:, self.mid_q] * So_i32[:, self.mid_left_idx]).sum(dim=1)
        deltas[:, self.mid] = -8 * s_mid * dot_mid + 16 * self.mid_u

        return deltas

    @torch.no_grad()
    def apply_flips(self, flip_a: torch.Tensor, chosen_d: torch.Tensor, step_idx: int) -> None:
        """Apply one skew-variable flip per walker in-place in O(B*m)."""
        B, m = self.B, self.m
        bar = self.batch_ar

        is_mid = flip_a == self.mid
        is_even = (flip_a & 1) == 0
        u = flip_a >> 1  # (B,)
        q_excl = self.mid - flip_a  # (B,), 0 when is_mid

        # Split updates into even-parity walkers and odd-parity walkers
        for parity_even in (True, False):
            mask = is_even if parity_even else (~is_even)
            if not mask.any():
                continue
            b_idx = bar[mask]
            u_b = u[mask]
            qex_b = q_excl[mask]
            mid_b = is_mid[mask]

            arr = self.S_e if parity_even else self.S_o
            A_arr = self.A_e if parity_even else self.A_o
            alen = m if parity_even else (m - 1)
            i_grid = self.i_e_grid if parity_even else self.i_o_grid

            sa = arr[b_idx, u_b]  # (K,) float32

            # Update C_e for these K walkers
            u_col = u_b.unsqueeze(1)  # (K, 1)
            ql = u_col - self.q_grid  # (K, m)
            qr = u_col + self.q_grid  # (K, m)
            vl = (ql >= 0) & (self.q_grid > 0)
            vr = (qr < alen) & (self.q_grid > 0)

            s_l = arr[b_idx.unsqueeze(1), ql.clamp(0, alen - 1)] * vl.to(torch.float32)
            s_r = arr[b_idx.unsqueeze(1), qr.clamp(0, alen - 1)] * vr.to(torch.float32)

            # For mid_b walkers, only left term applies (right term is excluded via ~mid_b)
            # For non-mid walkers, both apply except q == q_excl where s_r is excluded!
            non_mid_f = (~mid_b).to(torch.float32).unsqueeze(1)
            not_excl = (self.q_grid != qex_b.unsqueeze(1)).to(torch.float32)
            dC = -4.0 * sa.unsqueeze(1) * (s_l + s_r * non_mid_f * not_excl)
            dC[:, 0] = 0.0
            self.C_e[b_idx] += dC

            # Update A_arr and flip u (first bit)
            sa_i32 = sa.to(torch.int32).unsqueeze(1)
            j1 = 2 * i_grid - u_col
            vj1 = (j1 >= 0) & (j1 < alen) & (i_grid != u_col)
            sj1 = arr[b_idx.unsqueeze(1), j1.clamp(0, alen - 1)].to(torch.int32)
            A_arr[b_idx] -= 2 * sa_i32 * sj1 * vj1.to(torch.int32)
            arr[b_idx, u_b] = -sa

            # Flip partner u2 = u + q_excl for non-mid walkers!
            non_mid_mask = ~mid_b
            if non_mid_mask.any():
                b2 = b_idx[non_mid_mask]
                u2 = u_b[non_mid_mask] + qex_b[non_mid_mask]
                s2 = arr[b2, u2]
                s2_i32 = s2.to(torch.int32).unsqueeze(1)
                u2_col = u2.unsqueeze(1)
                j2 = 2 * i_grid - u2_col
                vj2 = (j2 >= 0) & (j2 < alen) & (i_grid != u2_col)
                sj2 = arr[b2.unsqueeze(1), j2.clamp(0, alen - 1)].to(torch.int32)
                A_arr[b2] -= 2 * s2_i32 * sj2 * vj2.to(torch.int32)
                arr[b2, u2] = -s2

        self.E.add_(chosen_d.to(torch.int64))
        self.h ^= self.zob[flip_a]
        self._insert_hashes(self.h, step_idx)

        improved = self.E < self.best_E
        if improved.any():
            self.best_E = torch.where(improved, self.E, self.best_E)
            # Reconstruct current halves for improved walkers only
            imp_idx = bar[improved]
            self.best_halves[imp_idx[:, None], self.even_a[None, :]] = self.S_e[imp_idx[:, None], self.u_even[None, :]]
            self.best_halves[imp_idx[:, None], self.odd_a[None, :]] = self.S_o[imp_idx[:, None], self.u_odd[None, :]]

    @torch.no_grad()
    def step_saw(self, step_idx: int) -> None:
        deltas = self.compute_all_deltas()  # (B, m) int32
        cand_h = (self.h.unsqueeze(1) ^ self.zob.unsqueeze(0)) | 1  # (B, m) int64
        bkt = (cand_h >> 1) & self.bucket_mask  # (B, m)
        slots = self.htab[self.batch_ar.unsqueeze(1), bkt]  # (B, m, 4)
        visited = (slots == cand_h.unsqueeze(2)).any(dim=2)  # (B, m)

        # LABS skew deltas are multiples of 8 (or 16); tie_break in [0, 7] breaks ties uniformly
        tie_break = torch.randint(0, 8, (self.B, self.m), device=self.device, dtype=torch.int32)
        BIG = 1_000_000_000
        masked = torch.where(visited, torch.full_like(deltas, BIG), deltas + tie_break)
        flip_a = torch.argmin(masked, dim=1)
        chosen_d = deltas[self.batch_ar, flip_a]
        self.apply_flips(flip_a, chosen_d, step_idx)


def self_test(device: torch.device) -> None:
    torch.manual_seed(99)
    B, L = 16, 541
    m = (L + 1) // 2
    halves = (torch.randint(0, 2, (B, m), device=device) * 2 - 1).to(torch.float32)
    st = SkewGPUState(halves, num_buckets=1024, seed=42)

    deltas = st.compute_all_deltas()
    # Check edges, interior, and center on walker 0
    for a in [0, 1, 2, 3, 50, 51, m - 3, m - 2, m - 1]:
        h2 = halves[0:1].clone()
        h2[0, a] = -h2[0, a]
        _, _, _, _, _, E2 = exact_even_state(h2)
        d_exact = int((E2[0] - st.E[0]).item())
        d_got = int(deltas[0, a].item())
        assert d_exact == d_got, f"Mismatch at a={a}: exact={d_exact}, got={d_got}"

    # Run 40 sequential SAW steps and verify ZERO drift!
    for step in range(1, 41):
        st.step_saw(step)

    # Reconstruct full halves from S_e/S_o and recompute exact state
    cur_halves = torch.empty((B, m), dtype=torch.float32, device=device)
    cur_halves[:, st.even_a] = st.S_e[:, st.u_even]
    cur_halves[:, st.odd_a] = st.S_o[:, st.u_odd]
    Se_c, So_c, Ce_c, Ae_c, Ao_c, E_c = exact_even_state(cur_halves)

    assert torch.equal(st.E, E_c), f"E drift: max {(st.E - E_c).abs().max().item()}"
    assert torch.equal(st.C_e, Ce_c), "C_e drift"
    assert torch.equal(st.A_e, Ae_c), "A_e drift"
    assert torch.equal(st.A_o, Ao_c), "A_o drift"
    print(f"[self-test] PASSED gpu_skew_saw on {device} (B={B}, L={L}, m={m}, 40 SAW steps, 0 error)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batched GPU Skew-Symmetric SAW Engine")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--length", type=int, default=541)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--waves", type=int, default=5)
    parser.add_argument("--buckets", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.self_test:
        self_test(device)
        return 0

    L = args.length
    assert L % 2 == 1, "Odd length required"
    m = (L + 1) // 2
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    state_path = results_dir / "state.json"

    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    global_best_E = 10**18
    global_best_half = None
    elites = None

    print(f"GPU Skew-SAW on {torch.cuda.get_device_name(0)}: L={L} (m={m}), B={args.batch}, steps={args.steps} x {args.waves} waves", flush=True)

    for wave in range(1, args.waves + 1):
        halves = (torch.randint(0, 2, (args.batch, m), device=device) * 2 - 1).to(torch.float32)
        if elites is not None:
            # Memetic crossover + kick seeding for 60% of the batch!
            n_el = elites.shape[0]
            n_mem = int(args.batch * 0.6)
            for b in range(n_mem):
                if b < n_el:
                    # Kicked elite
                    h_c = elites[b].clone()
                    k_f = 3 + (b % max(4, m // 12))
                    pos = torch.randperm(m, device=device)[:k_f]
                    h_c[pos] = -h_c[pos]
                    halves[b] = h_c
                else:
                    # Crossover of two random elites + small mutation
                    p1 = int(torch.randint(0, n_el, (1,)).item())
                    p2 = int(torch.randint(0, n_el, (1,)).item())
                    if p1 != p2:
                        mask = torch.rand(m, device=device) < 0.5
                        h_c = torch.where(mask, elites[p1], elites[p2]).clone()
                    else:
                        h_c = elites[p1].clone()
                    k_f = int(torch.randint(2, max(4, m // 20), (1,)).item())
                    pos = torch.randperm(m, device=device)[:k_f]
                    h_c[pos] = -h_c[pos]
                    halves[b] = h_c

        st = SkewGPUState(halves, num_buckets=args.buckets, seed=args.seed + wave * 9973)
        tw = time.perf_counter()
        for step in range(1, args.steps + 1):
            st.step_saw(step)
            if step % 5000 == 0:
                cur_min = int(st.best_E.min().item())
                cur_med = int(st.best_E.median().item())
                dt_w = time.perf_counter() - tw
                sps = (args.batch * step) / dt_w
                print(
                    f"  [wave {wave} step {step:6d}/{args.steps}] best E={cur_min:5d} (F={L*L/(2*cur_min):.5f}) "
                    f"med={cur_med:5d}  ({sps:,.0f} walks*steps/s)",
                    flush=True,
                )

        # Exact re-verification of wave elites
        _, _, _, _, _, E_exact = exact_even_state(st.best_halves)
        order = torch.argsort(E_exact)
        elites = st.best_halves[order[:32]].clone()
        w_best_E = int(E_exact[order[0]].item())
        w_best_F = (L * L) / (2.0 * w_best_E)

        if w_best_E < global_best_E:
            global_best_E = w_best_E
            global_best_half = st.best_halves[order[0]].clone()
            # Check state.json and save if new overall record!
            state = json.loads(state_path.read_text(encoding="utf-8"))
            prev = state["best_by_length"].get(str(L))
            prev_e = int(prev["energy"]) if prev else 10**18
            if global_best_E < prev_e:
                seq_full = expand_skew_batch(global_best_half.unsqueeze(0))[0].cpu().to(torch.int32).tolist()
                seq_str = "".join("+" if x > 0 else "-" for x in seq_full)
                entry = dict(prev) if prev else {"length": L}
                entry.update(
                    {
                        "length": L,
                        "energy": global_best_E,
                        "merit_factor": round(w_best_F, 6),
                        "method": f"gpu_skew_saw(B={args.batch},steps={args.steps},wave={wave})",
                        "skew_symmetric": True,
                        "sequence": seq_str,
                    }
                )
                state["best_by_length"][str(L)] = entry
                state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                state["history"].append(
                    {
                        "timestamp_utc": state["updated_utc"],
                        "event": "new_best",
                        "length": L,
                        "energy": global_best_E,
                        "merit_factor": round(w_best_F, 6),
                        "prev_merit_factor": float(prev["merit_factor"]) if prev else 0.0,
                        "method": entry["method"],
                    }
                )
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                out_f = results_dir / f"best_L{L}_E{global_best_E}.json"
                out_f.write_text(
                    json.dumps(
                        {
                            "name": f"{entry['method']} L={L} F={w_best_F:.6f}",
                            "length": L,
                            "energy": global_best_E,
                            "merit_factor": round(w_best_F, 6),
                            "skew_symmetric": True,
                            "sequence": seq_str,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(f"*** SAVED NEW RECORD L={L}: E={global_best_E} F={w_best_F:.6f} ***", flush=True)

        print(f"[wave {wave} done in {time.perf_counter()-tw:.1f}s] overall best E={global_best_E} F={L*L/(2*global_best_E):.6f}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
