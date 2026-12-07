#!/usr/bin/env python3
"""
Ultra-Fast 16-Core Numba SIMD Skew-Symmetric Self-Avoiding Walk (SAW) Engine for LABS.

Key algorithmic optimizations:
  1. Skew-symmetric subspace for odd L = 2*m - 1 (forces all odd C_{2k-1} == 0, halves dimension).
  2. Padded contiguous even/odd subarrays (s_e, s_o) eliminating all bounds branches inside
     the hot delta loop.
  3. O(m) incremental maintenance of the self-convolution term A_e[u], A_o[u], reducing the
     inner O(m) delta loop to a single linear dot product: sum C_e[q] * (arr[pu-q] + arr[pu+q]).
  4. True Self-Avoiding Walk (SAW) with 64-bit Zobrist hashing in an open-addressing hash table
     (lssOrel-style): never revisits a state, while allowing immediate tunneling back across ridges.
  5. Supports:
       - Deep multi-start SAW at target odd lengths (direct mode)
       - Skew-Symmetric Beam Continuation (ladder mode: grow L -> L+2 or shrink L -> L-2
         preserving 100% skew-symmetry via outer prepend/trim + top-K beam)
       - Automatic checkpointing to results/state.json & results/best_L<L>_E<E>.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
from numba import njit, prange


@njit(cache=True)
def expand_skew(half: np.ndarray) -> np.ndarray:
    m = half.shape[0]
    L = 2 * m - 1
    s = np.empty(L, dtype=np.int32)
    mid = m - 1
    s[mid] = half[mid]
    for j in range(1, m):
        val = half[mid - j]
        s[mid - j] = val
        s[mid + j] = val if (j & 1) == 0 else -val
    return s


@njit(cache=True)
def exact_energy_full(s: np.ndarray) -> int:
    L = s.shape[0]
    total = 0
    for k in range(1, L):
        ck = 0
        for i in range(L - k):
            ck += s[i] * s[i + k]
        total += ck * ck
    return total


@njit(cache=True, fastmath=False)
def skew_saw_ultra(
    init_half: np.ndarray,
    steps: int,
    seed: int,
    max_stagnation: int = 0,
) -> tuple[np.ndarray, int, int]:
    """
    Run Self-Avoiding Walk in m-bit skew-symmetric space.
    Returns (best_half, best_energy, steps_taken).
    If max_stagnation > 0, terminates early if no new best energy is found for
    max_stagnation consecutive steps (lssOrel restart criterion).
    """
    np.random.seed(seed)
    m = init_half.shape[0]
    L = 2 * m - 1
    mid = m - 1

    s = expand_skew(init_half)

    pad = m
    s_e = np.zeros(3 * m, dtype=np.int32)
    s_o = np.zeros(3 * m, dtype=np.int32)
    for i in range(m):
        s_e[pad + i] = s[2 * i]
    for i in range(m - 1):
        s_o[pad + i] = s[2 * i + 1]

    C_e = np.zeros(m, dtype=np.int32)
    energy = 0
    for q in range(1, m):
        ck = 0
        for i in range(m - q):
            ck += s_e[pad + i] * s_e[pad + i + q]
        for i in range(m - 1 - q):
            ck += s_o[pad + i] * s_o[pad + i + q]
        C_e[q] = ck
        energy += ck * ck

    A_e = np.zeros(m, dtype=np.int32)
    for u in range(m):
        pu = pad + u
        tot = 0
        for q in range(1, m):
            tot += s_e[pu - q] * s_e[pu + q]
        A_e[u] = tot

    A_o = np.zeros(m - 1, dtype=np.int32)
    for u in range(m - 1):
        pu = pad + u
        tot = 0
        for q in range(1, m):
            tot += s_o[pu - q] * s_o[pu + q]
        A_o[u] = tot

    # 64-bit Zobrist table
    zob = np.empty(m, dtype=np.uint64)
    st = np.uint64(seed * 6364136223846793005 + 1442695040888963407)
    for i in range(m):
        st ^= st >> np.uint64(12)
        st ^= st << np.uint64(25)
        st ^= st >> np.uint64(27)
        zob[i] = st * np.uint64(2685821657736338717)

    h = np.uint64(0)
    for i in range(m):
        if init_half[i] > 0:
            h ^= zob[i]

    cap = 1
    target_cap = 4 * steps
    if target_cap < 1024:
        target_cap = 1024
    while cap < target_cap:
        cap <<= 1
    mask = np.uint64(cap - 1)
    htab = np.zeros(cap, dtype=np.uint64)
    key = h | np.uint64(1)
    htab[key & mask] = key

    best_energy = energy
    best_half = init_half.copy()
    last_improve = 0
    steps_done = 0

    for step in range(1, steps + 1):
        best_a = -1
        best_delta = 2_000_000_000
        ties = 0

        for a in range(m):
            cand_h = (h ^ zob[a]) | np.uint64(1)
            sl = cand_h & mask
            vis = False
            while htab[sl] != 0:
                if htab[sl] == cand_h:
                    vis = True
                    break
                sl = (sl + np.uint64(1)) & mask
            if vis:
                continue

            u = a >> 1
            pu = pad + u
            if (a & 1) == 0:
                arr = s_e
                au = A_e[u]
                const_sq = m - 1
            else:
                arr = s_o
                au = A_o[u]
                const_sq = m - 2
            sa = arr[pu]

            if a == mid:
                dot = 0
                for q in range(1, u + 1):
                    dot += C_e[q] * arr[pu - q]
                d = -8 * sa * dot + 16 * u
            else:
                q_excl = mid - a
                dot = 0
                for q in range(1, m):
                    dot += C_e[q] * (arr[pu - q] + arr[pu + q])
                d = -8 * sa * dot + 16 * (const_sq + 2 * au)
                sr = arr[pu + q_excl]
                sl_q = arr[pu - q_excl]
                d += 8 * sa * C_e[q_excl] * sr - 16 * (2 * sl_q * sr + 1)

            if d < best_delta:
                best_delta = d
                best_a = a
                ties = 1
            elif d == best_delta:
                ties += 1
                if np.random.randint(0, ties) == 0:
                    best_a = a

        if best_a < 0:
            break

        steps_done = step
        a = best_a
        u = a >> 1
        pu = pad + u
        if (a & 1) == 0:
            arr = s_e
            A_arr = A_e
            alen = m
        else:
            arr = s_o
            A_arr = A_o
            alen = m - 1
        sa = arr[pu]

        if a == mid:
            for q in range(1, u + 1):
                C_e[q] -= 4 * sa * arr[pu - q]
            for i in range(alen):
                if i != u:
                    j = 2 * i - u
                    if 0 <= j < alen:
                        A_arr[i] -= 2 * sa * arr[pad + j]
            arr[pu] = -sa
        else:
            q_excl = mid - a
            u2 = u + q_excl
            s2 = arr[pad + u2]
            for q in range(1, m):
                C_e[q] -= 4 * sa * (arr[pu - q] + arr[pu + q])
            C_e[q_excl] += 4 * sa * s2
            for i in range(alen):
                if i != u:
                    j = 2 * i - u
                    if 0 <= j < alen:
                        A_arr[i] -= 2 * sa * arr[pad + j]
            arr[pu] = -sa
            for i in range(alen):
                if i != u2:
                    j = 2 * i - u2
                    if 0 <= j < alen:
                        A_arr[i] -= 2 * s2 * arr[pad + j]
            arr[pad + u2] = -s2

        energy += best_delta
        h ^= zob[a]
        key = h | np.uint64(1)
        sl = key & mask
        while htab[sl] != 0 and htab[sl] != key:
            sl = (sl + np.uint64(1)) & mask
        htab[sl] = key

        if energy < best_energy:
            best_energy = energy
            last_improve = step
            for i in range(m):
                if (i & 1) == 0:
                    best_half[i] = s_e[pad + (i >> 1)]
                else:
                    best_half[i] = s_o[pad + (i >> 1)]

        if max_stagnation > 0 and (step - last_improve) >= max_stagnation:
            break

    return best_half, best_energy, steps_done


@njit(parallel=True, cache=True)
def run_saw_batch(
    starts: np.ndarray,
    steps: int,
    base_seed: int,
    max_stagnation: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B, m = starts.shape
    out_h = np.empty((B, m), dtype=np.int32)
    out_e = np.empty(B, dtype=np.int64)
    out_s = np.empty(B, dtype=np.int64)
    for b in prange(B):
        bh, be, st = skew_saw_ultra(starts[b], steps, base_seed + b * 17389, max_stagnation)
        for i in range(m):
            out_h[b, i] = bh[i]
        out_e[b] = be
        out_s[b] = st
    return out_h, out_e, out_s


def save_if_improved(
    state_path: pathlib.Path,
    results_dir: pathlib.Path,
    L: int,
    seq: np.ndarray,
    energy: int,
    method: str,
) -> tuple[bool, float, float]:
    # Exact full verification before saving!
    e_exact = int(exact_energy_full(seq))
    assert e_exact == energy, f"Internal energy mismatch: {energy} vs exact {e_exact}"

    state = json.loads(state_path.read_text(encoding="utf-8"))
    key = str(L)
    f_new = (L * L) / (2.0 * energy)
    prev = state["best_by_length"].get(key)
    prev_f = float(prev["merit_factor"]) if prev else 0.0
    improved = prev is None or energy < int(prev["energy"])
    if improved:
        seq_str = "".join("+" if x > 0 else "-" for x in seq.tolist())
        entry = dict(prev) if prev else {"length": L}
        entry.update(
            {
                "length": L,
                "energy": int(energy),
                "merit_factor": round(f_new, 6),
                "method": method,
                "skew_symmetric": True,
                "sequence": seq_str,
            }
        )
        state["best_by_length"][key] = entry
        state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state["history"].append(
            {
                "timestamp_utc": state["updated_utc"],
                "event": "new_best",
                "length": L,
                "energy": int(energy),
                "merit_factor": round(f_new, 6),
                "prev_merit_factor": round(prev_f, 6),
                "method": method,
            }
        )
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        out_file = results_dir / f"best_L{L}_E{energy}.json"
        out_file.write_text(
            json.dumps(
                {
                    "name": f"{method} L={L} F={f_new:.6f}",
                    "length": L,
                    "energy": int(energy),
                    "merit_factor": round(f_new, 6),
                    "skew_symmetric": True,
                    "sequence": seq_str,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return improved, prev_f, f_new


def run_direct(args: argparse.Namespace, state_path: pathlib.Path, results_dir: pathlib.Path) -> None:
    rng = np.random.default_rng(args.seed)
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    for idx, L in enumerate(lengths):
        assert L % 2 == 1, f"Odd length required, got {L}"
        m = (L + 1) // 2
        best_E = 10**18
        best_half = None
        t0 = time.perf_counter()

        for wave in range(1, args.waves + 1):
            if args.time_limit and (time.perf_counter() - t0) >= args.time_limit:
                break
            starts = rng.choice(np.array([-1, 1], dtype=np.int32), size=(args.batch, m))
            # If we already have a good best_half, seed half the batch with kicked copies of best_half!
            if best_half is not None:
                n_kick = args.batch // 2
                for b in range(n_kick):
                    h_copy = best_half.copy()
                    k_flips = int(rng.integers(3, max(5, m // 8)))
                    pos = rng.choice(m, size=k_flips, replace=False)
                    h_copy[pos] = -h_copy[pos]
                    starts[b] = h_copy

            oh, oe, os_arr = run_saw_batch(
                starts, args.steps, args.seed + idx * 1_000_003 + wave * 99991, args.stagnation
            )
            w_best_idx = int(np.argmin(oe))
            w_best_e = int(oe[w_best_idx])
            w_best_f = (L * L) / (2.0 * w_best_e)
            total_steps = int(os_arr.sum())
            elapsed = time.perf_counter() - t0

            if w_best_e < best_E:
                best_E = w_best_e
                best_half = oh[w_best_idx].copy()
                imp, pf, nf = save_if_improved(
                    state_path, results_dir, L, expand_skew(best_half), best_E,
                    f"skew_saw_ultra(steps={args.steps},wave={wave})"
                )
                tag = " *** SAVED NEW RECORD ***" if imp else ""
                print(
                    f"[L={L} wave {wave:2d}] NEW BEST E={best_E} F={nf:.6f} (prev {pf:.6f}) "
                    f"wave_med={int(np.median(oe))} steps={total_steps:,} [{elapsed:.1f}s]{tag}",
                    flush=True,
                )
            else:
                print(
                    f"[L={L} wave {wave:2d}] wave_best E={w_best_e} F={w_best_f:.6f} "
                    f"overall E={best_E} F={(L*L)/(2*best_E):.6f} [{elapsed:.1f}s]",
                    flush=True,
                )


def run_ladder(args: argparse.Namespace, state_path: pathlib.Path, results_dir: pathlib.Path) -> None:
    """Grow skew-symmetric elites from start_L up to end_L (step +2) via outer-bit continuation."""
    rng = np.random.default_rng(args.seed)
    L_start, L_end = args.start_L, args.end_L
    assert L_start % 2 == 1 and L_end % 2 == 1 and L_start <= L_end
    beam = args.beam

    # Initialize at L_start with deep SAW
    m0 = (L_start + 1) // 2
    t0 = time.perf_counter()
    starts = rng.choice(np.array([-1, 1], dtype=np.int32), size=(args.batch, m0))
    oh, oe, _ = run_saw_batch(starts, args.steps * 2, args.seed + 11, args.stagnation)
    order = np.argsort(oe)
    elites = [oh[i].copy() for i in order[:beam]]
    elite_e = [int(oe[i]) for i in order[:beam]]
    print(
        f"[ladder start L={L_start}] best E={elite_e[0]} F={(L_start**2)/(2*elite_e[0]):.6f} "
        f"beam_worst={elite_e[-1]} [{time.perf_counter()-t0:.1f}s]",
        flush=True,
    )

    for L in range(L_start + 2, L_end + 1, 2):
        m = (L + 1) // 2
        cands: list[np.ndarray] = []
        # Exact skew-preserving outer extension: prepend +1 or -1 to half!
        # Also include perturbed outer extensions so we fill batch cleanly
        for e in elites:
            cands.append(np.concatenate(([np.int32(1)], e)))
            cands.append(np.concatenate(([np.int32(-1)], e)))
        while len(cands) < args.batch:
            base = cands[len(cands) % (2 * len(elites))].copy()
            k_flips = int(rng.integers(1, max(3, m // 25)))
            pos = rng.choice(m, size=k_flips, replace=False)
            base[pos] = -base[pos]
            cands.append(base)
        starts = np.array(cands[: args.batch], dtype=np.int32)
        oh, oe, _ = run_saw_batch(starts, args.steps, args.seed + L * 1009, args.stagnation)

        # Deduplicate elites
        order = np.argsort(oe)
        new_elites: list[np.ndarray] = []
        new_e: list[int] = []
        for idx in order:
            cand = oh[idx]
            is_dup = False
            for ex in new_elites:
                diff = int(np.sum(ex != cand))
                if diff < 3 or (m - diff) < 3:
                    is_dup = True
                    break
            if not is_dup:
                new_elites.append(cand.copy())
                new_e.append(int(oe[idx]))
                if len(new_elites) >= beam:
                    break
        elites, elite_e = new_elites, new_e
        best_F = (L * L) / (2.0 * elite_e[0])

        # Save if L is in our target range [537, 566] (or save checkpoint)
        tag = ""
        if 537 <= L <= 566:
            imp, pf, nf = save_if_improved(
                state_path, results_dir, L, expand_skew(elites[0]), elite_e[0],
                f"skew_ladder({L_start}->{L},steps={args.steps})"
            )
            if imp:
                tag = f" *** NEW BEST (prev {pf:.6f}) ***"
        if (L - L_start) % 10 == 0 or L >= 537:
            print(
                f"[ladder L={L:3d}] best E={elite_e[0]:5d} F={best_F:.6f} "
                f"beam_worst={elite_e[-1]:5d} [{time.perf_counter()-t0:.1f}s]{tag}",
                flush=True,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Ultra-Fast SIMD Skew-Symmetric SAW Engine")
    parser.add_argument("--mode", choices=["direct", "ladder"], default="direct")
    parser.add_argument("--lengths", type=str, default="541")
    parser.add_argument("--start-L", type=int, default=301)
    parser.add_argument("--end-L", type=int, default=565)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=150000)
    parser.add_argument("--stagnation", type=int, default=40000)
    parser.add_argument("--waves", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    state_path = results_dir / "state.json"

    if args.mode == "direct":
        run_direct(args, state_path, results_dir)
    else:
        run_ladder(args, state_path, results_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
