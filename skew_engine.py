#!/usr/bin/env python3
"""
16-Core Numba Skew-Symmetric Memetic Tabu Search (MTS) Engine for LABS.

For odd lengths L = 2*m - 1, restricts to the skew-symmetric subspace:
    s[m - 1 + j] = (-1)^j * s[m - 1 - j]   for j = 1 .. m - 1

This forces ALL odd autocorrelations C_{2q-1} == 0 identically, halves the
variable count to m = (L + 1) // 2, and uses an exact O(m) even-lag update:
    For variable a in [0, m - 1] and even lag k = 2*q in [2, L - 1]:
      - If a == m - 1: dC_k = -4 * s[a] * s[a - k]  (for k <= a)
      - If a <  m - 1: dC_k = -4 * s[a] * ( [a-k>=0]*s[a-k] + [a+k<L and a+k!=L-1-a]*s[a+k] )

Combines:
  - Parallel 16-core Tabu Search (steepest descent with randomized tabu tenure & aspiration)
  - Memetic Evolution (tournament selection, uniform/two-point crossover, mutation,
    diversity-preserving population replacement)
  - Automatic checkpoint saving to results/state.json and results/best_L<L>_E<E>.json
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
    """Expand half-vector of length m into skew-symmetric sequence of length L = 2*m - 1."""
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
def compute_even_C_and_E(s: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute exact even autocorrelations C_even[q] = C_{2q} for q = 1..m-1 and exact energy E."""
    L = s.shape[0]
    m = (L + 1) // 2
    C_even = np.zeros(m, dtype=np.int32)  # index q in 1..m-1 corresponds to lag k = 2*q
    energy = 0
    for q in range(1, m):
        k = 2 * q
        ck = 0
        for i in range(L - k):
            ck += s[i] * s[i + k]
        C_even[q] = ck
        energy += ck * ck
    return C_even, energy


@njit(cache=True)
def skew_flip_delta(s: np.ndarray, C_even: np.ndarray, a: int) -> int:
    """Exact energy change from flipping skew variable a in [0, m - 1]."""
    L = s.shape[0]
    m = (L + 1) // 2
    mid = m - 1
    sa = s[a]
    delta = 0
    if a == mid:
        max_q = a // 2
        for q in range(1, max_q + 1):
            k = 2 * q
            dc = -4 * sa * s[a - k]
            delta += dc * (2 * C_even[q] + dc)
    else:
        r = L - 1 - a
        for q in range(1, m):
            k = 2 * q
            acc = 0
            if a - k >= 0:
                acc += s[a - k]
            ak = a + k
            if ak < L and ak != r:
                acc += s[ak]
            if acc != 0:
                dc = -4 * sa * acc
                delta += dc * (2 * C_even[q] + dc)
    return delta


@njit(cache=True)
def apply_skew_flip(s: np.ndarray, C_even: np.ndarray, a: int) -> None:
    """Flip skew variable a in s (1 bit if center, 2 bits otherwise) and update C_even in place."""
    L = s.shape[0]
    m = (L + 1) // 2
    mid = m - 1
    sa = s[a]
    if a == mid:
        max_q = a // 2
        for q in range(1, max_q + 1):
            k = 2 * q
            C_even[q] -= 4 * sa * s[a - k]
        s[a] = -sa
    else:
        r = L - 1 - a
        for q in range(1, m):
            k = 2 * q
            acc = 0
            if a - k >= 0:
                acc += s[a - k]
            ak = a + k
            if ak < L and ak != r:
                acc += s[ak]
            if acc != 0:
                C_even[q] -= 4 * sa * acc
        s[a] = -sa
        s[r] = -s[r]


@njit(cache=True)
def skew_tabu_search(
    init_half: np.ndarray,
    steps: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Fast Tabu Search in the m-bit skew-symmetric subspace."""
    np.random.seed(seed)
    m = init_half.shape[0]
    s = expand_skew(init_half)
    C_even, energy = compute_even_C_and_E(s)

    best_energy = energy
    best_half = init_half.copy()

    t_min = max(4, m // 12)
    t_max = max(t_min + 4, m // 6)
    tabu_until = np.zeros(m, dtype=np.int32)

    for step in range(1, steps + 1):
        best_a = -1
        best_delta = 2_000_000_000
        ties = 0

        for a in range(m):
            d = skew_flip_delta(s, C_even, a)
            if tabu_until[a] > step and (energy + d >= best_energy):
                continue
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

        apply_skew_flip(s, C_even, best_a)
        energy += best_delta
        tabu_until[best_a] = step + np.random.randint(t_min, t_max + 1)

        if energy < best_energy:
            best_energy = energy
            for i in range(m):
                best_half[i] = s[i]

    return best_half, best_energy


@njit(parallel=True, cache=True)
def run_parallel_tabu_batch(
    starts: np.ndarray,
    steps: int,
    base_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Tabu Search in parallel across CPU cores for a batch of starting half-vectors."""
    B, m = starts.shape
    out_halves = np.empty((B, m), dtype=np.int32)
    out_energies = np.empty(B, dtype=np.int64)
    for b in prange(B):
        bh, be = skew_tabu_search(starts[b], steps, base_seed + b * 7919)
        for i in range(m):
            out_halves[b, i] = bh[i]
        out_energies[b] = be
    return out_halves, out_energies


def self_test() -> None:
    """Verify skew_flip_delta and apply_skew_flip against exact full-sequence brute-force energy."""
    rng = np.random.default_rng(77)
    L = 541
    m = (L + 1) // 2
    half = rng.choice(np.array([-1, 1], dtype=np.int32), size=m)
    s = expand_skew(half)

    # 1. Verify all odd autocorrelations are 0
    for k in range(1, L, 2):
        ck = int(np.dot(s[: L - k], s[k:]))
        assert ck == 0, f"Odd C_{k} = {ck} != 0!"

    C_even, E = compute_even_C_and_E(s)

    # 2. Verify skew_flip_delta for ALL m variables (including edges and center!)
    for a in [0, 1, 2, 13, 135, m - 3, m - 2, m - 1]:
        d_fast = int(skew_flip_delta(s, C_even, a))
        h2 = half.copy()
        h2[a] = -h2[a]
        s2 = expand_skew(h2)
        _, E2 = compute_even_C_and_E(s2)
        d_exact = int(E2 - E)
        assert d_fast == d_exact, f"Delta mismatch at a={a}: fast={d_fast}, exact={d_exact}"

    # 3. Verify 30 sequential flips maintain zero drift
    for _ in range(30):
        a = int(rng.integers(0, m))
        d = int(skew_flip_delta(s, C_even, a))
        apply_skew_flip(s, C_even, a)
        E += d

    C_check, E_check = compute_even_C_and_E(s)
    assert E == E_check, f"Energy drift: E={E}, exact={E_check}"
    assert np.array_equal(C_even, C_check), "C_even drift!"
    print(f"[self-test] PASSED skew_engine (L={L}, m={m}, all odd C_k==0, 30 sequential flips, 0 error)")


def make_children(
    pop: np.ndarray,
    pop_E: np.ndarray,
    n_children: int,
    rng: np.random.Generator,
    mut_rate: float = 1.5,
) -> np.ndarray:
    """Create n_children via tournament selection + uniform/2-point crossover + mutation."""
    P, m = pop.shape
    children = np.empty((n_children, m), dtype=np.int32)
    p_mut = mut_rate / m

    for c in range(n_children):
        if rng.random() < 0.12:
            # Fresh random immigrant for diversity
            children[c] = rng.choice(np.array([-1, 1], dtype=np.int32), size=m)
            continue

        # Binary tournament selection for two distinct parents
        i1, i2 = rng.integers(0, P, size=2)
        p1 = i1 if pop_E[i1] <= pop_E[i2] else i2
        j1, j2 = rng.integers(0, P, size=2)
        p2 = j1 if pop_E[j1] <= pop_E[j2] else j2

        if p1 != p2 and rng.random() < 0.85:
            if rng.random() < 0.5:
                # Uniform crossover
                mask = rng.random(m) < 0.5
                child = np.where(mask, pop[p1], pop[p2]).copy()
            else:
                # Two-point segment crossover (preserves local correlations!)
                a, b = sorted(rng.integers(0, m, size=2))
                child = pop[p1].copy()
                child[a:b] = pop[p2, a:b]
        else:
            # Perturbed clone of elite parent
            child = pop[p1].copy()

        # Mutation (at least 1 bit if clone)
        mut_mask = rng.random(m) < p_mut
        if not mut_mask.any():
            mut_mask[rng.integers(0, m)] = True
        child[mut_mask] = -child[mut_mask]
        children[c] = child

    return children


def save_if_improved(
    state_path: pathlib.Path,
    results_dir: pathlib.Path,
    L: int,
    seq: np.ndarray,
    energy: int,
    method: str,
) -> tuple[bool, float, float]:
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


def run_mts_for_length(
    L: int,
    pop_size: int,
    generations: int,
    batch_size: int,
    tabu_steps: int,
    seed: int,
    state_path: pathlib.Path,
    results_dir: pathlib.Path,
    time_limit_sec: float | None = None,
) -> tuple[np.ndarray, int]:
    assert L % 2 == 1, f"Skew-symmetric requires odd L, got {L}"
    m = (L + 1) // 2
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Initialize population with parallel tabu search from random skew starts
    init_starts = rng.choice(np.array([-1, 1], dtype=np.int32), size=(pop_size, m))
    pop, pop_E = run_parallel_tabu_batch(init_starts, tabu_steps, seed + 1)

    best_idx = int(np.argmin(pop_E))
    best_half = pop[best_idx].copy()
    best_E = int(pop_E[best_idx])
    best_F = (L * L) / (2.0 * best_E)
    print(f"[L={L} init] pop={pop_size} best E={best_E} F={best_F:.6f} med={int(np.median(pop_E))} ({time.perf_counter()-t0:.1f}s)", flush=True)

    improved, prev_f, _ = save_if_improved(
        state_path, results_dir, L, expand_skew(best_half), best_E, f"skew_mts(pop={pop_size},steps={tabu_steps})"
    )
    if improved:
        print(f"  *** SAVED NEW BEST L={L}: E={best_E} F={best_F:.6f} (prev {prev_f:.6f}) ***", flush=True)

    for gen in range(1, generations + 1):
        if time_limit_sec is not None and (time.perf_counter() - t0) >= time_limit_sec:
            print(f"[L={L}] Time limit {time_limit_sec:.0f}s reached at gen {gen - 1}.", flush=True)
            break

        children_in = make_children(pop, pop_E, batch_size, rng, mut_rate=2.0)
        children_out, children_E = run_parallel_tabu_batch(children_in, tabu_steps, seed + gen * 10007)

        # Steady-state diversity-aware replacement
        for b in range(batch_size):
            ce = int(children_E[b])
            ch = children_out[b]

            # Check if near-duplicate already in population (Hamming distance < 4, accounting for negation)
            is_dup = False
            for p_idx in range(pop_size):
                diff = int(np.sum(pop[p_idx] != ch))
                if diff < 4 or (m - diff) < 4:
                    if ce < pop_E[p_idx]:
                        pop[p_idx] = ch
                        pop_E[p_idx] = ce
                    is_dup = True
                    break
            if not is_dup:
                worst_idx = int(np.argmax(pop_E))
                if ce < pop_E[worst_idx]:
                    pop[worst_idx] = ch
                    pop_E[worst_idx] = ce

            if ce < best_E:
                best_E = ce
                best_half = ch.copy()
                best_F = (L * L) / (2.0 * best_E)
                improved, prev_f, _ = save_if_improved(
                    state_path,
                    results_dir,
                    L,
                    expand_skew(best_half),
                    best_E,
                    f"skew_mts(pop={pop_size},steps={tabu_steps},gen={gen})",
                )
                tag = " *** SAVED NEW RECORD ***" if improved else ""
                print(
                    f"  [L={L} gen {gen:3d}] new skew best E={best_E} F={best_F:.6f} ({time.perf_counter()-t0:.1f}s){tag}",
                    flush=True,
                )

        if gen % 5 == 0 or gen == generations:
            print(
                f"[L={L} gen {gen:3d}/{generations}] best E={best_E} F={best_F:.6f} "
                f"pop_med={int(np.median(pop_E))} pop_worst={int(np.max(pop_E))} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    return expand_skew(best_half), best_E


def main() -> int:
    parser = argparse.ArgumentParser(description="16-Core Numba Skew-Symmetric MTS Engine for LABS")
    parser.add_argument("--self-test", action="store_true", help="Run exactness unit test")
    parser.add_argument("--lengths", type=str, default="541", help="Comma-separated odd lengths")
    parser.add_argument("--pop", type=int, default=48, help="Population size")
    parser.add_argument("--gens", type=int, default=30, help="Memetic generations")
    parser.add_argument("--batch", type=int, default=16, help="Children evaluated in parallel per generation")
    parser.add_argument("--steps", type=int, default=1500, help="Tabu steps per child")
    parser.add_argument("--time-limit", type=float, default=None, help="Max seconds per length")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0

    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    state_path = results_dir / "state.json"

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    for idx, L in enumerate(lengths):
        run_mts_for_length(
            L=L,
            pop_size=args.pop,
            generations=args.gens,
            batch_size=args.batch,
            tabu_steps=args.steps,
            seed=args.seed + idx * 100003,
            state_path=state_path,
            results_dir=results_dir,
            time_limit_sec=args.time_limit,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
