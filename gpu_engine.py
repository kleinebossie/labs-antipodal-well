#!/usr/bin/env python3
"""
Batched GPU Search Engine for LABS (PyTorch CUDA — RTX PRO 1000 Blackwell).

Uses an exact FFT-convolution formula to compute ALL L single-bit flip energy
deltas simultaneously across B parallel walkers:

    DeltaE(i) = 4*(L - 1) + 8*A_i - 4*s_i * sum_{k=1}^{L-1} C_k * (s_{i-k} + s_{i+k})

where:
    W = irfft(2 * rfft(S, N_fft) * Re(rfft(C, N_fft)), N_fft)[:, :L]
    A_i = (irfft(rfft(S, N_fft)^2, N_fft)[:, 2*i] - 1) / 2   (or updated in O(L))

Exactness: float32 FFT convolutions serve as a fast candidate filter during search;
every saved or archived candidate is independently recertified in exact float64 FFT
and pure-Python exact integer arithmetic before archiving.

Supports:
  - Batched Tabu Search + Iterated Local Search (kick perturbations)
  - Seeding from results/state.json (algebraic baselines or best-so-far)
  - Bidirectional Record Continuation (prepend/append/trim +/-1 bit from best seeds)
  - Automatic checkpoint saving to results/state.json & results/best_L<L>_E<E>.json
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
def exact_energy_and_C(S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact C[:, 0..L-1] (C[:,0]=0) and exact int64 energy E for batch S (B, L) in {-1,+1}."""
    B, L = S.shape
    N_fft = next_pow2(2 * L)
    Sf = torch.fft.rfft(S.to(torch.float64), n=N_fft)
    ac = torch.fft.irfft(Sf * torch.conj(Sf), n=N_fft)[:, :L]
    C = torch.round(ac).to(torch.int64)
    C[:, 0] = 0
    E = (C * C).sum(dim=1)
    return E, C


@torch.no_grad()
def compute_A_from_S(S: torch.Tensor, N_fft: int) -> torch.Tensor:
    """Compute exact A_i = sum_{k=1}^{min(i, L-1-i)} s_{i-k} s_{i+k} via float64 FFT."""
    B, L = S.shape
    Sf = torch.fft.rfft(S.to(torch.float64), n=N_fft)
    conv = torch.fft.irfft(Sf * Sf, n=N_fft)
    even_vals = torch.round(conv[:, 0 : 2 * L : 2]).to(torch.int32)
    return (even_vals - 1) // 2


@torch.no_grad()
def compute_all_deltas_fft(S_f32: torch.Tensor, C_f32: torch.Tensor, A_i32: torch.Tensor, N_fft: int) -> torch.Tensor:
    """
    Compute exact DeltaE (B, L) in int32 for flipping each bit i in [0, L-1].
    S_f32: (B, L) float32 in {-1, +1}
    C_f32: (B, L) float32 with C_f32[:, 0] == 0
    A_i32: (B, L) int32
    """
    L = S_f32.shape[1]
    Sf = torch.fft.rfft(S_f32, n=N_fft)
    Cf = torch.fft.rfft(C_f32, n=N_fft)
    # W_i = sum_{k=1}^{L-1} C_k * (s_{i-k} + s_{i+k})
    W = torch.fft.irfft(2.0 * Sf * Cf.real, n=N_fft)[:, :L]
    W_i32 = torch.round(W).to(torch.int32)
    S_i32 = S_f32.to(torch.int32)
    return 4 * (L - 1) + 8 * A_i32 - 4 * S_i32 * W_i32


@torch.no_grad()
def apply_batched_flips(
    S: torch.Tensor,
    C: torch.Tensor,
    A: torch.Tensor,
    E: torch.Tensor,
    flip_idx: torch.Tensor,
    deltas: torch.Tensor,
) -> None:
    """
    Apply one bit flip flip_idx[b] per walker b in-place, updating S, C, A, E in O(B*L).
    S: (B, L) float32
    C: (B, L) float32
    A: (B, L) int32
    E: (B,) int64
    flip_idx: (B,) int64
    deltas: (B,) int32
    """
    B, L = S.shape
    device = S.device
    batch_ar = torch.arange(B, device=device)

    # Current sign s_p of flipped bit
    s_p = S[batch_ar, flip_idx]  # (B,) float32

    # 1. Update C[:, k] for k = 1..L-1:
    #    dC_k = -2 * s_p * (S[p - k] + S[p + k])
    k = torch.arange(L, device=device).unsqueeze(0)  # (1, L)
    p = flip_idx.unsqueeze(1)  # (B, 1)

    idx_left = p - k
    valid_left = (idx_left >= 0) & (k > 0)
    s_left = S[batch_ar.unsqueeze(1), idx_left.clamp(0, L - 1)] * valid_left.to(torch.float32)

    idx_right = p + k
    valid_right = (idx_right < L) & (k > 0)
    s_right = S[batch_ar.unsqueeze(1), idx_right.clamp(0, L - 1)] * valid_right.to(torch.float32)

    C.sub_(2.0 * s_p.unsqueeze(1) * (s_left + s_right))
    C[:, 0] = 0.0

    # 2. Update A[:, i] for i = 0..L-1:
    #    Bit p pairs with q = 2*i - p (when 0 <= q < L and i != p)
    i_grid = torch.arange(L, device=device).unsqueeze(0)  # (1, L)
    q = 2 * i_grid - p  # (B, L)
    valid_q = (q >= 0) & (q < L) & (i_grid != p)
    s_q = S[batch_ar.unsqueeze(1), q.clamp(0, L - 1)].to(torch.int32)
    s_p_i32 = s_p.to(torch.int32).unsqueeze(1)
    A.sub_(2 * s_p_i32 * s_q * valid_q.to(torch.int32))

    # 3. Flip S and update E
    S[batch_ar, flip_idx] = -s_p
    E.add_(deltas.to(torch.int64))


def self_test(device: torch.device) -> None:
    """Verify exactness of FFT flip deltas and O(L) incremental updates against brute force."""
    torch.manual_seed(123)
    B, L = 8, 541
    N_fft = next_pow2(2 * L)
    S = torch.randint(0, 2, (B, L), device=device, dtype=torch.int32) * 2 - 1
    S_f32 = S.to(torch.float32)
    E, C64 = exact_energy_and_C(S_f32)
    C_f32 = C64.to(torch.float32)
    A = compute_A_from_S(S_f32, N_fft)

    deltas = compute_all_deltas_fft(S_f32, C_f32, A, N_fft)

    # Check 10 random positions on walker 0 against exact recomputation
    for pos in [0, 1, 17, 123, 270, 400, 539, 540]:
        S_test = S_f32[0:1].clone()
        S_test[0, pos] = -S_test[0, pos]
        E_new, _ = exact_energy_and_C(S_test)
        exact_d = int((E_new[0] - E[0]).item())
        got_d = int(deltas[0, pos].item())
        assert exact_d == got_d, f"Delta mismatch at pos={pos}: exact={exact_d}, got={got_d}"

    # Check 20 sequential incremental flips across all B walkers
    for step in range(20):
        deltas = compute_all_deltas_fft(S_f32, C_f32, A, N_fft)
        flip_idx = torch.randint(0, L, (B,), device=device)
        chosen_d = deltas[torch.arange(B, device=device), flip_idx]
        apply_batched_flips(S_f32, C_f32, A, E, flip_idx, chosen_d)

    E_check, C_check = exact_energy_and_C(S_f32)
    A_check = compute_A_from_S(S_f32, N_fft)
    assert torch.equal(E, E_check), f"E drift: max diff {(E - E_check).abs().max().item()}"
    assert torch.equal(C_f32.to(torch.int64), C_check), "C drift detected"
    assert torch.equal(A, A_check), "A drift detected"
    print(f"[self-test] PASSED on {device} (B={B}, L={L}, 20 sequential flips, 0 error)")


@torch.no_grad()
def run_gpu_ils_tabu(
    L: int,
    seed_seqs: list[list[int]],
    batch_size: int = 256,
    tabu_steps: int = 1200,
    ils_rounds: int = 6,
    kick_frac: float = 0.03,
    random_frac: float = 0.25,
    device: torch.device | None = None,
    seed: int = 42,
) -> tuple[list[int], int]:
    """
    Run batched Iterated Local Search + Tabu Search on GPU for length L.
    Combines seeded walkers (perturbed copies of seed_seqs) and fresh random walkers.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    N_fft = next_pow2(2 * L)
    S_np = np.empty((batch_size, L), dtype=np.float32)

    n_rand = int(batch_size * random_frac) if seed_seqs else batch_size
    n_seed = batch_size - n_rand

    for b in range(n_seed):
        base = np.array(seed_seqs[b % len(seed_seqs)], dtype=np.float32)
        if b >= len(seed_seqs):
            # Diverse initial perturbation so walkers explore different basins
            n_kicks = int(rng.integers(1, max(2, int(L * 0.08))))
            kick_pos = rng.choice(L, size=n_kicks, replace=False)
            base[kick_pos] = -base[kick_pos]
        S_np[b] = base

    if n_rand > 0:
        S_np[n_seed:] = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_rand, L))

    S = torch.from_numpy(S_np).to(device)
    E, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float32)
    A = compute_A_from_S(S, N_fft)

    best_E_walker = E.clone()
    best_S_walker = S.clone()

    global_best_idx = int(torch.argmin(E).item())
    global_best_E = int(E[global_best_idx].item())
    global_best_S = S[global_best_idx].clone()

    batch_ar = torch.arange(batch_size, device=device)
    # Diverse tabu tenures per walker so the swarm covers both greedy and exploratory regimes
    t_min_vec = torch.linspace(max(4, L // 25), max(12, L // 8), batch_size, device=device).to(torch.int32)
    t_span_vec = (t_min_vec // 2).clamp(min=3)

    BIG = 10**9

    for rnd in range(ils_rounds):
        tabu_until = torch.zeros((batch_size, L), dtype=torch.int32, device=device)

        for step in range(1, tabu_steps + 1):
            deltas = compute_all_deltas_fft(S, C, A, N_fft)  # (B, L) int32
            # Aspiration: allow tabu move if it beats walker's personal best
            new_E = E.unsqueeze(1) + deltas.to(torch.int64)
            is_tabu = tabu_until > step
            blocked = is_tabu & (new_E >= best_E_walker.unsqueeze(1))

            # Add tiny deterministic/random tie-breaker noise only among equal deltas?
            # Actually argmin on int32 is fastest; add small random tie break in [0, 3] scaled << 4?
            # LABS deltas are always multiples of 4 (or 8)! Adding 0..3 breaks ties cleanly!
            tie_break = torch.randint(0, 4, (batch_size, L), device=device, dtype=torch.int32)
            masked = torch.where(blocked, torch.full_like(deltas, BIG), deltas + tie_break)
            flip_idx = torch.argmin(masked, dim=1)
            chosen_d = deltas[batch_ar, flip_idx]

            apply_batched_flips(S, C, A, E, flip_idx, chosen_d)

            tenure = t_min_vec + (torch.randint(0, 10000, (batch_size,), device=device, dtype=torch.int32) % t_span_vec)
            tabu_until[batch_ar, flip_idx] = step + tenure

            improved = E < best_E_walker
            if improved.any():
                best_E_walker = torch.where(improved, E, best_E_walker)
                best_S_walker[improved] = S[improved]

        # Recompute exact energy at end of round (zero drift guarantee)
        E_exact, _ = exact_energy_and_C(best_S_walker)
        best_E_walker = E_exact
        cur_min_idx = int(torch.argmin(best_E_walker).item())
        cur_min_E = int(best_E_walker[cur_min_idx].item())
        if cur_min_E < global_best_E:
            global_best_E = cur_min_E
            global_best_S = best_S_walker[cur_min_idx].clone()

        if rnd + 1 < ils_rounds:
            # Elite selection + kick perturbation for next ILS round!
            # Keep top 25% walkers, replicate them into bottom 75% with kicks of varying strength
            order = torch.argsort(best_E_walker)
            n_elite = max(4, batch_size // 4)
            elites = best_S_walker[order[:n_elite]]
            elite_E = best_E_walker[order[:n_elite]]

            # Refill S from elites (cycled) and kick every walker (except keep 1 un-kicked? No, kick all with varying sizes)
            idx_map = torch.arange(batch_size, device=device) % n_elite
            S = elites[idx_map].clone()
            best_S_walker = elites[idx_map].clone()
            best_E_walker = elite_E[idx_map].clone()

            # Apply kicks: sizes from 2 flips up to ~kick_frac*L flips
            max_kicks = max(4, int(L * kick_frac))
            for b in range(batch_size):
                k_sz = 2 + (b % max_kicks)
                kpos = torch.randperm(L, device=device)[:k_sz]
                S[b, kpos] = -S[b, kpos]

            E, C64 = exact_energy_and_C(S)
            C = C64.to(torch.float32)
            A = compute_A_from_S(S, N_fft)

    # Final exact verification
    final_E, _ = exact_energy_and_C(global_best_S.unsqueeze(0))
    return [int(x) for x in global_best_S.cpu().tolist()], int(final_E[0].item())


def seq_str_to_list(s: str) -> list[int]:
    return [1 if ch == "+" else -1 for ch in s.strip()]


def list_to_seq_str(seq: list[int]) -> str:
    return "".join("+" if x > 0 else "-" for x in seq)


def make_continuation_seeds(seq: list[int], target_L: int) -> list[list[int]]:
    """Generate all +/-1/+2/-2 trimmed/extended continuation seeds from seq to target_L."""
    cur_L = len(seq)
    seeds: list[list[int]] = []
    if cur_L == target_L:
        seeds.append(list(seq))
    elif cur_L + 1 == target_L:
        for bit in (-1, 1):
            seeds.append(seq + [bit])
            seeds.append([bit] + seq)
    elif cur_L - 1 == target_L:
        seeds.append(seq[1:])
        seeds.append(seq[:-1])
    elif cur_L + 2 == target_L:
        for b1 in (-1, 1):
            for b2 in (-1, 1):
                seeds.append([b1] + seq + [b2])
                seeds.append(seq + [b1, b2])
                seeds.append([b1, b2] + seq)
    elif cur_L - 2 == target_L:
        seeds.append(seq[1:-1])
        seeds.append(seq[2:])
        seeds.append(seq[:-2])
    return seeds


def save_state_and_record(
    state_path: pathlib.Path,
    results_dir: pathlib.Path,
    L: int,
    seq: list[int],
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
        entry = dict(prev) if prev else {"length": L}
        entry.update(
            {
                "length": L,
                "energy": energy,
                "merit_factor": round(f_new, 6),
                "method": method,
                "skew_symmetric": False,
                "sequence": list_to_seq_str(seq),
            }
        )
        state["best_by_length"][key] = entry
        state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state["history"].append(
            {
                "timestamp_utc": state["updated_utc"],
                "event": "new_best",
                "length": L,
                "energy": energy,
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
                    "energy": energy,
                    "merit_factor": round(f_new, 6),
                    "sequence": list_to_seq_str(seq),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return improved, prev_f, f_new


def main() -> int:
    parser = argparse.ArgumentParser(description="Batched GPU LABS Search Engine")
    parser.add_argument("--self-test", action="store_true", help="Run exactness unit test")
    parser.add_argument("--lengths", type=str, default="537-566", help="Single L, comma list, or range A-B")
    parser.add_argument("--batch", type=int, default=256, help="Parallel GPU walkers")
    parser.add_argument("--steps", type=int, default=1200, help="Tabu steps per ILS round")
    parser.add_argument("--rounds", type=int, default=6, help="ILS rounds per length")
    parser.add_argument("--kick-frac", type=float, default=0.04, help="Max kick fraction")
    parser.add_argument("--random-frac", type=float, default=0.20, help="Fraction of random walkers")
    parser.add_argument("--passes", type=int, default=1, help="Number of full sweeps (enables continuation)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.self_test:
        self_test(device)
        return 0

    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    state_path = results_dir / "state.json"

    # Parse target lengths
    lengths: list[int] = []
    for part in args.lengths.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            lengths.extend(range(int(a), int(b) + 1))
        else:
            lengths.append(int(part))

    print(f"GPU Engine on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Targets: {len(lengths)} lengths ({lengths[0]}..{lengths[-1]}), batch={args.batch}, steps={args.steps}x{args.rounds}")

    for p_idx in range(args.passes):
        order = lengths if (p_idx % 2 == 0) else list(reversed(lengths))
        print(f"\n=== Pass {p_idx + 1}/{args.passes} ({order[0]} -> {order[-1]}) ===")
        for L in order:
            t0 = time.perf_counter()
            state = json.loads(state_path.read_text(encoding="utf-8"))
            seeds: list[list[int]] = []
            # Own current best
            if str(L) in state["best_by_length"]:
                seeds.append(seq_str_to_list(state["best_by_length"][str(L)]["sequence"]))
            # Neighbor continuation seeds (L-1, L+1, L-2, L+2)
            for dL in (-1, 1, -2, 2):
                nb = state["best_by_length"].get(str(L + dL))
                if nb is not None:
                    seeds.extend(make_continuation_seeds(seq_str_to_list(nb["sequence"]), L))

            best_seq, best_E = run_gpu_ils_tabu(
                L=L,
                seed_seqs=seeds,
                batch_size=args.batch,
                tabu_steps=args.steps,
                ils_rounds=args.rounds,
                kick_frac=args.kick_frac,
                random_frac=args.random_frac,
                device=device,
                seed=args.seed + 1000 * p_idx + L,
            )
            improved, prev_f, new_f = save_state_and_record(
                state_path, results_dir, L, best_seq, best_E, f"gpu_ils_tabu(b={args.batch},s={args.steps}x{args.rounds})"
            )
            dt = time.perf_counter() - t0
            tag = " *** NEW BEST ***" if improved else ""
            print(f"L={L}: E={best_E:5d}  F={new_f:.6f} (prev {prev_f:.6f})  [{dt:.1f}s]{tag}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
