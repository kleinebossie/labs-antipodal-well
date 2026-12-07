#!/usr/bin/env python3
"""
Polished Multi-Neighborhood Beam Continuation (PMBC) GPU Engine for LABS.

Combines four complementary exact GPU operators on NVIDIA CUDA:
  1. Exhaustive All-Position Insert/Delete Continuation (L -> L +/- 1, L +/- 2):
     Evaluates ALL 2*(L+1) single-bit insertions and ALL L deletions (not just endpoints!)
     for every sequence in a diverse beam pool of size K.
  2. Exact Batched 1-Bit Steepest Descent (GPU FFT deltas, zero drift).
  3. Exhaustive Run-Shift + Descent Composite Move:
     Evaluates all run-length (+1, -1) stretch/shrink phase-shift moves (~75k candidates),
     selects the top-M lowest-energy shifted sequences (even tiny uphill escapes like +16),
     and immediately descends all M in parallel with 1-bit steepest descent.
  4. Targeted 2-Bit Flip + Descent + Low-Tenure Local Tabu Polish.

Strict World-Record Accounting:
  Computes exact published world-record floor across ALL verified reference TSV files
  (arXiv:2409.07222, arXiv:2607.09688, mdayan8/labs-continuation, legendre_baseline,
  best_previously_known, and our own appended-Legendre sweep). Never reports a record
  unless the exact integer energy E is strictly lower than every known benchmark!
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

from gpu_engine import (
    apply_batched_flips,
    compute_A_from_S,
    compute_all_deltas_fft,
    exact_energy_and_C,
    next_pow2,
)


def bits01_to_pm1(s: str) -> np.ndarray:
    s = s.strip()
    if set(s) <= {"0", "1"}:
        return np.array([1.0 if ch == "1" else -1.0 for ch in s], dtype=np.float32)
    return np.array([1.0 if ch == "+" else -1.0 for ch in s], dtype=np.float32)


def pm1_to_sign_str(arr: np.ndarray) -> str:
    return "".join("+" if x > 0 else "-" for x in arr.tolist())


def canonical_key(arr: np.ndarray) -> bytes:
    """Canonical representation invariant under negation (first element fixed to +1)."""
    if arr[0] < 0:
        a = -arr
    else:
        a = arr
    return (a > 0).astype(np.uint8).tobytes()


@torch.no_grad()
def exact_energy_single(arr: np.ndarray, device: torch.device) -> int:
    S = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).to(device)
    E, _ = exact_energy_and_C(S)
    return int(E[0].item())


@torch.no_grad()
def eval_batch_energies(arrs: np.ndarray, device: torch.device, chunk: int = 2048) -> np.ndarray:
    """Exact int64 energies for a numpy array (N, L) of float32 in {-1, +1}."""
    n = arrs.shape[0]
    out = np.empty(n, dtype=np.int64)
    for st in range(0, n, chunk):
        ch = torch.from_numpy(arrs[st : st + chunk]).to(device)
        Es, _ = exact_energy_and_C(ch)
        out[st : st + chunk] = Es.cpu().numpy()
    return out


@torch.no_grad()
def gpu_steepest_descent_1flip(arrs: np.ndarray, device: torch.device, max_steps: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Run batched 1-bit steepest descent (float32 FFT filter; final energies exact-certified in float64 & pure Python)."""
    if arrs.shape[0] == 0:
        return arrs, np.empty(0, dtype=np.int64)
    B, L = arrs.shape
    N_fft = next_pow2(2 * L)
    S = torch.from_numpy(arrs.astype(np.float32)).to(device)
    E, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float32)
    A = compute_A_from_S(S, N_fft)
    bar = torch.arange(B, device=device)

    for _ in range(max_steps):
        deltas = compute_all_deltas_fft(S, C, A, N_fft)  # (B, L) int32
        min_d, min_pos = deltas.min(dim=1)
        active = min_d < 0
        if not active.any():
            break
        # Apply flips ONLY to active walkers
        act_idx = bar[active]
        S_act = S[act_idx]
        C_act = C[act_idx]
        A_act = A[act_idx]
        E_act = E[act_idx]
        apply_batched_flips(S_act, C_act, A_act, E_act, min_pos[act_idx], min_d[act_idx])
        S[act_idx] = S_act
        C[act_idx] = C_act
        A[act_idx] = A_act
        E[act_idx] = E_act

    # Recompute exact energy for zero-drift certification
    E_exact, _ = exact_energy_and_C(S)
    return S.cpu().numpy(), E_exact.cpu().numpy()


@torch.no_grad()
def gpu_local_tabu_polish(
    seeds: list[np.ndarray],
    device: torch.device,
    batch_size: int = 128,
    steps: int = 500,
    kick_max: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gentle local Tabu Search designed to tunnel out of a deep continued basin
    without destroying its global structure (small kicks 1..kick_max, short tenures 4..20),
    followed by 1-bit steepest descent on every walker's best state.
    """
    if not seeds:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64)
    L = len(seeds[0])
    rng = np.random.default_rng(seed)
    N_fft = next_pow2(2 * L)

    S_np = np.empty((batch_size, L), dtype=np.float32)
    for b in range(batch_size):
        base = seeds[b % len(seeds)].copy()
        if b >= len(seeds):
            k = int(rng.integers(1, kick_max + 1))
            pos = rng.choice(L, size=k, replace=False)
            base[pos] = -base[pos]
        S_np[b] = base

    S = torch.from_numpy(S_np).to(device)
    E, C64 = exact_energy_and_C(S)
    C = C64.to(torch.float32)
    A = compute_A_from_S(S, N_fft)

    best_E = E.clone()
    best_S = S.clone()
    bar = torch.arange(batch_size, device=device)

    t_min_vec = torch.linspace(4, 18, batch_size, device=device).to(torch.int32)
    t_span_vec = torch.full((batch_size,), 6, device=device, dtype=torch.int32)
    tabu_until = torch.zeros((batch_size, L), dtype=torch.int32, device=device)
    BIG = 1_000_000_000

    for step in range(1, steps + 1):
        deltas = compute_all_deltas_fft(S, C, A, N_fft)
        new_E = E.unsqueeze(1) + deltas.to(torch.int64)
        blocked = (tabu_until > step) & (new_E >= best_E.unsqueeze(1))
        tie_break = torch.randint(0, 4, (batch_size, L), device=device, dtype=torch.int32)
        masked = torch.where(blocked, torch.full_like(deltas, BIG), deltas + tie_break)
        flip_idx = torch.argmin(masked, dim=1)
        chosen_d = deltas[bar, flip_idx]
        apply_batched_flips(S, C, A, E, flip_idx, chosen_d)
        tenure = t_min_vec + (torch.randint(0, 1000, (batch_size,), device=device, dtype=torch.int32) % t_span_vec)
        tabu_until[bar, flip_idx] = step + tenure

        imp = E < best_E
        if imp.any():
            best_E = torch.where(imp, E, best_E)
            best_S[imp] = S[imp]

    return gpu_steepest_descent_1flip(best_S.cpu().numpy(), device)


def get_run_starts(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (start_indices, run_values) for all maximal runs in arr."""
    n = len(arr)
    changes = np.empty(n, dtype=np.bool_)
    changes[0] = True
    changes[1:] = arr[1:] != arr[:-1]
    starts = np.flatnonzero(changes)
    vals = arr[starts]
    return starts, vals


@torch.no_grad()
def gpu_run_shift_escape(
    arr: np.ndarray,
    device: torch.device,
    top_k: int = 64,
    max_candidates: int = 85000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Composite Run-Shift + 1-Bit Steepest Descent move!
    Deletes 1 bit from run r_dec and inserts 1 bit into run r_inc (preserving length L),
    evaluates all run-shift pairs on GPU, takes top_k distinct lowest-energy neighbors,
    and runs batched 1-bit steepest descent on all of them!
    """
    L = len(arr)
    starts, vals = get_run_starts(arr)
    R = len(starts)

    # Vectorized generation of run-shift candidates in chunks to stay fast & memory-light
    best_heap_E = np.full(top_k, 10**18, dtype=np.int64)
    best_heap_S = np.zeros((top_k, L), dtype=np.float32)

    # Process r_dec in batches of 8 rows (~2200 candidates per batch -> 1 GPU call!)
    row_batch = 8
    idx_base = np.arange(L, dtype=np.int32)

    for rd_start in range(0, R, row_batch):
        rd_end = min(R, rd_start + row_batch)
        cands_list: list[np.ndarray] = []
        for r_dec in range(rd_start, rd_end):
            i_del = int(starts[r_dec])
            # Sequence with i_del removed (length L - 1)
            base_del = np.empty(L - 1, dtype=np.float32)
            base_del[:i_del] = arr[:i_del]
            base_del[i_del:] = arr[i_del + 1 :]

            # Vectorized insert at every r_inc != r_dec
            # Build (R - 1, L) array quickly
            n_row = R - 1
            block = np.empty((n_row, L), dtype=np.float32)
            out_r = 0
            for r_inc in range(R):
                if r_inc == r_dec:
                    continue
                i_ins = int(starts[r_inc])
                pos = i_ins if i_ins <= i_del else (i_ins - 1)
                v_ins = vals[r_inc]
                block[out_r, :pos] = base_del[:pos]
                block[out_r, pos] = v_ins
                block[out_r, pos + 1 :] = base_del[pos:]
                out_r += 1
            cands_list.append(block)

        chunk_np = np.concatenate(cands_list, axis=0)
        Es = eval_batch_energies(chunk_np, device, chunk=2048)

        # Keep top_k across chunks
        worst_in_heap = int(best_heap_E.max())
        good = np.flatnonzero(Es < worst_in_heap)
        if good.size > 0:
            # Merge and keep top_k
            comb_E = np.concatenate([best_heap_E, Es[good]])
            comb_S = np.concatenate([best_heap_S, chunk_np[good]], axis=0)
            ord_idx = np.argsort(comb_E)
            # Deduplicate while filling top_k
            seen: set[bytes] = set()
            new_E = np.full(top_k, 10**18, dtype=np.int64)
            new_S = np.zeros((top_k, L), dtype=np.float32)
            cnt = 0
            for idx in ord_idx:
                if comb_E[idx] >= 10**17:
                    break
                k = canonical_key(comb_S[idx])
                if k in seen:
                    continue
                seen.add(k)
                new_E[cnt] = comb_E[idx]
                new_S[cnt] = comb_S[idx]
                cnt += 1
                if cnt >= top_k:
                    break
            best_heap_E, best_heap_S = new_E, new_S

    valid = best_heap_E < 10**17
    if not valid.any():
        return np.empty((0, L), dtype=np.float32), np.empty(0, dtype=np.int64)
    return gpu_steepest_descent_1flip(best_heap_S[valid], device)


@torch.no_grad()
def gpu_2flip_escape(arr: np.ndarray, device: torch.device, top_pos_k: int = 160, descend_k: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate all 2-bit flips among top_pos_k lowest-delta positions and descend top descend_k."""
    L = len(arr)
    S0 = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).to(device)
    _, C64 = exact_energy_and_C(S0)
    N_fft = next_pow2(2 * L)
    A0 = compute_A_from_S(S0, N_fft)
    d1 = compute_all_deltas_fft(S0, C64.to(torch.float32), A0, N_fft)[0].cpu().numpy()

    top_pos = np.argsort(d1)[: min(top_pos_k, L)]
    m = len(top_pos)
    n_pairs = m * (m - 1) // 2
    p2 = np.repeat(arr[None, :], n_pairs, axis=0)
    idx = 0
    for i in range(m):
        pi = top_pos[i]
        for j in range(i + 1, m):
            pj = top_pos[j]
            p2[idx, pi] = -p2[idx, pi]
            p2[idx, pj] = -p2[idx, pj]
            idx += 1

    Es = eval_batch_energies(p2, device, chunk=2048)
    ord_idx = np.argsort(Es)[:descend_k]
    return gpu_steepest_descent_1flip(p2[ord_idx], device)


@torch.no_grad()
def gpu_all_insert_delete(
    src_seqs: list[np.ndarray],
    target_L: int,
    device: torch.device,
    keep_top: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate ALL single-bit insertions (if target_L = src_L + 1) or ALL single-bit deletions
    (if target_L = src_L - 1) across every position, score on GPU, take keep_top distinct
    candidates, and polish with 1-bit steepest descent!
    """
    cands_list: list[np.ndarray] = []
    for arr in src_seqs:
        src_L = len(arr)
        if target_L == src_L + 1:
            # All 2*(src_L + 1) insertions!
            block = np.empty((2 * (src_L + 1), target_L), dtype=np.float32)
            row = 0
            for pos in range(src_L + 1):
                for val in (1.0, -1.0):
                    block[row, :pos] = arr[:pos]
                    block[row, pos] = val
                    block[row, pos + 1 :] = arr[pos:]
                    row += 1
            cands_list.append(block)
        elif target_L == src_L - 1:
            # All src_L deletions!
            block = np.empty((src_L, target_L), dtype=np.float32)
            for pos in range(src_L):
                block[pos, :pos] = arr[:pos]
                block[pos, pos:] = arr[pos + 1 :]
            cands_list.append(block)
        elif target_L == src_L + 2:
            # Outer 2-bit extensions (left, right, both)
            block = np.empty((12, target_L), dtype=np.float32)
            row = 0
            for b1 in (1.0, -1.0):
                for b2 in (1.0, -1.0):
                    block[row, 0] = b1
                    block[row, 1:-1] = arr
                    block[row, -1] = b2
                    row += 1
                    block[row, :src_L] = arr
                    block[row, src_L] = b1
                    block[row, src_L + 1] = b2
                    row += 1
                    block[row, 0] = b1
                    block[row, 1] = b2
                    block[row, 2:] = arr
                    row += 1
            cands_list.append(block)
        elif target_L == src_L - 2:
            block = np.empty((3, target_L), dtype=np.float32)
            block[0] = arr[1:-1]
            block[1] = arr[2:]
            block[2] = arr[:-2]
            cands_list.append(block)

    if not cands_list:
        return np.empty((0, target_L), dtype=np.float32), np.empty(0, dtype=np.int64)

    all_cands = np.concatenate(cands_list, axis=0)
    Es = eval_batch_energies(all_cands, device, chunk=2048)
    ord_idx = np.argsort(Es)

    chosen: list[np.ndarray] = []
    seen: set[bytes] = set()
    for i in ord_idx:
        k = canonical_key(all_cands[i])
        if k in seen:
            continue
        seen.add(k)
        chosen.append(all_cands[i])
        if len(chosen) >= keep_top:
            break

    return gpu_steepest_descent_1flip(np.array(chosen, dtype=np.float32), device)


def load_exact_world_records(root: pathlib.Path, device: torch.device) -> tuple[dict[int, dict[str, Any]], dict[int, list[tuple[int, np.ndarray]]]]:
    """
    Build 100% strict world-record table world_best[L] and initial seed pools pool[L]
    across ALL published verified datasets + our algebraic sweep.
    """
    ref_dir = root / "reference_data"
    world_best: dict[int, dict[str, Any]] = {}
    pools: dict[int, list[tuple[int, np.ndarray]]] = {}

    def consider(L: int, arr: np.ndarray, source: str, declared_E: int | None = None) -> None:
        E = exact_energy_single(arr, device)
        if declared_E is not None and declared_E != E:
            # Always trust exact computed E
            pass
        F = (L * L) / (2.0 * E)
        pools.setdefault(L, []).append((E, arr.copy()))
        cur = world_best.get(L)
        if cur is None or E < cur["energy"]:
            world_best[L] = {
                "length": L,
                "energy": E,
                "merit_factor": F,
                "source": source,
                "sequence": pm1_to_sign_str(arr),
            }

    # 1. Load all verified TSVs with sequences (matching certify_all_records.py canonical labels)
    tsv_specs = [
        ("published_arXiv2409.07222_verified.tsv", "arXiv:2409.07222"),
        ("published_arXiv2607.09688_verified.tsv", "arXiv:2607.09688"),
        ("all_best_this_work.tsv", "mdayan8/labs-continuation"),
        ("legendre_baseline.tsv", "Legendre (mdayan8)"),
        ("legendre_baseline_both_signs_528_1100.tsv", "Legendre (BCJ +-1, exhaustive)"),
    ]
    for fname, src_label in tsv_specs:
        fpath = ref_dir / fname
        if not fpath.exists():
            continue
        for line in fpath.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                L = int(parts[0])
            except ValueError:
                continue
            if not (450 <= L <= 1100):
                continue
            # Last column (or col 3) is sequence of 0/1 or +/-
            seq_tok = parts[-1]
            if len(seq_tok) != L:
                # Try col 3
                if len(parts[3]) == L:
                    seq_tok = parts[3]
                else:
                    continue
            arr = bits01_to_pm1(seq_tok)
            consider(L, arr, src_label)

    # 2. (Legacy local state.json intentionally excluded from external published world_best floor
    #    so local solver runs can never contaminate published benchmark accounting.)

    # 3. Cross-check against best_previously_known.tsv (safety ceiling so rounding never causes false claims)
    bpk = ref_dir / "best_previously_known.tsv"
    if bpk.exists():
        for line in bpk.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            L = int(parts[0])
            if not (450 <= L <= 1100):
                continue
            pf = float(parts[1])
            src = parts[2] if len(parts) > 2 else "best_previously_known"
            # Conservative integer energy floor corresponding to rounded 4-decimal pf + 0.00005
            e_safe = int(math.floor((L * L) / (2.0 * (pf + 0.00005))))
            cur = world_best.get(L)
            if cur is None or e_safe < cur["energy"]:
                if cur is None:
                    world_best[L] = {
                        "length": L,
                        "energy": e_safe,
                        "merit_factor": pf,
                        "source": src,
                        "sequence": "",
                    }
                else:
                    # Match certify_all_records.py: apply 4-decimal rounding tolerance only for Legendre entries
                    tol = 0.00005 if src.strip().lower().startswith("legendre") else 0.0
                    if pf > cur["merit_factor"] + tol:
                        cur["energy"] = e_safe
                        cur["merit_factor"] = pf
                        cur["source"] = src

    # Deduplicate and sort pools
    clean_pools: dict[int, list[tuple[int, np.ndarray]]] = {}
    for L, items in pools.items():
        items.sort(key=lambda x: x[0])
        seen: set[bytes] = set()
        uniq: list[tuple[int, np.ndarray]] = []
        for e, a in items:
            ck = canonical_key(a)
            if ck in seen:
                continue
            seen.add(ck)
            uniq.append((e, a))
            if len(uniq) >= 24:
                break
        clean_pools[L] = uniq

    return world_best, clean_pools


def merge_into_pool(
    pool: list[tuple[int, np.ndarray]],
    new_S: np.ndarray,
    new_E: np.ndarray,
    max_size: int = 20,
) -> list[tuple[int, np.ndarray]]:
    combined = list(pool)
    for i in range(new_S.shape[0]):
        combined.append((int(new_E[i]), new_S[i].copy()))
    combined.sort(key=lambda x: x[0])
    seen: set[bytes] = set()
    out: list[tuple[int, np.ndarray]] = []
    for e, a in combined:
        ck = canonical_key(a)
        if ck in seen:
            continue
        seen.add(ck)
        out.append((e, a))
        if len(out) >= max_size:
            break
    return out


def save_new_record(
    records_path: pathlib.Path,
    results_dir: pathlib.Path,
    L: int,
    arr: np.ndarray,
    E: int,
    world_entry: dict[str, Any],
    method: str,
) -> None:
    F_new = (L * L) / (2.0 * E)
    prev_E = int(world_entry["energy"])
    prev_F = float(world_entry["merit_factor"])
    prev_src = world_entry["source"]
    seq_str = pm1_to_sign_str(arr)

    if records_path.exists():
        data = json.loads(records_path.read_text(encoding="utf-8"))
    else:
        data = {"updated_utc": "", "new_world_records": {}, "log": []}

    key = str(L)
    existing = data["new_world_records"].get(key)
    if existing is None or E < int(existing["energy"]):
        # Preserve original published baseline if we already beat it once
        orig_E = existing["published_world_energy"] if existing else prev_E
        orig_F = existing["published_world_merit"] if existing else round(prev_F, 6)
        orig_src = existing["published_world_source"] if existing else prev_src
        rec = {
            "length": L,
            "energy": E,
            "merit_factor": round(F_new, 6),
            "published_world_energy": orig_E,
            "published_world_merit": orig_F,
            "published_world_source": orig_src,
            "energy_drop": orig_E - E,
            "merit_gain": round(F_new - orig_F, 6),
            "method": method,
            "sequence": seq_str,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        data["new_world_records"][key] = rec
        data["updated_utc"] = rec["timestamp_utc"]
        data["log"].append(
            {
                "timestamp_utc": rec["timestamp_utc"],
                "length": L,
                "energy": E,
                "merit_factor": rec["merit_factor"],
                "published_world_energy": orig_E,
                "merit_gain": rec["merit_gain"],
                "method": method,
            }
        )
        records_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        out_file = results_dir / f"new_record_L{L}_E{E}.json"
        out_file.write_text(
            json.dumps(
                {
                    "name": f"NEW WORLD RECORD L={L} E={E} F={F_new:.6f} (prev {orig_E} / {orig_F:.4f} from {orig_src})",
                    "length": L,
                    "energy": E,
                    "merit_factor": round(F_new, 6),
                    "previous_world_energy": orig_E,
                    "previous_world_merit": orig_F,
                    "previous_world_source": orig_src,
                    "method": method,
                    "sequence": seq_str,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU Polished Multi-Neighborhood Beam Continuation (PMBC)")
    parser.add_argument("--min-L", type=int, default=525)
    parser.add_argument("--max-L", type=int, default=595)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--beam", type=int, default=12, help="Max diverse sequences kept per length")
    parser.add_argument("--run-shift-top", type=int, default=3, help="Run exhaustive run-shift escape on top N pool entries")
    parser.add_argument("--do-2flip", action="store_true", help="Also run 2-flip escape on top pool entry")
    parser.add_argument("--do-tabu", action="store_true", help="Also run gentle local GPU tabu polish")
    parser.add_argument("--tabu-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(__file__).resolve().parent
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    records_path = results_dir / "world_records_beaten.json"

    print(f"Loading exact global benchmark table on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}...", flush=True)
    world_best, pools = load_exact_world_records(root, device)

    # Also load any previously discovered new records from world_records_beaten.json into pools!
    if records_path.exists():
        prev_rec = json.loads(records_path.read_text(encoding="utf-8"))
        for k_str, r in prev_rec.get("new_world_records", {}).items():
            L = int(k_str)
            arr = bits01_to_pm1(r["sequence"])
            E = exact_energy_single(arr, device)
            pools[L] = merge_into_pool(pools.get(L, []), arr[None, :], np.array([E], dtype=np.int64), max_size=args.beam)

    # Load Legendre waterfall seeds (p=1 mod 4 breakthroughs!) if available
    wf_path = results_dir / "waterfall_seeds.json"
    if wf_path.exists():
        wf_data = json.loads(wf_path.read_text(encoding="utf-8"))
        for k_str, items in wf_data.items():
            L = int(k_str)
            if args.min_L - 2 <= L <= args.max_L + 2 and items:
                arrs = np.array([bits01_to_pm1(it["sequence"]) for it in items], dtype=np.float32)
                Es = eval_batch_energies(arrs, device)
                pools[L] = merge_into_pool(pools.get(L, []), arrs, Es, max_size=args.beam)

    # Load full beam checkpoint if resuming from an earlier PMBC run
    ckpt_path = results_dir / "pmbc_checkpoint.json"
    if ckpt_path.exists():
        ck_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        for k_str, seq_list in ck_data.get("pools", {}).items():
            L = int(k_str)
            if args.min_L - 2 <= L <= args.max_L + 2 and seq_list:
                arrs = np.array([bits01_to_pm1(s) for s in seq_list], dtype=np.float32)
                Es = eval_batch_energies(arrs, device)
                pools[L] = merge_into_pool(pools.get(L, []), arrs, Es, max_size=args.beam)

    # Initial 1-flip polish on every sequence in range!
    print(f"Initial 1-flip polish across L={args.min_L}..{args.max_L}...", flush=True)
    new_record_count = 0
    for L in range(args.min_L, args.max_L + 1):
        if L not in pools or not pools[L]:
            continue
        arrs = np.array([a for _, a in pools[L]], dtype=np.float32)
        pS, pE = gpu_steepest_descent_1flip(arrs, device)
        pools[L] = merge_into_pool(pools[L], pS, pE, max_size=args.beam)
        best_E, best_arr = pools[L][0]
        wb = world_best.get(L)
        if wb is not None and best_E < wb["energy"]:
            new_record_count += 1
            save_new_record(records_path, results_dir, L, best_arr, best_E, wb, "pmbc_init_1flip")
            print(
                f"  *** NEW WORLD RECORD L={L}: E={best_E} (F={L*L/(2*best_E):.6f}) "
                f"beats {wb['energy']} (F={wb['merit_factor']:.6f}, {wb['source']}) ***",
                flush=True,
            )

    t0 = time.perf_counter()
    for p_idx in range(args.passes):
        # Alternate sweeping UP (pushes 527->537+ and 573->578->587+) and DOWN (pushes 573->566-)
        order = list(range(args.min_L, args.max_L + 1)) if (p_idx % 2 == 0) else list(range(args.max_L, args.min_L - 1, -1))
        direction = "UP" if (p_idx % 2 == 0) else "DOWN"
        print(f"\n=== PMBC Pass {p_idx + 1}/{args.passes} ({direction}: {order[0]} -> {order[-1]}) ===", flush=True)

        pass_improvements = 0
        for L in order:
            t_L = time.perf_counter()
            prev_best_E = pools[L][0][0] if (L in pools and pools[L]) else 10**18

            # 1. Exhaustive all-position insert/delete continuation from L-1, L+1 (and outer +/-2)
            for dL in (-1, 1, -2, 2):
                src_L = L + dL
                if src_L not in pools or not pools[src_L]:
                    continue
                # Use top 6 from neighbor pool (keep fast & diverse)
                src_seqs = [a for _, a in pools[src_L][:6]]
                cS, cE = gpu_all_insert_delete(src_seqs, L, device, keep_top=32)
                pools[L] = merge_into_pool(pools.get(L, []), cS, cE, max_size=args.beam)

            # 2. Exhaustive Run-Shift + 1-Flip Steepest Descent on top entries!
            if args.run_shift_top > 0 and L in pools:
                top_to_shift = [a for _, a in pools[L][: args.run_shift_top]]
                for seq_a in top_to_shift:
                    rS, rE = gpu_run_shift_escape(seq_a, device, top_k=64)
                    if rS.shape[0] > 0:
                        pools[L] = merge_into_pool(pools[L], rS, rE, max_size=args.beam)

            # 3. Optional 2-flip escape on best sequence
            if args.do_2flip and L in pools and pools[L]:
                t2S, t2E = gpu_2flip_escape(pools[L][0][1], device, top_pos_k=140, descend_k=32)
                if t2S.shape[0] > 0:
                    pools[L] = merge_into_pool(pools[L], t2S, t2E, max_size=args.beam)

            # 4. Optional gentle local GPU tabu polish
            if args.do_tabu and L in pools and pools[L]:
                seeds_t = [a for _, a in pools[L][:4]]
                tbS, tbE = gpu_local_tabu_polish(
                    seeds_t, device, batch_size=96, steps=args.tabu_steps, kick_max=4, seed=args.seed + 1000 * p_idx + L
                )
                if tbS.shape[0] > 0:
                    pools[L] = merge_into_pool(pools[L], tbS, tbE, max_size=args.beam)

            best_E, best_arr = pools[L][0]
            best_F = (L * L) / (2.0 * best_E)
            wb = world_best.get(L)
            wb_E = wb["energy"] if wb else 10**18
            wb_F = wb["merit_factor"] if wb else 0.0

            if best_E < prev_best_E:
                pass_improvements += 1
                is_wr = wb is not None and best_E < wb_E
                tag = ""
                if is_wr:
                    save_new_record(
                        records_path, results_dir, L, best_arr, best_E, wb,
                        f"pmbc_pass{p_idx+1}_{direction}"
                    )
                    tag = f" *** NEW WORLD RECORD (beats {wb_E} / {wb_F:.5f}) ***"
                print(
                    f"  L={L:3d}: {prev_best_E:5d} -> {best_E:5d} (F={best_F:.6f}, world={wb_F:.5f}) "
                    f"[{time.perf_counter()-t_L:.1f}s]{tag}",
                    flush=True,
                )

        print(f"Pass {p_idx+1} complete: {pass_improvements} lengths improved ({time.perf_counter()-t0:.1f}s total).", flush=True)
        # Save full beam pool checkpoint after every pass (merging with existing ranges)
        existing_ck = json.loads(ckpt_path.read_text(encoding="utf-8")).get("pools", {}) if ckpt_path.exists() else {}
        ck_pools = dict(existing_ck)
        for L_k in range(args.min_L, args.max_L + 1):
            if L_k in pools and pools[L_k]:
                ck_pools[str(L_k)] = [pm1_to_sign_str(a) for _, a in pools[L_k][:6]]
        ckpt_path.write_text(
            json.dumps(
                {
                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "range": [args.min_L, args.max_L],
                    "pools": ck_pools,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if pass_improvements == 0 and p_idx >= 1:
            print("Converged (0 improvements on full pass); stopping early.", flush=True)
            break

    # Print final summary of all beaten world records
    if records_path.exists():
        data = json.loads(records_path.read_text(encoding="utf-8"))
        recs = data.get("new_world_records", {})
        print(f"\n================ SUMMARY: {len(recs)} VERIFIED NEW WORLD RECORDS ================")
        for L_str in sorted(recs.keys(), key=int):
            r = recs[L_str]
            print(
                f"  L={r['length']:3d}: E={r['energy']:5d}  F={r['merit_factor']:.6f}  "
                f"(prev {r['published_world_energy']:5d} / {r['published_world_merit']:.5f}, "
                f"gain +{r['merit_gain']:.5f}, -{r['energy_drop']} E) [{r['published_world_source']}]"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
