# Reproduction & Independent Verification Guide

This repository is a self-contained, reproducible research package for the Low Autocorrelation Binary Sequences (LABS) problem. Every reported sequence energy $E(S)$ and merit factor $F(S)$ (as well as every beaten external reference bitstring) can be independently verified from scratch with **zero-dependency pure-Python exact integer/rational arithmetic**, while asymptotic theorem checks and figures are verified using exact `float64` FFTs (CUDA GPU recommended, ~7s; also runs on CPU).

---

## 1. Environment Setup (Fresh Machine)

Pure-Python record verification (`verify.py`, `verify_tsv.py`, `certify_all_records.py`) requires **only Python 3.10+ standard library** — no third-party packages and no GPU.

For theorem verification (`verify_theorem.py`), figure generation (`plot_results.py`), baseline audits (`audit_baselines.py`), and full GPU discovery (`reproduce_all.py --mode full`), install the standalone dependencies from `requirements.txt`:

```bash
# Linux / macOS
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

---

## 2. Quick Exact Verification (Recommended First)

### A. Verify the Final Certified Record Table Directly (Zero-Dependency Pure Python, CPU, ~15s)
Reads `results/NEW_RECORDS.tsv` directly using ONLY the Python standard library (zero NumPy, zero PyTorch, zero FFTs) and verifies all 1,075 rows (bitstring validity, exact integer energy $E$, exact rational merit factor $F$, and strict improvement over `previous_best_E`):

```bash
# Linux / macOS
python3 verify_tsv.py

# Windows (PowerShell)
python verify_tsv.py
```

### B. Full Read-Only Cross-Table Certification Against All Reference Files (Pure Python, CPU, ~30s)
Independently recomputes exact integer energies for all 1,075 sequences in `results/world_records_beaten.json` **and** all 1,074 beaten external reference bitstrings in `reference_data/`, asserts exact metadata equality between `world_records_beaten.json` and `NEW_RECORDS.tsv`, prints disjoint category totals, Baden (2011) benchmark comparisons, and method-origin counts, and verifies `results/NEW_RECORDS.tsv` matches byte-for-byte without modifying any files:

```bash
# Linux / macOS
python3 certify_all_records.py --check

# Windows (PowerShell)
python certify_all_records.py --check
```

### C. Verify Any Single JSON Sequence File (Pure Python, CPU)
```bash
# Linux / macOS (starter Barker L=13; run baseline.py first if not yet generated)
python3 baseline.py
python3 verify.py results/barker_L13_E6.json

# Windows (PowerShell)
python baseline.py
python verify.py results\barker_L13_E6.json
```

### D. One-Command Non-Mutating Verification Suite (~60s on CUDA GPU)
Runs (A) read-only pure-Python cross-table certification (`certify_all_records.py --check`), (B) standalone TSV verification (`verify_tsv.py`), (C) numerical verification of Lemma 1, Theorems 1–2, Proposition 1 (6-prime both-class disjoint residual check + edge jumps up to $L = 211{,}575$), Unified Empirical Law 1 (Legendre + Modified Jacobi up to $L = 210{,}409$), and zero-FFT pure-`int64` direct-sum waterfall verification at $p = 50{,}021$ (`verify_theorem.py`), and (D) figure-generation smoke test into a temporary directory (leaves `git status` 100% clean):

```bash
# Linux / macOS
.venv/bin/python reproduce_all.py --mode verify

# Windows (PowerShell)
.venv\Scripts\python.exe reproduce_all.py --mode verify
```
*(Note: Step C uses CUDA GPU when available [~7s]; on CPU-only machines it still executes cleanly via PyTorch CPU FFTs + Numba, though large-$L$ FFT steps take longer.)*

### E. Exhaustive Baseline Audit (`L = 528..2000`)
Audits both generated classical BCJ Legendre baselines: verifies `legendre_baseline_both_signs_528_1100.tsv` (exact $\sigma_0 = +1$ match against `mdayan8/legendre_baseline.tsv` on `1051..1100`, 0 rows worse than `mdayan8` across `528..1100`, and exact $\sigma_0 \in \{\pm 1\}$ agreement) and audits `legendre_baseline_1101_2000.tsv` across 64 lengths in `1101..2000` with ALL cyclic shifts and wider prime bounds `[0.84L, 1.03L]`:

```bash
# Linux / macOS
.venv/bin/python audit_baselines.py

# Windows (PowerShell)
.venv\Scripts\python.exe audit_baselines.py
```

---

## 3. Full End-to-End Discovery Reproduction (Single CUDA GPU)

To re-run the complete discovery and analysis pipeline from scratch — including generating the consistent $\sigma_0 \in \{\pm 1\}$ classical BCJ Legendre baseline (`build_bcj_baseline_528_1100.py`), Legendre waterfalls (`525..1100`), PMBC continuation, extended frontier sweep (`1101..2000`), Modified Jacobi ($p \equiv q \pmod 4$) waterfall sweep and theory benchmark, baseline audit, uniform `(t*, f*)` scaling/spatial-barrier studies up to $L = 211{,}575$, TSV export, and figure regeneration:

```bash
# Linux / macOS
.venv/bin/python reproduce_all.py --mode full --clean

# Windows (PowerShell)
.venv\Scripts\python.exe reproduce_all.py --mode full --clean
```

*(Passing `--clean` archives prior JSON checkpoints, loose `new_record_L*.json` files, and generated baseline snapshots into a timestamped `results/backup_YYYYMMDD_HHMMSS/` directory before rebuilding from scratch.)*

**Hardware tested:** NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU (8 GB VRAM) + 16-core CPU, Python 3.12, PyTorch with CUDA, NumPy, Matplotlib, Numba. Total end-to-end runtime: ~20 minutes.

---

## 4. Rebuilding the LaTeX Preprint (PDF / arXiv Source)

To rebuild `paper/main.pdf` directly from `paper/main.tex`, `paper/references.bib`, and `results/*.png`:

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

For a flat arXiv AutoTeX submission archive, package `paper/main.tex`, `paper/references.bib` (plus the generated `paper/main.bbl`), and the three PNG figures (`results/antipodal_mechanism.png`, `results/waterfall_scaling_law.png`, `results/merit_factor_frontier.png`) at archive root (supported directly by `\graphicspath{{./}{./figures/}{../results/}}`).

---

## 5. Key Output Files

| File | Description |
|---|---|
| `paper/main.tex`, `paper/references.bib`, `paper/main.pdf` | Publication-ready arXiv LaTeX manuscript, verified BibTeX bibliography, and compiled PDF. |
| `PAPER_DRAFT.md` | Markdown mirror of the manuscript for quick GitHub reading. |
| `THEOREM_ANTIPODAL_WELL.md` | Full self-contained mathematical proofs (Lemma 1, Theorem 1, Theorem 2, Proposition 1, Corollary 1.1, Modified Jacobi Remark 4.1, and Unified Empirical Law 1). |
| `results/NEW_RECORDS.tsv` | Complete pure-Python certified table of all 1,075 sequences (`L = 528..2000`), exact energies, exact merit factors, previous bests, gains, methods, and `0/1` bitstrings. |
| `results/world_records_beaten.json` | Machine-readable JSON archive of all 1,075 certified sequences. |
| `results/waterfall_scaling_law.json` | Uniform single-point `(t*, f*)` exact `float64` scaling data across 57 primes ($L = 106$ to $L = 211{,}575$). |
| `results/midpoint_mechanism.json` | Window-aligned 144-prime spatial barrier profile (`[500, 1500]`) plus 100-bin `fine_100k` profile at $L = 105{,}834$. |
| `results/modified_jacobi_analysis.json` | Exact `float64` Modified Jacobi ($N = pq$) antipodal cliff, skewness, and waterfall dataset across 15 prime pairs up to $L = 210{,}409$ (including twin primes up to `431×433 = 186,623`). |
| `results/antipodal_mechanism.png` | Figure 1: Antipodal square-well barrier at $p = 100{,}049$ and window-aligned 144-prime negative-delta profile. |
| `results/waterfall_scaling_law.png` | Figure 2: Uniform `(t*, f*)` scaling across Legendre and Modified Jacobi vs. BCJ and Baden (2011) limits. |
| `results/merit_factor_frontier.png` | Figure 3: Published search records beaten (`L = 525..615`) and zoomed long-length certified archive (`L = 600..2000`). |
| `reference_data/` | Provenance-documented external benchmark tables (`README.md`) and audited consistent $\sigma_0 \in \{\pm 1\}$ classical BCJ Legendre baselines (`528..1100` via `build_bcj_baseline_528_1100.py`, `1101..2000` via `extend_frontier_1101_2000.py`). |
| `LICENSE`, `CITATION.cff`, `.zenodo.json` | Dual MIT / CC-BY-4.0 license and Zenodo/GitHub citation metadata. |
