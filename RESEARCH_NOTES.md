# Research Notes — Low Autocorrelation Binary Sequences (LABS)

> Self-contained technical reference explaining the problem, our analytical and computational discoveries, systematic negative results (so nobody repeats them), and the exact role of every script in this repository.

## 1. Problem Definition & Exact Verification
Given $S = (s_0, \dots, s_{L-1}) \in \{-1, +1\}^L$:
$$C_k = \sum_{i=0}^{L-1-k} s_i s_{i+k} \quad (1 \le k \le L-1), \qquad E(S) = \sum_{k=1}^{L-1} C_k^2, \qquad F(S) = \frac{L^2}{2 E(S)}.$$
Every $C_k$ and $E(S)$ is an exact integer; $F(S)$ is an exact rational number (`fractions.Fraction`).
- Standalone pure-Python single-file verifier: `verify.py <candidate.json>` (stdlib only).
- Standalone zero-dependency pure-Python TSV verifier: `verify_tsv.py` (**1,075/1,075 PASSED, 0 FAILED**).
- Batch cross-table pure-Python certifier: `certify_all_records.py --check` (**1,075/1,075 PASSED, 0 FAILED**, plus **all 1,074 beaten external reference bitstrings** independently re-verified in pure Python; read-only byte-for-byte + JSON-metadata check against `results/NEW_RECORDS.tsv`).

## 2. What Worked (Unified Antipodal Square-Well Theory + 1,075 Certified Sequences)

### A. Unified Antipodal Square-Well Mechanism (`THEOREM_ANTIPODAL_WELL.md`, `verify_theorem.py`, `derive_midpoint_mechanism.py`, `modified_jacobi_waterfall.py`)
- **Theorem 1 (Unconditional Global Mean Identity):** $\frac{1}{L}\sum \frac{\Delta E(i)}{4L} = \frac{L-1}{L} - \frac{1}{F(S)} + \frac{2}{L^2}\sum C_{2m}$, with remainder unconditionally bounded by $\frac{1}{\sqrt{L\cdot F(S)}}$ via Cauchy–Schwarz (converging to $1 - 1/F_{\mathrm{BCJ}} = 0.84232257\dots$).
- **Theorem 2 (Unconditional Exact 3-Level Step Function + Modified Jacobi Remark 4.1):** Partitioning $s_i W_i$ into strictly disjoint identity, antipodal, and residual pairs proves unconditionally that $\mathcal{A}(i)$ forms a global 3-level step function (`p - 2r - 1` left, `2L - p - 4` inside $I_{\mathrm{anti}} = [2p - L - 2r + 1,\; p - 2r]$, `2L - 2p + 2r - 3` right, with $\varepsilon_i \in \{0, -2\}$ and $\varepsilon_i = 0$ identically for $p \equiv 1 \pmod 4$). The normalized pairing sum $\mathcal{A}(i)/L$ obeys the same step structure for composite Modified Jacobi sequences ($N = pq$, $\gcd(r+i, N)=1$) up to $O(p^{-1} + q^{-1})$ zero-divisor density.
- **Proposition 1 (Conditional Barrier Cliff) & Corollary 1.1:** Using Weil's hybrid multiplicative–additive character sum bound (W. M. Schmidt, 1976, Ch. II, Thm. 2G, p. 45) for $2A_i/L = O(p^{-1/2}\log p)$ and assuming mesoscopic continuity of $\overline{\mathcal{R}}/L$ (directly verified across **six** primes covering both classes `p = 2,017; 5,003; 5,009; 10,009; 20,011; 20,021` with exact error $0$ for $p \equiv 1 \pmod 4$, exact error $2$ for $p \equiv 3 \pmod 4$, and $|\Delta(\overline{\mathcal{R}}/L)| \le 0.0008$ at `p = 20,011`), $\overline{\Delta E}/(4L)$ drops by $-\frac{2(t+f)}{1+t}$ (left) and $-\frac{1-2f}{1+t}$ (right), equal to $-0.5273$ at the BCJ optimum $(t^*, f^*) = (0.057828, 0.221086)$, cutting the measured exterior plateau ($\approx +1.06$) to $\approx +0.53$ (observed $\approx 2:1$ square well).
- **Unified Empirical Law 1 (Asymptotic Opposite-Sign Skewness Symmetry for $\chi_N(-1) = \pm 1$):**
  - **Legendre $p \equiv 1 \pmod 4$ ($\chi_p(-1) = +1$):** Left-skewed ($\operatorname{Skew} \approx -0.46$ to $-0.51$). Under uniform $(t^*, f^*)$ steepest descent, $>99.5\%$ of flips stay inside $I_{\mathrm{anti}}$ (`57/57` at $L=52{,}913$ pure-`int64` direct-sum verified; `120/120` at $L=105{,}834$; `201/202` at $L=158{,}675$; `303/303` at $L=211{,}575$, raising $F = 6.3379 \to 6.3762$, $\Delta F = +0.0383$), explaining Baden (2011)'s $\approx 6.3758$ Legendre limit.
  - **Legendre $p \equiv 3 \pmod 4$ & Opposite-Class / Twin-Prime Modified Jacobi $p \not\equiv q \pmod 4$ ($\chi_N(-1) = -1$):** Asymptotically right-skewed ($\operatorname{Skew} \approx +0.38$ to $+0.50$). Legendre $p \equiv 3 \pmod 4$ stays rigid (`F = 6.3411 -> 6.3431` at `p = 200,003`, `26` flips); opposite-class / twin-prime Modified Jacobi suffers a finite-size $O(1/p)$ raw deficit ($F_{\mathrm{BCJ}} - F_{\mathrm{raw}} \approx 47/p$) plus $\sim 4.5\times$ weaker descent uplift (`F = 6.2330 -> 6.2572` at `431×433`, $\Delta F = +0.0242$).
  - **Same-Class Modified Jacobi $p \equiv q \pmod 4$ ($\chi_{pq}(-1) = +1$, both $(1,1)$ and $(3,3)$):** Rapid convergence to $F_{\mathrm{raw}} \approx 6.342$, exact same `-0.527` cliff and negative skewness (`-0.54` to `-0.60`), **plus** $p$- and $q$-periodic exterior negative-delta outliers (`69`–`87` exterior flips at $L \approx 205{,}700$), driving $\Delta F \approx +0.106$ and $F$ to **`6.4468`–`6.4491`** — explaining Baden (2011)'s $\approx 6.4382$ modified-Jacobi limit.

### B. Certified Sequence Archive (`L = 528..2000`, 1,075 Sequences)
- **Published Heuristic Search Records Beaten (`13`):** 12 from `mdayan8/labs-continuation` (2026) + 1 from Dimitrov (`arXiv:2206.12070`, `L = 1006`).
- **Open Mid-Range Gap (`537..566`):** `21 / 30` improved over classical BCJ $\pm 1$ Legendre.
- **Full Classical BCJ $\pm 1$ Legendre Archive (`528..2000`):** `1,075` total certified sequences (`351` in `528..1100`, `724` in `1101..2000`), with **`816` $> F_{\mathrm{BCJ}} = 6.3420617198\dots$**, **`323` $> 6.3758$** (Baden Legendre), and **`26` $> 6.4382$** (Baden Modified Jacobi: `14` short-$L$ continuation + `12` Modified Jacobi `37×41`, led by `L = 1620: F = 6.448094`).
- **Method-Origin Breakdown:** `560` Legendre ($p \equiv 1 \pmod 4$), `352` PMBC continuation, `102` Legendre ($p \equiv 3 \pmod 4$), `61` Modified Jacobi (`37×41`, $p \equiv q \pmod 4$).

## 3. Systematic Negative Results (Recorded So Nobody Repeats Them)
- **Random-start local search at $L = 541$:** 16-core Skew-MTS `5.337`; 16-core Skew-SAW (3.2M steps) `5.766`; GPU Skew-SAW `5.57`.
- **Period-511 m-sequences (all 48 degree-9 primitive polys) & Multi-Root Sidelnikov sequences (2,000 inequivalent roots incl. $q = 23^2 = 529$):** Both adhere to their $F \to 3.342065\dots$ ceiling (Jedwab, Katz & Schmidt, 2013a; Katz, 2013), reaching at best $F \approx 4.4$.
- **Opposite-Class Twin-Prime Modified Jacobi ($\chi_{pq}(-1) = -1$) & Hall's Sextic Residue (`jacobi_hall_waterfall.py`, `modified_jacobi_waterfall.py`):** Twin-prime Jacobi (`29×31 = 899`, plus `41×43`, `101×103`, `107×109`, `227×229 = 51,983`, `431×433 = 186,623`) and Hall's sextic residue (`p = 811, 1051`) beat 0 Legendre baselines — now explained theoretically by $\chi_{pq}(-1) = -1$ for all twin primes (whereas same-class $p \equiv q \pmod 4$ Modified Jacobi achieves `F = 6.448` at `L = 1620` and `6.449` at `L = 205,659`).
- **Deep Local Escape on Remaining 9 Middle-Gap Lengths (`540..547, 554`, `gap_closer_2step.py`):** Exhaustive all-shift $p \equiv 1 \pmod 4$ waterfalls, central-window 2-bit flips, chained 2-step Run-Shift beams, crossover splicing, Dynamic Lag Weighting (GLS), and low-tenure Tabu: 0 improvements (`L = 554` sits 8 energy away via $p = 521$).
- **Seeded 16-Core Skew-SAW + GPU Relaxation on `L = 573..581` (`skew_frontier_578.py`, 17M+ steps):** Supercomputer continuation funnel stayed tightly converged (`L = 578` held at `E = 24,225`, `F = 6.8954`).
- **Targeted Dip Attack on Top 22 Even-Length & Local Dips in `L = 450..527` (`attack_supercomputer_dips.py`):** 0 improvements over `arXiv:2409.07222` / `arXiv:2607.09688` / `mdayan8`.
- **Antipodal 2-Flip on `595..1100` (`antipodal_frontier_booster.py`):** Confirmed 1-flip waterfall + wrap-flip already harvested the local antipodal basin (+0 further improvements in 26s).

## 4. Complete File & Script Inventory
| File | Role |
|---|---|
| `paper/main.tex`, `paper/references.bib`, `paper/main.pdf` | Publication-ready arXiv LaTeX manuscript, BibTeX database, and compiled PDF. |
| `PAPER_DRAFT.md` | Markdown mirror of the manuscript. |
| `THEOREM_ANTIPODAL_WELL.md` | Full proofs of Lemma 1, Theorems 1–2 (+ Modified Jacobi Remark 4.1), conditional Proposition 1 & Corollary 1.1, and Unified Empirical Law 1. |
| `REPRODUCE.md`, `reproduce_all.py`, `requirements.txt` | Cross-platform reproduction guide, non-mutating `--mode verify` / full `--mode full --clean` runner, and standalone dependencies. |
| `LICENSE`, `CITATION.cff`, `.zenodo.json` | Dual MIT / CC BY 4.0 license and release citation metadata. |
| `verify.py`, `verify_tsv.py`, `certify_all_records.py` | Pure-Python stdlib exact integer/rational verifiers (single JSON, standalone TSV, and full cross-table + external bitstring certifier). |
| `verify_theorem.py` | Exact `float64` FFT + Numba pure-`int64` verification of Theorems 1–2, 6-prime both-class disjoint residual continuity, Proposition 1 edge jumps, Unified Empirical Law 1 (Legendre + Modified Jacobi), and all 10 large-$L$ Table 1 rows. |
| `modified_jacobi_waterfall.py` | Same-class Modified Jacobi ($p \equiv q \pmod 4$) waterfall discovery (`L = 528..2000`) + 15-pair theory benchmark (`results/modified_jacobi_analysis.json`). |
| `build_bcj_baseline_528_1100.py` | Reproducible GPU/CPU generator for the exhaustive $\sigma_0 \in \{\pm 1\}$ classical BCJ Legendre baseline (`reference_data/legendre_baseline_both_signs_528_1100.tsv`). |
| `audit_baselines.py` | Independent auditor for both `legendre_baseline_both_signs_528_1100.tsv` (`528..1100`) and `legendre_baseline_1101_2000.tsv` (`1101..2000`, wide `[0.84L, 1.03L]` all-shift sweep). |
| `plot_results.py` | Generates all three publication figures (supports `--out-dir` for non-mutating verification). |
| `derive_midpoint_mechanism.py` | Generates window-aligned 144-prime barrier profile, `fine_100k` at `(t*, f*)`, and uniform single-point scaling law up to $L = 211{,}575$. |
| `analyze_waterfall_scaling.py` | Exact `float64` GPU steepest-descent engine (`gpu_steepest_descent_f64`) and exploratory multi-shift scaling script. |
| `legendre_waterfall.py`, `extend_frontier_1101_2000.py`, `pmbc_engine.py`, `gpu_engine.py` | Core GPU Legendre waterfall, extended frontier, PMBC continuation, and FFT flip-delta primitives. |
| `antipodal_frontier_booster.py`, `attack_supercomputer_dips.py`, `gap_closer_2step.py`, `mseq_and_full_waterfall.py`, `skew_frontier_578.py`, `sidelnikov_waterfall.py`, `jacobi_hall_waterfall.py` | Targeted escape, alternative algebraic family, and frontier stress-test scripts (documented in Negative Results). |
| `saw_engine.py`, `gpu_skew_saw.py`, `skew_engine.py`, `baseline.py`, `search.py`, `seed_legendre.py` | SIMD/GPU Skew-SAW, Skew-MTS, starter baselines, and CPU scaffolds. |
