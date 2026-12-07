# The Antipodal Square-Well Mechanism in Appended Legendre and Modified Jacobi Sequences and a Certified LABS Archive for $L \in [528, 2000]$

**Author:** Joe Bos (Independent Researcher)  
**Date:** December 2026  
**Public Release Repository:** `https://github.com/kleinebossie/labs-antipodal-well`  
**LaTeX / PDF Preprint:** [`paper/main.tex`](./paper/main.tex) · [`paper/references.bib`](./paper/references.bib) · [`paper/main.pdf`](./paper/main.pdf)  
**License:** MIT (code) / CC BY 4.0 (manuscript, figures, certified datasets) — see [`LICENSE`](./LICENSE) and [`CITATION.cff`](./CITATION.cff)  
**Verification:** Every reported sequence energy $E(S)$ and merit factor $F(S)$ — plus all 1,074 beaten external reference bitstrings — is independently certified with zero floating-point ambiguity using pure-Python exact integer/rational arithmetic (`certify_all_records.py --check` and standalone `verify_tsv.py`), while asymptotic theorem checks and Modified Jacobi benchmarks are verified via exact `float64` FFTs and pure-`int64` direct summation in `reproduce_all.py --mode verify`.

---

## Abstract

We study the Low Autocorrelation Binary Sequences (LABS) problem for $528 \le L \le 2000$ and asymptotically up to $L = 211{,}575$. First, for cyclically shifted, appended Legendre sequences of odd prime period $p$, shift $r = \lfloor f p \rfloor \ge 1$, and length $L = \lfloor (1 + t) p \rfloor > p$ ($0 < t < \tfrac{1}{2} - f$), we prove unconditionally that the disjoint antipodal 4-point pairing sum $\mathcal{A}(i)$ inside the single-bit flip energy change $\Delta E(i) / (4L)$ forms an exact 3-level step function jumping on the **Antipodal Overlap Window** $I_{\mathrm{anti}} = [2p - L - 2r + 1,\; p - 2r]$, and generalize this normalized step to modified Jacobi sequences ($N = pq$). Conditional on mesoscopic residual continuity (verified across six primes up to $p = 20{,}021$), the local mean flip barrier drops discontinuously by $-\frac{2(t+f)}{1+t}$ and $-\frac{1-2f}{1+t}$ at the edges — giving symmetric $-0.5273$ cliffs and an observed $\approx 2:1$ square well at the Borwein–Choi–Jedwab (BCJ) optimum. Combined with an asymptotic opposite-sign skewness symmetry ($\operatorname{Skew}(\Delta E \mid I_{\mathrm{anti}}) \approx -c\,\chi_N(-1)$), this explains Baden's (2011) $\approx 6.3758$ Legendre limit ($>99.5\%$ of flips in $I_{\mathrm{anti}}$), opposite-class/twin-prime Jacobi underperformance, and same-class ($p \equiv q \pmod 4$) modified Jacobi reaching $F \approx 6.447\text{--}6.449$ at $L \approx 205{,}700$ (Baden's $\approx 6.4382$ limit). Second, we release a pure-Python integer-certified archive of **1,075** sequences ($L \in [528, 2000]$) beating published search tables (13 records), the open `537..566` gap (21/30), and the consistent $\sigma_0 \in \{\pm 1\}$ BCJ Legendre baseline (816 $> F_{\mathrm{BCJ}}$, 323 $> 6.3758$, 26 $> 6.4382$).

---

## 1. Introduction

Finding a binary sequence $S = (s_0, s_1, \dots, s_{L-1}) \in \{-1, +1\}^L$ ($L \ge 2$) that minimizes the aperiodic autocorrelation sidelobe energy
$$E(S) = \sum_{k=1}^{L-1} C_k^2, \qquad C_k = \sum_{j=0}^{L-1-k} s_j s_{j+k},$$
or equivalently maximizes Golay's merit factor $F(S) = L^2 / (2 E(S))$ (Golay, 1972), is a classic combinatorial optimization problem with applications in pulse-compression radar, sonar, wireless synchronization, the Bernasconi Ising spin-glass model, and classical-vs.-quantum optimization benchmarks (e.g., QAOA).

Exhaustive branch-and-bound has established exact global optima only for $L \le 66$ (general sequences; OEIS `A102780`, $E(66) = 257$) and odd $L \le 119$ within the skew-symmetric subspace (Packebusch & Mertens, 2016), while community archives such as `git_labs` (Bošković, Brglez & Brest, 2016–2018) catalog heuristic records at intermediate lengths. For $L \in [450, 527]$ and $L = 573$, heuristic and multi-GPU supercomputer searches (Dimitrov, 2022; Pšeničnik et al., 2025, 2026) achieved $F > 7.1$, and single-GPU record continuation (`mdayan8/labs-continuation`, 2026) extended those basins to $L \in [528, 536]$ and $L \in [567, 586]$, leaving $L \in [537, 566]$ and $L \ge 587$ open above the classical appended Legendre construction.

On the analytical side, Høholdt & Jensen (1988) proved that shifted Legendre sequences achieve an asymptotic merit factor of $6$, and Xiong & Hall (2011) established the same asymptotic value $6$ for broader unappended and even-length ($2pq$) modifications of modified Jacobi sequences. Borwein, Choi & Jedwab (2004) — surveyed in Borwein, Ferguson & Knauer (2008) — conjectured (conditional on a character-sum hypothesis) that periodically appended rotated Legendre and modified Jacobi sequences achieve $F_{\mathrm{BCJ}} = 6.3420617198\dots$ (largest real root of $29x^3 - 249x^2 + 417x - 27 = 0$) at optimal $f^* \approx 0.221086$ and $t^* \approx 0.057828$ ($4f^* + 2t^* = 1$); this limit was subsequently proved rigorously by Jedwab, Katz & Schmidt (2013a, 2013b). On the numerical optimization side, Baden (2011) introduced an $O(L \log L)$ FFT single-flip steep-descent method and demonstrated empirically that steep descent lifts appended Legendre sequences to $\approx 6.3758$, two-prime modified Jacobi sequences to $\approx 6.4382$, and slowly converging three- and four-prime Jacobi sequences potentially higher still (without publishing an explicit archived sequence table), though the spatial and algebraic mechanism governing these uplifts remained uncharacterized.

---

## 2. The Antipodal Square-Well Mechanism

*(Full self-contained proofs are given in [`THEOREM_ANTIPODAL_WELL.md`](./THEOREM_ANTIPODAL_WELL.md) and [`paper/main.tex`](./paper/main.tex), and verified numerically by `verify_theorem.py`.)*

### 2.1 Lemma 1 & Theorem 1 (Unconditional Global Mean Identity)

Flipping $s_i \mapsto -s_i$ changes the sidelobe energy by the exact integer amount (**Lemma 1**):
$$\Delta E(i) = 4(L - 1) + 8 A_i - 4 s_i W_i, \qquad A_i = \sum_{k=1}^{\min(i, L-1-i)} s_{i-k} s_{i+k}, \qquad W_i = \sum_{k=1}^{L-1} C_k (s_{i-k} + s_{i+k}).$$
Summing over $i = 0, \dots, L-1$ yields **Theorem 1** (unconditional, $L \ge 2$):
$$\frac{1}{L}\sum_{i=0}^{L-1} \frac{\Delta E(i)}{4L} = \frac{L - 1}{L} - \frac{1}{F(S)} + \frac{2}{L^2} \sum_{m=1}^{\lfloor (L-1)/2 \rfloor} C_{2m}, \qquad \left|\frac{2}{L^2} \sum_{m=1}^{\lfloor (L-1)/2 \rfloor} C_{2m}\right| \le \frac{1}{\sqrt{L \cdot F(S)}}.$$
For BCJ Legendre sequences ($F \to F_{\mathrm{BCJ}} = 6.3420617198\dots$), the global average normalized flip barrier converges to $1 - 1/F_{\mathrm{BCJ}} = 0.84232257\dots$.

### 2.2 Theorem 2 (Unconditional 3-Level Step Function) & Proposition 1 (Conditional Cliff)

For $s_i = \chi_p(r + i \bmod p)$ with $f \in (0, \tfrac{1}{2})$ and $0 < t < \tfrac{1}{2} - f$, partitioning the 4-point sum $s_i W_i = T_L(i) + T_R(i)$ into strictly disjoint identity ($\mathcal{I}(i) = L - 1$), antipodal ($\mathcal{A}(i)$), and residual ($\mathcal{R}(i)$) pairs proves unconditionally (**Theorem 2**) that $\mathcal{A}(i)$ is an exact global 3-level step function across $[0, L-1] \setminus \{i_0\}$ ($i_0 = p - r$):
- Left exterior ($0 \le i \le 2p - L - 2r$): $\mathcal{A}(i) = (p - 2r - 1) + \varepsilon_i$,
- Inside $I_{\mathrm{anti}} = [2p - L - 2r + 1,\; p - 2r]$: $\mathcal{A}(i) = (2L - p - 4) + \varepsilon_i$,
- Right exterior ($p - 2r + 1 \le i \le L - 1$): $\mathcal{A}(i) = (2L - 2p + 2r - 3) + \varepsilon_i$,

with $\varepsilon_i \in \{0, -2\}$ (and $\varepsilon_i = 0$ identically for $p \equiv 1 \pmod 4$, since for $i < i_0$ we have $j_1 - (i_0 - i) = -r < 0$ out of bounds so at most one pair hits $i_0$). By **Remark 4.1**, the normalized pairing sum $\mathcal{A}(i)/L$ obeys Theorem 2 for composite modified Jacobi sequences of period $N = pq$ (for coprime indices $\gcd(r+i, N)=1$) up to $O(p^{-1} + q^{-1})$ zero-divisor density.

By Weil's bound for hybrid multiplicative–additive character sums (W. M. Schmidt, 1976, Ch. II, Theorem 2G, p. 45) plus Fourier completion, $2 A_i / L = O(p^{-1/2}\log p) \to 0$. **Proposition 1 (Conditional):** assuming zero mesoscopic jump discontinuity in $\overline{\mathcal{R}}/L$ (verified directly across six primes covering both $p \equiv 1, 3 \pmod 4$ up to $p = 20{,}021$ in `verify_theorem.py`, with exact error $0$ for $p \equiv 1 \pmod 4$, exact error $2$ for $p \equiv 3 \pmod 4$, and $|\Delta(\overline{\mathcal{R}}/L)| \le 0.0008$ at $p = 20{,}011$ / $\le 0.0141$ at $p = 20{,}021$), the local mean flip barrier drops discontinuously upon entering $I_{\mathrm{anti}}$ by
$$\Delta_{\mathrm{left}} = -\frac{2(t + f)}{1 + t} + o(1), \qquad \Delta_{\mathrm{right}} = -\frac{1 - 2f}{1 + t} + o(1).$$
At the BCJ optimum $4f^* + 2t^* = 1$ (**Corollary 1.1**), $I_{\mathrm{anti}} / L \to [0.4727, 0.5273]$, $\Delta_{\mathrm{left}} = \Delta_{\mathrm{right}} = -\frac{1+2t^*}{2(1+t^*)} \approx -0.5273$, and the numerically measured exterior plateau ($\approx +1.06$) drops to $\approx +0.53$ (an empirically observed $\approx 2:1$ square well).

![Figure 1: Antipodal Square-Well Energy Barrier](./results/antipodal_mechanism.png)

---

## 3. Unified Empirical Skewness Symmetry & Scaling (Legendre & Modified Jacobi)

**Empirical Law 1 (Asymptotic, Conjectured; analytical third-moment proof open):** Asymptotically (for large periods $N \gtrsim 5 \times 10^4$, verified across 6 large primes up to $L = 211{,}575$ and large Modified Jacobi pairs up to $L = 210{,}409$, and in ensemble mean across all 144 primes in $[500, 1500]$; finite-$N$ scatter occurs for $N < 15{,}000$, including a single wrong-sign fluctuation at $41 \times 43$ with $\operatorname{Skew} = -0.102$), the standardized skewness inside $I_{\mathrm{anti}}$ flips sign with character parity $\chi_N(-1) \in \{+1, -1\}$:
$$\operatorname{Skew}\!\bigl(\Delta E(i) \mid i \in I_{\mathrm{anti}}\bigr) \approx -c \cdot \chi_N(-1), \qquad c \approx 0.38\text{--}0.60.$$

Under a **100% uniform single-point $(t^*, f^*) = (0.057828, 0.221086)$ protocol** (all 10 rows verified directly in `verify_theorem.py`; Legendre cliffs/skewness use $\sigma_0 = -1$ and waterfalls pick the better of $\sigma_0 \in \{\pm 1\}$ breaking ties to $\sigma_0 = -1$; Modified Jacobi uses fixed $(s_p, s_q, s_0) = (-1, +1, +1)$):

| Family | Period $N$ | $\chi_N(-1)$ | $L$ | $\Delta_L / \Delta_R$ | $\operatorname{Skew}(I_{\mathrm{anti}})$ | $F_{\mathrm{raw}} \to F_{\mathrm{wf}}$ | Flips (`zd / in / out`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Legendre $1\bmod 4$ | `50,021` | $+1$ | `52,913` | `-0.531 / -0.518` | `-0.498` | `6.3403 -> 6.3665` | `0 / 57 / 0` (pure-`int64` direct-sum verified) |
| Legendre $1\bmod 4$ | `100,049` | $+1$ | `105,834` | `-0.533 / -0.527` | `-0.463` | `6.3423 -> 6.3751` | `1 / 120 / 0` |
| Legendre $1\bmod 4$ | `150,001` | $+1$ | `158,675` | `-0.533 / -0.512` | `-0.506` | `6.3427 -> 6.3803` | `0 / 201 / 1` |
| Legendre $1\bmod 4$ | `200,009` | $+1$ | `211,575` | `-0.529 / -0.533` | `-0.490` | `6.3379 -> 6.3762` | `0 / 303 / 0` |
| Legendre $3\bmod 4$ | `200,003` | $-1$ | `211,568` | `-0.528 / -0.519` | `+0.470` | `6.3411 -> 6.3431` | `1 / 26 / 0` |
| Mod. Jacobi `1,1` | `433 × 449` | $+1$ | `205,659` | `-0.521 / -0.523` | `-0.597` | `6.3427 -> 6.4491` | `2 / 237 / 69` |
| Mod. Jacobi `3,3` | `439 × 443` | $+1$ | `205,723` | `-0.523 / -0.531` | `-0.542` | `6.3408 -> 6.4468` | `0 / 211 / 87` |
| Mod. Jacobi twin | `227 × 229` | $-1$ | `54,989` | `-0.507 / -0.506` | `+0.397` | `6.1398 -> 6.1716` | `8 / 36 / 5` |
| Mod. Jacobi twin | `431 × 433` | $-1$ | `197,415` | `-0.515 / -0.519` | `+0.376` | `6.2330 -> 6.2572` | `12 / 142 / 12` |
| Mod. Jacobi `3,1` | `443 × 449` | $-1$ | `210,409` | `-0.513 / -0.517` | `+0.500` | `6.2373 -> 6.2579` | `1 / 164 / 12` |

![Figure 2: Uniform Single-Point Scaling Law to L = 211,575 (Right panel: L >= 500)](./results/waterfall_scaling_law.png)

---

## 4. Discovery Algorithms & Compute Budget

On a single laptop GPU (NVIDIA RTX PRO 1000 Blackwell, 8 GB VRAM) + 16-core CPU using batched $O(L \log L)$ FFT single-flip evaluation via Lemma 1 (following Baden, 2011; `reproduce_all.py --mode full`, ~20 minutes total):
1. **Legendre Waterfalls** (`legendre_waterfall.py`, ~1 min; `extend_frontier_1101_2000.py`, ~5 min): sweeps all nearby primes ($p \equiv 1$ and $p \equiv 3 \pmod 4$, both $\sigma_0 \in \{\pm 1\}$, wrap-flips on `525..1100`) + batched steepest descent.
2. **Same-Class Modified Jacobi Waterfalls** (`modified_jacobi_waterfall.py`, ~2.3 min): sweeps all 49 composite periods $N = pq$ with $13 \le p < q < 160$, $p \equiv q \pmod 4$, and $470 \le pq \le 2000$ across all 8 sign conventions $(s_p, s_q, s_0) \in \{\pm 1\}^3$ and shifts in $[0.18N, 0.26N]$ + exact `float64` steepest descent. (Because unbalanced pairs suffer an $O(1/p)$ raw penalty in `L <= 2000`, all 61 archived Modified Jacobi sequences arise from the single near-balanced pair `(37, 41)`, $N = 1{,}517$.)
3. **PMBC Continuation** (`pmbc_engine.py`, ~11 min): canonical top-$K$ bidirectional all-position single-bit insert/delete + outer $\pm 2$ extensions + exhaustive Run-Shift + Descent on `525..599`.

---

## 5. Independently Certified Archive (1,075 Sequences, $L = 528..2000$)

Every reported sequence and all 1,074 beaten external reference bitstrings were independently certified in pure-Python stdlib integer/rational arithmetic (`certify_all_records.py --check` and `verify_tsv.py`, also asserting exact JSON-vs.-TSV metadata equality): **1,075 PASSED, 0 FAILED**. We benchmark transparently across **three tiers**: (i) published heuristic search tables, (ii) a **consistent $\sigma_0 \in \{+1, -1\}$ classical unoptimized BCJ appended-Legendre baseline** across the entire range `L = 528..2000`, and (iii) Baden's (2011) non-archived steep-descent asymptotic benchmarks (`6.3758` Legendre; `6.4382` modified Jacobi):

| Disjoint Benchmark Regime | Certified Count | Exact $F > F_{\mathrm{BCJ}}$ | Standout Highlights (Exact $E$, Exact $F$, Improvement) |
|---|---:|---:|---|
| **Published Search: `mdayan8` (2026, `528..586`)** | **12** | **12** | `L=528`: $E=19748, F=7.0585$ (`-92 E`); **`L=536`**: $E=22028, F=6.5212$ (**`+0.1504 F`, `-520 E`**); `L=586`: $E=26837, F=6.3978$ (`-360 E`) |
| **Published Search: Dimitrov (2022, `L=1006`)** | **1** | **1** | `L=1006`: $E=79491, F=6.365727$ vs. published $F=6.3568^{\dagger}$ (`-112 E` exact parity / `-111 E` conservative) |
| **Open Mid-Range Gap (`L = 537..566`, vs. BCJ $\pm 1$)** | **21 / 30** | **10** | `L=537`: $E=22360, F=6.4483$ (`-356 E`); `L=564`: $E=24658, F=6.4502$ (`-472 E`); `L=566`: $E=24815, F=6.4549$ (`-512 E`) |
| **Open Frontier (`L = 587..674`, vs. BCJ $\pm 1$)** | **40** | **18** | `L=589`: $E=26966, F=6.4326$ (`-596 E`, `+0.1391`); `L=639`: $E=32031, F=6.3738$ (`-372 E`) |
| **Open Frontier (`L = 675..1005`, vs. BCJ $\pm 1$)** | **237** | **172** | **`L=805`**: $E=50398, F=6.4291$ (`+0.1437 F`, `-1152 E`); **`L=972`**: $E=73482, F=6.4287$ (`+0.1320 F`, `-1540 E`) |
| **Open Frontier (`L = 1007..1100`, vs. BCJ $\pm 1$)** | **40** | **4** | `L=1049`: $F=6.3449$ (`-236 E`); `L=1089`: $F=6.3448$ (`-408 E`); `L=1100`: $E=95314, F=6.3474$ (`-196 E`) |
| **Subtotal (`L = 528..1100`)** | **351** | **217** | **13 beat published search tables + 338 beat classical BCJ $\pm 1$ Legendre** |
| **Extended Frontier (`L = 1101..2000`, vs. BCJ $\pm 1$)** | **724 / 900** | **599** | **`L=1620` (Jacobi `37×41`)**: $E=203502, F=\mathbf{6.4481}$; **`L=1622`**: $F=\mathbf{6.4480}$; **`L=1743`**: $F=6.4088$ (`-3692 E`); `L=2000`: $F=6.3730$ |
| **Grand Total (`L = 528..2000`)** | **1,075** | **816** | **323** $> 6.3758$ (Baden Leg.); **26** $> 6.4382$ (14 short-$L$ cont. + 12 Jacobi `37×41`) |

**Method-Origin Attribution:** `560` from $p \equiv 1 \pmod 4$ Legendre waterfalls, `352` from PMBC continuation polish, `102` from $p \equiv 3 \pmod 4$ Legendre waterfalls/wrap-flips (incl. `L=1006` via `p=947`), and `61` from same-class Modified Jacobi waterfalls — all 61 from `(37, 41)` ($N = 1{,}517$, covering 61 of the 62 lengths in `1579..1640`).

*${}^{\dagger}$Baseline accounting notes:* (1) Because $1006 \equiv 6 \pmod 8$, every length-1006 binary sequence satisfies $E \equiv 3 \pmod 4$, fixing the exact parity-allowed published energy for $F = 6.3568$ at $E = 79{,}603$ (conservative floor `79,602` in `NEW_RECORDS.tsv`), so $E = 79{,}491$ improves by $-112\,E$ (`-111 E` conservative). (2) Both consistent $\sigma_0 \in \{\pm 1\}$ classical BCJ baselines (`legendre_baseline_both_signs_528_1100.tsv` and `legendre_baseline_1101_2000.tsv`) are audited via `audit_baselines.py` (0 rows worse than `mdayan8/legendre_baseline.tsv`, 50/50 exact overlap matches on `1051..1100`, 64/64 zero undercuts on wide all-shift `[0.84L, 1.03L]` checks).

![Figure 3: Certified Frontier L = 528..2000](./results/merit_factor_frontier.png)

---

## 6. Systematic Negative Results

1. **Period-511 m-sequences** (all 48 degree-9 primitive polynomials over $\mathbb{F}_2$, `mseq_and_full_waterfall.py`) & **Multi-Root Sidelnikov sequences** (2,000 inequivalent roots across primes `487..557` and $q = 23^2 = 529$, `sidelnikov_waterfall.py`): adhere to their $F \to 3.342065\dots$ ceiling (Jedwab & Schmidt, 2010; Jedwab, Katz & Schmidt, 2013a; Katz, 2013), reaching at best $F \approx 4.4$.
2. **Opposite-Class Twin-Prime Modified Jacobi ($\chi_{pq}(-1) = -1$) & Hall's Sextic Residue:** Twin-prime Jacobi (`29×31 = 899` in `jacobi_hall_waterfall.py`, plus `41×43`, `101×103`, `107×109`, `227×229 = 51,983`, and `431×433 = 186,623` in `modified_jacobi_waterfall.py`) and Hall's sextic residue (`p = 811, 1051`) yield 0 records over Legendre — driven by the $O(1/p)$ raw deficit and weaker $\chi_{pq}(-1) = -1$ descent uplift, contrasting sharply with near-balanced same-class $p \equiv q \pmod 4$ Modified Jacobi.
3. **Remaining 9 Middle-Gap Lengths (`540..547, 554`, `gap_closer_2step.py`):** 2-bit flips, chained 2-step Run-Shift beams, crossover splicing, Dynamic Lag Weighting, and local GPU Tabu yielded 0 improvements (`L = 554` sits 8 energy away via `p = 521`).
4. **Supercomputer Continuation Funnels (`L = 450..527` dips & `L = 573..581`):** 17M+ steps of 16-core SIMD Skew-SAW (`skew_frontier_578.py`) + multi-operator GPU escape across the 22 sharpest dips in `450..527` (`attack_supercomputer_dips.py`) confirmed tight basin convergence.

---

## 7. Limitations, Open Problems & Data Availability

Open analytical problems: (1) proving mesoscopic residual continuity $\overline{\mathcal{R}}/L$ in Proposition 1 via Fourier/Gauss-sum asymptotics; (2) proving Empirical Law 1 via asymptotic third central moments; (3) characterizing the $p, q$-periodic exterior outliers enabling same-class Modified Jacobi to surpass Legendre, and extending this structural mechanism to Baden's (2011) three- and four-prime Jacobi sequences. See [`REPRODUCE.md`](./REPRODUCE.md) for cross-platform verification (`reproduce_all.py --mode verify`) and full end-to-end reproduction (`reproduce_all.py --mode full`).

---

## References

- J. M. Baden (2011), *Efficient Optimization of the Merit Factor of Long Binary Sequences*, IEEE Trans. Inf. Theory 57(12), 8084–8094.
- P. Borwein, K.-K. S. Choi, J. Jedwab (2004), *Binary sequences with merit factor greater than 6.34*, IEEE Trans. Inf. Theory 50(12), 3234–3249.
- P. Borwein, R. Ferguson, J. Knauer (2008), *The merit factor problem*, in *Number Theory and Polynomials*, LMS Lecture Note Series 352, Cambridge Univ. Press, pp. 52–70.
- B. Bošković, F. Brglez, J. Brest (2016–2018), *A GitHub Archive for Solvers and Best Known Solutions of the LABS Problem*, `https://github.com/borkob/git_labs`.
- M. Dayan (2026), *31 new best-known low-autocorrelation binary sequences, found with one free GPU*, `https://github.com/mdayan8/labs-continuation` (accessed Dec 2026).
- M. Dimitrov (2022), *New Classes of Binary Sequences with High Merit Factor*, `arXiv:2206.12070`.
- M. J. E. Golay (1972), *A class of finite binary sequences with alternate auto-correlation values equal to zero*, IEEE Trans. Inf. Theory 18(3), 449–450.
- T. Høholdt, H. E. Jensen (1988), *Determination of the merit factor of Legendre sequences*, IEEE Trans. Inf. Theory 34(1), 161–164.
- J. Jedwab, D. J. Katz, K.-U. Schmidt (2013a), *Advances in the merit factor problem for binary sequences*, J. Combin. Theory Ser. A 120(4), 882–906.
- J. Jedwab, D. J. Katz, K.-U. Schmidt (2013b), *Littlewood polynomials with small $L^4$ norm*, Adv. Math. 241, 127–136.
- J. Jedwab, K.-U. Schmidt (2010), *The merit factor of binary sequence families constructed from m-sequences*, Contemporary Mathematics 518, 265–278.
- D. J. Katz (2013), *Asymptotic $L^4$ norm of polynomials derived from characters*, Pacific J. Math. 263(2), 373–398.
- T. Packebusch, S. Mertens (2016), *Low autocorrelation binary sequences*, J. Phys. A: Math. Theor. 49(16), 165001 (`arXiv:1512.02475`; OEIS `A102780`).
- B. Pšeničnik, R. Mlinarič, J. Brest, B. Bošković (2025), *Dual-Step Optimization for Binary Sequences with High Merit Factors*, Digital Signal Processing 165, 105316 (`arXiv:2409.07222`).
- B. Pšeničnik, B. Bošković, J. Popić, J. Brest (2026), *Prioritizing Search Space Regions in the Low Autocorrelation Binary Sequences Problem*, `arXiv:2607.09688`.
- W. M. Schmidt (1976), *Equations over Finite Fields: An Elementary Approach*, Lecture Notes in Mathematics Vol. 536, Springer-Verlag (Ch. II, Theorem 2G, p. 45).
- T. Xiong, J. I. Hall (2011), *Modifications of Modified Jacobi Sequences*, IEEE Trans. Inf. Theory 57(1), 493–504.
