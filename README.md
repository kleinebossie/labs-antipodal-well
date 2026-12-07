[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24920414.svg)](https://doi.org/10.5281/zenodo.24920414)

# The Antipodal Square-Well Mechanism in Appended Legendre & Modified Jacobi Sequences (LABS Archive, L = 528–2000)

Standalone public release of the manuscript, formal proofs, zero-dependency pure-Python exact integer verifiers, GPU discovery/analysis scripts, and **1,075 independently certified Low Autocorrelation Binary Sequences (LABS)** across $L \in [528, 2000]$ (computed in ~20 minutes on a single 8 GB laptop GPU).

- **Preprint PDF:** [`paper/main.pdf`](./paper/main.pdf) · **Markdown Mirror:** [`PAPER_DRAFT.md`](./PAPER_DRAFT.md) · **LaTeX Source:** [`paper/main.tex`](./paper/main.tex) · [`paper/references.bib`](./paper/references.bib)
- **Formal Proofs:** [`THEOREM_ANTIPODAL_WELL.md`](./THEOREM_ANTIPODAL_WELL.md)
- **Certified Sequence Archive:** [`results/NEW_RECORDS.tsv`](./results/NEW_RECORDS.tsv) (1,075 sequences; 100% pure-Python integer verified)
- **License:** MIT (code) / CC BY 4.0 (manuscript, figures, certified datasets) — see [`LICENSE`](./LICENSE) and [`CITATION.cff`](./CITATION.cff)

![Antipodal Square-Well Mechanism](./results/antipodal_mechanism.png)

## Key Findings

1. **The Antipodal Square-Well Mechanism (Proved):** Periodically appending ~5.8% of a shifted Legendre sequence (or Modified Jacobi sequence of period $N = pq$) creates an exact 3-level step function in the single-bit flip energy change $\Delta E(i)/(4L)$, opening a sharp $-0.5273$ cliff (**observed ~2:1 energy barrier drop** from $+1.06$ to $+0.53$) confined strictly to the central **5.47%** window $I_{\mathrm{anti}} \approx [0.4727, 0.5273]$. Under steepest descent, $>99.5\%$ of all active Legendre bit flips occur inside $I_{\mathrm{anti}}$ (e.g. `303 / 303` flips at $L = 211{,}575$).
2. **Opposite-Sign Skewness Symmetry ($\operatorname{Skew}(\Delta E \mid I_{\mathrm{anti}}) \approx -c\,\chi_N(-1)$):** Unifies three previously separate regimes — explaining Baden's (2011) $\approx 6.3758$ Legendre limit ($p \equiv 1 \pmod 4$), opposite-class / twin-prime Jacobi underperformance ($\chi_{pq}(-1) = -1$), and same-class ($p \equiv q \pmod 4$) Modified Jacobi reaching **$F = 6.4468\text{–}6.4491$** at $L \approx 205{,}700$ (explaining Baden's $\approx 6.4382$ limit via $p,q$-periodic exterior outliers).
3. **1,075 Independently Certified Sequences ($L = 528\text{–}2000$):**

| Disjoint Benchmark Regime | Certified Count | Exact $F > F_{\mathrm{BCJ}}$ | Highlights |
|---|---:|---:|---|
| Beat published search: `mdayan8` (2026) | **12** | 12 | `L=528`: $F=7.0585$ (`-92 E`); `L=536`: $F=6.5212$ (`+0.1504 F`, `-520 E`) |
| Beat published search: Dimitrov (2022) | **1** | 1 | `L=1006`: $E=79{,}491$, $F=6.365727$ vs. $6.3568$ (`-112 E`) |
| Open mid-range gap `L = 537..566` (vs. BCJ $\pm 1$) | **21 / 30** | 10 | `L=564`: $F=6.4502$; `L=566`: $F=6.4549$ (`-512 E`) |
| Open frontier `L = 587..1100` (vs. BCJ $\pm 1$) | **317** | 194 | `L=805`: $F=6.4291$ (`+0.1437 F`); `L=972`: `-1540 E` |
| Extended frontier `L = 1101..2000` (vs. BCJ $\pm 1$) | **724 / 900** | 599 | `L=1620` (Jacobi `37×41`): **$F=6.4481$**; `L=1743`: `-3692 E` |
| **Grand Total (`L = 528..2000`)** | **1,075** | **816** | **323** $> 6.3758$ (Baden Leg.); **26** $> 6.4382$ (14 cont. + 12 Jacobi `37×41`) |

## Quick Zero-Dependency Verification (CPU Only, Python 3.10+ Stdlib)

```bash
# Verify all 1,075 rows of results/NEW_RECORDS.tsv directly (~15s)
python3 verify_tsv.py

# Full read-only cross-table certification + 1,074 external reference bitstrings (~30s)
python3 certify_all_records.py --check
```

## Full Verification Suite (Records + Theorems + Modified Jacobi + Figures)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python reproduce_all.py --mode verify
```

See [`REPRODUCE.md`](./REPRODUCE.md) for full Linux/macOS/Windows verification, end-to-end GPU reproduction (`~20 min`), and LaTeX build instructions.
