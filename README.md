# The Antipodal Square-Well Mechanism in Appended Legendre & Modified Jacobi Sequences (LABS Archive, L = 528–2000)

Standalone public release of the manuscript, pure-Python exact integer verifiers, GPU discovery/analysis scripts, and **1,075 independently certified Low Autocorrelation Binary Sequences (LABS)** across $L \in [528, 2000]$.

- **Preprint PDF:** [`paper/main.pdf`](./paper/main.pdf) (LaTeX source: [`paper/main.tex`](./paper/main.tex), BibTeX: [`paper/references.bib`](./paper/references.bib))
- **Formal Proofs:** [`THEOREM_ANTIPODAL_WELL.md`](./THEOREM_ANTIPODAL_WELL.md)
- **Certified Sequence Table:** [`results/NEW_RECORDS.tsv`](./results/NEW_RECORDS.tsv) (1,075 sequences; 100% pure-Python integer verified)
- **License:** MIT (code) / CC BY 4.0 (manuscript, figures, certified datasets) — see [`LICENSE`](./LICENSE) and [`CITATION.cff`](./CITATION.cff)

## Quick Zero-Dependency Verification (CPU Only, Python 3.10+ Stdlib)

```bash
# Verify all 1,075 rows of results/NEW_RECORDS.tsv directly (~15s)
python3 verify_tsv.py

# Full read-only cross-table certification + external reference bitstring check (~30s)
python3 certify_all_records.py --check
```

## Full Verification Suite (Records + Theorems + Modified Jacobi + Figures)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python reproduce_all.py --mode verify
```

See [`REPRODUCE.md`](./REPRODUCE.md) for full Linux/macOS/Windows verification, end-to-end GPU reproduction, and arXiv tarball instructions.
