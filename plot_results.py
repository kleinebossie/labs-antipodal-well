#!/usr/bin/env python3
"""
Generate publication-grade figures for the LABS manuscript:
  1. antipodal_mechanism.png    — Antipodal Square-Well Energy Barrier (observed ~2:1 drop) at
                                  p = 100,049 (L = 105,834) + window-aligned 144-prime negative-delta
                                  profile with zero coarse-bin edge straddling.
  2. waterfall_scaling_law.png  — Uniform single-point (t*, f*) scaling from L = 106 to L = 211,575
                                  for Legendre (p == 1, 3 mod 4) AND Modified Jacobi (p == q, p != q mod 4),
                                  with Baden (2011) Legendre (~6.3758) & Modified Jacobi (~6.4382) lines.
  3. merit_factor_frontier.png  — Panel 1: Mid-range gap & published search records beaten (L = 525..615).
                                  Panel 2: Zoomed long frontier (L = 600..2000, y in [6.22, 6.48])
                                  clearly showing Legendre+PMBC and Modified Jacobi gains over BCJ Legendre.

Supports --out-dir <path> so non-mutating verification can test figure generation in a temp folder.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from certify_all_records import load_external_best

BCJ_F = 6.34206172
BADEN_LEG_F = 6.3758
BADEN_JAC_F = 6.4382


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    })


def plot_frontier(root: pathlib.Path, out_dir: pathlib.Path) -> None:
    ext = load_external_best(root / "reference_data")
    wb_data = json.loads((root / "results" / "world_records_beaten.json").read_text(encoding="utf-8"))
    recs = wb_data["new_world_records"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 8.8), dpi=180)

    # --- Panel 1: Zoom on L = 525..615 ---
    Ls1 = [L for L in range(525, 616) if L in ext]
    ext_F1 = [ext[L][1] for L in Ls1]
    pub_L1, pub_F1 = [], []
    leg_L1, leg_F1 = [], []
    for k, r in sorted(recs.items(), key=lambda kv: int(kv[0])):
        L = int(k)
        if not (525 <= L <= 615):
            continue
        src = ext[L][2]
        if "mdayan8/labs-continuation" in src or "arXiv:" in src:
            pub_L1.append(L)
            pub_F1.append(r["merit_factor"])
        else:
            leg_L1.append(L)
            leg_F1.append(r["merit_factor"])

    ax1.axvspan(537, 566, color="#e8f4f8", alpha=0.85, label="Open gap $L \\in [537, 566]$")
    ax1.axhline(BCJ_F, color="#7f8c8d", linestyle="--", linewidth=1.1, label=r"BCJ Legendre limit ($F_{\mathrm{BCJ}} = 6.3421$)")
    ax1.plot(Ls1, ext_F1, color="#555555", linewidth=1.35, alpha=0.88, label="Best prior published / classical BCJ Legendre")
    ax1.scatter(leg_L1, leg_F1, color="#1f77b4", s=26, zorder=5, label=f"Beat classical BCJ Legendre ({len(leg_L1)} in 525..615)")
    ax1.scatter(pub_L1, pub_F1, color="#d62728", marker="D", s=34, zorder=6, label=f"Beat published search tables ({len(pub_L1)} in 525..615)")
    ax1.set_title(r"Mid-Range Gap & Published Search Records Improved ($L = 525$–$615$)", fontweight="bold")
    ax1.set_xlabel(r"Sequence Length $L$")
    ax1.set_ylabel(r"Golay Merit Factor $F(S)$")
    ax1.set_xlim(524, 616)
    ax1.set_ylim(6.18, 7.38)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", framealpha=0.94)

    # --- Panel 2: Zoomed Long Frontier L = 600..2000 (readable y-axis!) ---
    Ls2 = [L for L in range(600, 2001) if L in ext]
    ext_F2 = [ext[L][1] for L in Ls2]
    leg_L2, leg_F2 = [], []
    jac_L2, jac_F2 = [], []
    pub_L2, pub_F2 = [], []
    for k, r in sorted(recs.items(), key=lambda kv: int(kv[0])):
        L = int(k)
        if not (600 <= L <= 2000):
            continue
        if "arXiv:2206.12070" in ext[L][2]:
            pub_L2.append(L)
            pub_F2.append(r["merit_factor"])
        elif "mod_jacobi" in r["method"]:
            jac_L2.append(L)
            jac_F2.append(r["merit_factor"])
        else:
            leg_L2.append(L)
            leg_F2.append(r["merit_factor"])

    ax2.axhline(BCJ_F, color="#7f8c8d", linestyle="--", linewidth=1.1, label=r"BCJ Legendre limit ($6.3421$)")
    ax2.axhline(BADEN_LEG_F, color="#9467bd", linestyle=":", linewidth=1.3, label=r"Baden (2011) Legendre limit ($\approx 6.3758$)")
    ax2.axhline(BADEN_JAC_F, color="#e377c2", linestyle="-.", linewidth=1.2, label=r"Baden (2011) Mod. Jacobi limit ($\approx 6.4382$)")
    ax2.plot(Ls2, ext_F2, color="#666666", linewidth=0.9, alpha=0.72, label="Classical BCJ Legendre baseline (incl. Dimitrov 2022 at $L=1006$–$1010$)")
    ax2.scatter(leg_L2, leg_F2, color="#1f77b4", s=9, alpha=0.88, zorder=4, label=f"Certified Legendre waterfall / PMBC ({len(leg_L2):,})")
    ax2.scatter(jac_L2, jac_F2, color="#2ca02c", marker="^", s=24, alpha=0.95, zorder=5, label=f"Certified Modified Jacobi ($p \\equiv q$ mod 4, {len(jac_L2)})")
    if pub_L2:
        ax2.scatter(pub_L2, pub_F2, color="#d62728", marker="D", s=44, zorder=6, label=r"Beats Dimitrov 2022 ($L=1006$: $F=6.3657$)")
    ax2.set_title(
        f"Zoomed Long-Length Certified Archive ($L = 600$–$2000$; {len(recs):,} Total Certified Sequences in $L = 528$–$2000$)",
        fontweight="bold",
    )
    ax2.set_xlabel(r"Sequence Length $L$")
    ax2.set_ylabel(r"Golay Merit Factor $F(S)$")
    ax2.set_xlim(595, 2015)
    ax2.set_ylim(6.21, 6.485)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", ncol=2, fontsize=7.8, framealpha=0.94)

    fig.tight_layout()
    out = out_dir / "merit_factor_frontier.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_scaling_law(root: pathlib.Path, out_dir: pathlib.Path) -> None:
    sc_path = root / "results" / "waterfall_scaling_law.json"
    if not sc_path.exists():
        return
    data = json.loads(sc_path.read_text(encoding="utf-8"))["results"]
    p1 = sorted([r for r in data if r["p_mod_4"] == 1], key=lambda x: x["L"])
    p3 = sorted([r for r in data if r["p_mod_4"] == 3], key=lambda x: x["L"])

    mj_path = root / "results" / "modified_jacobi_analysis.json"
    mj_pos, mj_neg = [], []
    if mj_path.exists():
        mj_rows = json.loads(mj_path.read_text(encoding="utf-8"))["results"]
        mj_pos = sorted([r for r in mj_rows if r["chi_neg1"] == 1], key=lambda x: x["L"])
        mj_neg = sorted([r for r in mj_rows if r["chi_neg1"] == -1], key=lambda x: x["L"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)

    L1 = [r["L"] for r in p1]
    raw1 = [r["raw_best_F"] for r in p1]
    wf1 = [r["waterfall_F"] for r in p1]
    L3 = [r["L"] for r in p3]
    wf3 = [r["waterfall_F"] for r in p3]

    ax1.axhline(BCJ_F, color="#7f8c8d", linestyle="--", linewidth=1.1, label=r"BCJ limit ($6.3421$)")
    ax1.axhline(BADEN_LEG_F, color="#9467bd", linestyle=":", linewidth=1.35, label=r"Baden (2011) Legendre ($\approx 6.3758$)")
    ax1.axhline(BADEN_JAC_F, color="#e377c2", linestyle="-.", linewidth=1.25, label=r"Baden (2011) Mod. Jacobi ($\approx 6.4382$)")
    ax1.plot(L1, raw1, "o--", color="#ff7f0e", markersize=3.8, alpha=0.68, label=r"Raw BCJ Legendre ($p \equiv 1$ mod 4)")
    ax1.plot(L1, wf1, "o-", color="#d62728", markersize=4.8, linewidth=1.6, label=r"Post-waterfall Legendre ($p \equiv 1$ mod 4)")
    ax1.scatter(L3, wf3, marker="s", color="#2ca02c", s=34, zorder=5, label=r"Post-waterfall Legendre ($p \equiv 3$ mod 4)")
    if mj_pos:
        ax1.scatter(
            [r["L"] for r in mj_pos],
            [r["waterfall_F"] for r in mj_pos],
            marker="^",
            color="#1f77b4",
            s=46,
            zorder=6,
            label=r"Post-waterfall Mod. Jacobi ($\chi_{pq}(-1)=+1$)",
        )
    if mj_neg:
        ax1.scatter(
            [r["L"] for r in mj_neg],
            [r["waterfall_F"] for r in mj_neg],
            marker="v",
            color="#8c564b",
            s=36,
            zorder=5,
            label=r"Post-waterfall Mod. Jacobi ($\chi_{pq}(-1)=-1$)",
        )
    ax1.set_xscale("log")
    ax1.set_title(
        f"Uniform Single-Point $(t^*, f^*)$ Scaling ($L = {min(L1)}$–${max(L1):,}$)",
        fontweight="bold",
    )
    ax1.set_xlabel(r"Sequence Length $L$ (log scale)")
    ax1.set_ylabel(r"Golay Merit Factor $F(S)$")
    ax1.set_ylim(5.48, 6.49)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.4, framealpha=0.94)
    ax1.text(
        0.02,
        0.025,
        r"Below $y=5.48$: twin-prime $29{\times}31$ ($F{=}5.115$), $41{\times}43$ ($F{=}5.430$)",
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    # Panel 2: Flip count vs L for uniform (t*, f*) Legendre p=1 & 3 mod 4 (break lines at k=0 gaps; list ALL zero-flip lengths!)
    p1_500 = [r for r in p1 if r["L"] >= 500]
    p1_zero = [r for r in p1_500 if r["nonzero_flip_count"] == 0]
    L1_all = [r["L"] for r in p1_500]
    n1_all = [float(r["nonzero_flip_count"]) if r["nonzero_flip_count"] > 0 else np.nan for r in p1_500]

    p3_500 = [r for r in p3 if r["L"] >= 500]
    p3_zero = [r for r in p3_500 if r["nonzero_flip_count"] == 0]
    L3_all = [r["L"] for r in p3_500]
    n3_all = [float(r["nonzero_flip_count"]) if r["nonzero_flip_count"] > 0 else np.nan for r in p3_500]

    ax2.plot(L1_all, n1_all, "o-", color="#d62728", markersize=4.8, linewidth=1.5, label=r"Legendre $p \equiv 1$ mod 4: $k(L)$")
    if p3_500:
        ax2.plot(
            L3_all,
            n3_all,
            "s--",
            color="#2ca02c",
            markersize=4.5,
            linewidth=1.2,
            alpha=0.85,
            label=r"Legendre $p \equiv 3$ mod 4: $k(L)$",
        )
    L_ref = np.array([500, max(L1_all)], dtype=float)
    ax2.plot(L_ref, 0.00125 * L_ref, "--", color="#1f77b4", linewidth=1.3, label=r"Linear reference: $0.00125\,L$ ($\approx 2.3\%$ of $I_{\mathrm{anti}}$)")
    if p1_zero or p3_zero:
        z1 = ", ".join(str(r["L"]) for r in p1_zero)
        z3 = ", ".join(str(r["L"]) for r in p3_zero)
        ax2.text(
            0.97,
            0.04,
            f"Omitted ($k=0$ on log y-axis):\n$p\\equiv 1$: $L\\in\\{{{z1}\\}}$\n$p\\equiv 3$: $L\\in\\{{{z3}\\}}$",
            transform=ax2.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9fa", edgecolor="#cccccc"),
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title(r"Non-Zero Waterfall Flips $k(L)$ vs. Length ($L \geq 500$)", fontweight="bold")
    ax2.set_xlabel(r"Sequence Length $L$ (log scale)")
    ax2.set_ylabel(r"Non-Zero Flipped Bits $k(L)$ (log scale)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

    fig.tight_layout()
    out = out_dir / "waterfall_scaling_law.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_antipodal_mechanism(root: pathlib.Path, out_dir: pathlib.Path) -> None:
    mp_path = root / "results" / "midpoint_mechanism.json"
    if not mp_path.exists():
        return
    sp = json.loads(mp_path.read_text(encoding="utf-8"))
    s1 = sp["p_1mod4"]
    s3 = sp["p_3mod4"]
    f100 = sp["fine_100k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

    # Panel 1: Square-well energy barrier at p = 100,049 (L = 105,834)
    xf = f100["x"]
    lo_a, hi_a = f100["antipodal_lo"], f100["antipodal_hi"]
    ax1.axvspan(lo_a, hi_a, color="#fdebd0", alpha=0.88, label=rf"$I_{{\mathrm{{anti}}}} = [{lo_a:.4f},\, {hi_a:.4f}]$")
    ax1.axhline(0.0, color="#333333", linestyle="--", linewidth=1.1, label=r"Instability threshold ($\Delta E = 0$)")
    ax1.plot(xf, f100["mean_delta_over_4L"], "-", color="#1f77b4", linewidth=2.0, label=r"Bin mean $\overline{\Delta E}/(4L)$ (cliff $-0.527$; obs. $\approx 2{:}1$)")
    ax1.plot(xf, f100["min_delta_over_4L"], "-", color="#d62728", linewidth=1.7, label=r"Bin $\min(\Delta E)/(4L)$")
    ax1.set_title(rf"Antipodal Square-Well Barrier ($p = {f100['p']:,},\, L = {f100['L']:,}$)", fontweight="bold")
    ax1.set_xlabel(r"Normalized Bit Position ($i / L$)")
    ax1.set_ylabel(r"Normalized Flip Energy Change $\Delta E(i) / (4L)$")
    ax1.set_xlim(0.20, 0.80)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.95)

    # Panel 2: Window-aligned bins — ZERO bins straddling the cliff edges [0.4727, 0.5273]!
    edges = np.array(sp["bin_edges"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    lo_th = sp["operating_point"]["lo_theo"]
    hi_th = sp["operating_point"]["hi_theo"]
    p1_in = 100.0 * s1["exact_in_window_neg_prob"]
    p3_in = 100.0 * s3["exact_in_window_neg_prob"]
    ratio = p1_in / p3_in if p3_in > 0 else float("inf")

    ax2.axvspan(lo_th, hi_th, color="#fdebd0", alpha=0.88, label=rf"$I_{{\mathrm{{anti}}}} \approx [{lo_th:.4f},\, {hi_th:.4f}]$")
    half_w = 0.44 * widths
    ax2.bar(
        centers - half_w / 2,
        [100.0 * v for v in s1["neg_delta_prob"]],
        width=half_w,
        color="#d62728",
        alpha=0.92,
        label=rf"$p \equiv 1$ mod 4 ($N={s1['num_primes']}$; {p1_in:.2f}% in $I_{{\mathrm{{anti}}}}$, {ratio:.1f}$\times$)",
    )
    ax2.bar(
        centers + half_w / 2,
        [100.0 * v for v in s3["neg_delta_prob"]],
        width=half_w,
        color="#2ca02c",
        alpha=0.92,
        label=rf"$p \equiv 3$ mod 4 ($N={s3['num_primes']}$; {p3_in:.2f}% in $I_{{\mathrm{{anti}}}}$)",
    )
    ax2.set_title(r"Window-Aligned $\mathbb{P}(\Delta E(i) < 0)$ (All 144 Primes in $[500, 1500]$)", fontweight="bold")
    ax2.set_xlabel(r"Normalized Bit Position ($i / L$)")
    ax2.set_ylabel(r"Positions with $\Delta E(i) < 0$ (%)")
    ax2.set_xlim(0.25, 0.75)
    ymax = max(100.0 * v for v in s1["neg_delta_prob"])
    ax2.set_ylim(0.0, ymax * 1.32)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

    fig.tight_layout()
    out = out_dir / "antipodal_mechanism.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate publication figures for the LABS research package")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to results/)")
    args = parser.parse_args()

    _setup_style()
    root = pathlib.Path(__file__).resolve().parent
    out_dir = pathlib.Path(args.out_dir).resolve() if args.out_dir else (root / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_frontier(root, out_dir)
    plot_scaling_law(root, out_dir)
    plot_antipodal_mechanism(root, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
