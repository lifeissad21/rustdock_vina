#!/usr/bin/env python3
"""Generate v0.3.0 engine overhaul runtime, memory, and stage-speedup figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/results/v0.3.0"


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titleweight": "bold",
            "svg.fonttype": "none",
            "svg.hashsalt": "rustdock-vina-v030",
        }
    )


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def plot_runtime_and_memory():
    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(11.8, 4.9), layout="constrained")

    groups = ["Rust CPU", "Rust Metal"]
    x = np.arange(len(groups))
    w = 0.25

    c_base = "#64748b"
    c_exact = "#2563eb"
    c_fast = "#0d9488"

    # Left panel: Wall time (s) — Metal uses warm-cache v0.3.0 steady-state with cold noted in subtitle/labels
    t_base = [19.15, 8.14]
    t_exact = [7.02, 3.19]  # Metal cold: 3.74s, warm: 3.19s
    t_fast = [6.85, 3.27]   # Metal cold: 3.68s, warm: 3.27s

    b0 = ax_t.bar(x - w, t_base, width=w, label="Baseline (v0.2.0)", color=c_base)
    b1 = ax_t.bar(x, t_exact, width=w, label="v0.3.0 exact (bit-exact)", color=c_exact)
    b2 = ax_t.bar(x + w, t_fast, width=w, label="v0.3.0 fast (f32 search)", color=c_fast)

    ax_t.bar_label(b0, labels=["19.15 s", "8.14 s"], fontsize=9, padding=3, color="#334155")
    ax_t.bar_label(
        b1,
        labels=["7.02 s\n(2.73×)", "3.19 s*\n(2.55×)"],
        fontsize=8.8,
        fontweight="bold",
        padding=3,
        color="#1d4ed8",
    )
    ax_t.bar_label(
        b2,
        labels=["6.85 s\n(2.80×)", "3.27 s*\n(2.49×)"],
        fontsize=8.8,
        fontweight="bold",
        padding=3,
        color="#0f766e",
    )

    ax_t.set_xticks(x, groups)
    ax_t.set_ylabel("Wall time (seconds, lower is better)")
    ax_t.set_ylim(0, 23.0)
    ax_t.set_title("End-to-end docking time", loc="left", pad=10)
    ax_t.grid(axis="y", alpha=0.16)
    ax_t.set_axisbelow(True)

    # Right panel: Peak RSS (MB)
    m_base = [206.0, 204.7]
    m_exact = [23.0, 33.8]
    m_fast = [21.6, 34.5]

    mb0 = ax_m.bar(x - w, m_base, width=w, label="Baseline (v0.2.0)", color=c_base)
    mb1 = ax_m.bar(x, m_exact, width=w, label="v0.3.0 exact (bit-exact)", color=c_exact)
    mb2 = ax_m.bar(x + w, m_fast, width=w, label="v0.3.0 fast (f32 search)", color=c_fast)

    ax_m.bar_label(mb0, labels=["206.0 MB", "204.7 MB"], fontsize=9, padding=3, color="#334155")
    ax_m.bar_label(
        mb1,
        labels=["23.0 MB\n(−88.8%)", "33.8 MB\n(−83.5%)"],
        fontsize=8.3,
        fontweight="bold",
        padding=3,
        color="#1d4ed8",
    )
    ax_m.bar_label(
        mb2,
        labels=["21.6 MB\n(−89.5%)", "34.5 MB\n(−83.1%)"],
        fontsize=8.3,
        fontweight="bold",
        padding=3,
        color="#0f766e",
    )

    ax_m.set_xticks(x, groups)
    ax_m.set_ylabel("Peak memory / RSS (MB, lower is better)")
    ax_m.set_ylim(0, 245.0)
    ax_m.set_title("Peak resident memory (RSS)", loc="left", pad=10)
    ax_m.grid(axis="y", alpha=0.16)
    ax_m.set_axisbelow(True)

    handles, labels = ax_t.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
    )
    fig.suptitle(
        "RustDock Vina v0.3.0 vs. v0.2.0 baseline (1iep, Apple M3)",
        fontsize=13.5,
        fontweight="bold",
        x=0.5,
        y=1.13,
    )
    fig.supxlabel(
        "Apple M3 · 1iep (40 movable atoms, 498 pairs) · 8 CPU threads · exhaustiveness 4 · seed 42 · *Metal warm cache (cold: 3.74 s / 3.68 s)",
        fontsize=9,
        color="#475569",
    )
    save(fig, "runtime-memory")


def plot_stage_speedups():
    stages = [
        ("Type tables (Precalculate)", 72.20, 0.45, "#2563eb"),
        ("Metal init & compile (warm)", 2136.0, 59.5, "#0d9488"),
        ("Pair tables (PrecalculateByAtom)", 20.89, 1.04, "#2563eb"),
        ("Explicit NonCache refinement", 30.43, 3.52, "#2563eb"),
        ("Metal init & compile (cold)", 2136.0, 258.0, "#0d9488"),
        ("Affinity map population", 138.4, 43.5, "#2563eb"),
        ("Metal GPU search", 5445.0, 2795.0, "#0d9488"),
        ("CPU 2k-step MC chain (evalbench)", 369.0, 293.5, "#2563eb"),
    ]
    # Reverse so fastest appears at top
    stages = list(reversed(stages))

    names = [s[0] for s in stages]
    speedups = [s[1] / s[2] for s in stages]
    colors = [s[3] for s in stages]

    fig, ax = plt.subplots(figsize=(10.2, 4.6), layout="constrained")
    y = np.arange(len(stages))
    bars = ax.barh(y, speedups, height=0.62, color=colors)

    ax.set_xscale("log")
    ax.set_xlim(1.0, 1200.0)
    ax.set_yticks(y, names)
    ax.set_xlabel("Speedup factor vs. baseline (log scale, higher is better)")
    ax.set_title("Stage-by-stage speedups on 1iep (RUSTDOCK_TIMING=1)", loc="left", pad=12)
    ax.grid(axis="x", which="major", alpha=0.18)
    ax.set_axisbelow(True)

    for bar, (_, before, after, _) in zip(bars, stages):
        sp = before / after
        fmt_b = f"{before:,.0f}" if before >= 1000 else f"{before:.2f}" if before < 100 else f"{before:.1f}"
        fmt_a = f"{after:,.0f}" if after >= 1000 else f"{after:.2f}" if after < 10 else f"{after:.1f}"
        sp_txt = f"{sp:.0f}×" if sp >= 50 else f"{sp:.1f}×" if sp >= 10 else f"{sp:.2f}×"
        ax.text(
            bar.get_width() * 1.10,
            bar.get_y() + bar.get_height() / 2.0,
            f"{sp_txt}  ({fmt_b} → {fmt_a} ms)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#1e293b",
        )

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color="#2563eb", label="CPU / shared engine"),
            Patch(color="#0d9488", label="Metal GPU path"),
        ],
        frameon=False,
        loc="lower right",
    )
    fig.supxlabel(
        "Apple M3 · 1iep · measured with RUSTDOCK_TIMING=1 and evalbench",
        fontsize=9,
        color="#475569",
    )
    save(fig, "stage-speedups")


if __name__ == "__main__":
    setup_style()
    plot_runtime_and_memory()
    plot_stage_speedups()
    print(f"Saved v0.3.0 figures to {OUT}")
