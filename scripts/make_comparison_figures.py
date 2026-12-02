#!/usr/bin/env python3
"""Generate paper-ready placeholder figures for the common-condition benchmark.

The figures are deliberately *schematic*: they show the panels, axes, labels and
status encoding that the final analysis will populate.  Every value that is not
yet produced is marked in red as ``TBD`` / ``provisional`` so that the source of
the missing number is unambiguous.  When the final rows exist, replace the
``PLACEHOLDER`` branches with the arrays read from the condition record.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

RED = "#c0392b"
GREY = "#d9d9d9"
BLUE = "#4c72b0"
LIGHT = "#eef3f8"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

OUT = Path(__file__).resolve().parents[2] / "latex" / "pic" / "experiments" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def _cell(ax, x, y, kind: str) -> None:
    """Draw one status cell: E executed, T target, - not applicable."""
    if kind == "E":
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=BLUE, alpha=0.72, edgecolor="white", lw=0.6))
        ax.text(x, y, "E", ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
    elif kind == "T":
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="white", edgecolor=RED, lw=0.7, ls=(0, (2, 1))))
        ax.text(x, y, "T", ha="center", va="center", color=RED, fontsize=6.5, fontweight="bold")
    else:
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=GREY, alpha=0.55, edgecolor="white", lw=0.6))
        ax.text(x, y, "\u2013", ha="center", va="center", color="#777777", fontsize=6.5)


def execution_matrix(ax) -> None:
    methods = [
        "LEAP", "TDRL", "NCTRL", "iVAE", "MOSAIC", "CaDRe",
        "CITRIS", "iCITRIS", "CRN", "CEPAE", "CaTSG",
        "SYNC", "DANN", "ERM", "Ridge", "CausalGAN",
    ]
    themes = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    status = {
        "LEAP": "E T - - - - -",
        "TDRL": "E T - - - - -",
        "NCTRL": "E T - - - - -",
        "iVAE": "E E - - - - -",
        "MOSAIC": "E - - - - - -",
        "CaDRe": "E - - - - - -",
        "CITRIS": "- E - - - - T",
        "iCITRIS": "- E - - - - T",
        "CRN": "- - E T - - -",
        "CEPAE": "- - E T - - -",
        "CaTSG": "- - E T - - -",
        "SYNC": "- - - - E - -",
        "DANN": "- - - - E - -",
        "ERM": "- - - - E - -",
        "Ridge": "- - - E - - -",
        "CausalGAN": "- - - - - T E",
    }
    for i, method in enumerate(methods):
        for j, theme in enumerate(themes):
            _cell(ax, j, i, status[method].split()[j])
    ax.set_xlim(-0.5, len(themes) - 0.5)
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.set_xticks(range(len(themes)))
    ax.set_xticklabels(themes)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_title("(a) Execution coverage by theme")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=BLUE, alpha=0.72, edgecolor="white"),
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=RED, ls=(0, (2, 1))),
        Rectangle((0, 0), 1, 1, facecolor=GREY, alpha=0.55, edgecolor="white"),
    ]
    ax.legend(handles, ["executed", "target", "not applicable"], loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, handlelength=1.1)


def paired_heatmap(ax) -> None:
    methods = ["LEAP", "TDRL", "NCTRL", "CITRIS", "iCITRIS", "CRN", "CEPAE", "SYNC"]
    themes = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    data = np.zeros((len(methods), len(themes)))
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(methods)):
        for j in range(len(themes)):
            ax.text(j, i, "TBD", ha="center", va="center", color=RED, fontsize=6.2, fontweight="bold")
    ax.set_xticks(range(len(themes)))
    ax.set_xticklabels(themes)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_title("(b) Paired effect vs common baseline")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("normalised $\\Delta$ (provisional)", color=RED, fontsize=6.5)
    cb.ax.tick_params(labelsize=6)


def profile(ax) -> None:
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("tolerance $\\tau$")
    ax.set_ylabel("fraction of tasks within $\\tau$")
    ax.set_title("(c) Performance profile")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for name, y in [("LEAP", 0.78), ("NCTRL", 0.72), ("CRN", 0.66), ("SYNC", 0.58)]:
        ax.plot([0.02], [y], marker="o", ms=3, color=RED, alpha=0.55)
        ax.text(0.035, y, f"{name}: TBD", color=RED, va="center", fontsize=6.3)
    ax.text(0.98, 0.04, "curves generated after final runs", transform=ax.transAxes,
            ha="right", va="bottom", color=RED, fontsize=6.2, style="italic")


def forest(ax) -> None:
    themes = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, len(themes) - 0.4)
    ax.set_yticks(range(len(themes)))
    ax.set_yticklabels(themes)
    ax.set_xlabel("average paired effect (common $-$ baseline)")
    ax.set_title("(d) Thematic synthesis")
    ax.grid(True, axis="x", color="#e6e6e6", lw=0.6)
    for i in range(len(themes)):
        ax.plot(0, i, marker="o", ms=4, mfc="white", mec=RED, mew=0.9)
        ax.text(0.05, i, "TBD", color=RED, va="center", fontsize=6.2, fontweight="bold")
    ax.text(0.02, 0.98, "point + interval after final runs", transform=ax.transAxes,
            va="top", color=RED, fontsize=6.2, style="italic")


def ablation(ax) -> None:
    methods = ["LEAP ($u$)", "TDRL ($u$)", "CITRIS ($I_t$)", "iCITRIS ($I_t$)", "NCTRL ($u$)", "CRN (factual)"]
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xlabel("$\\Delta$ (common $-$ native)")
    ax.set_title("(e) Information / assumption ablation")
    ax.grid(True, axis="x", color="#e6e6e6", lw=0.6)
    for i in range(len(methods)):
        ax.plot(0, i, marker="o", ms=4, mfc="white", mec=RED, mew=0.9)
        ax.text(0.04, i, "TBD", color=RED, va="center", fontsize=6.2, fontweight="bold")


def cost(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.5, 500)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("GPU-hours (log scale)")
    ax.set_ylabel("primary metric")
    ax.set_title("(f) Cost and robustness")
    ax.grid(True, which="both", color="#e6e6e6", lw=0.6)
    for name, x, y in [("LEAP", 40, 0.72), ("NCTRL", 32, 0.70), ("CRN", 8, 0.66), ("SYNC", 2.5, 0.58)]:
        ax.plot(x, y, marker="o", ms=3, mfc="white", mec=RED, mew=0.9)
        ax.text(x * 1.15, y, f"{name}: TBD", color=RED, fontsize=6.2, va="center")
    ax.text(0.98, 0.04, "points after final runs", transform=ax.transAxes,
            ha="right", va="bottom", color=RED, fontsize=6.2, style="italic")


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.4), constrained_layout=True)
    execution_matrix(axes[0, 0])
    paired_heatmap(axes[0, 1])
    profile(axes[1, 0])
    forest(axes[1, 1])
    fig.text(0.5, -0.015, "PROVISIONAL: schematic axes, labels and status encoding; red entries are populated by the final condition records.",
             ha="center", va="top", color=RED, fontsize=6.8, style="italic")
    fig.savefig(OUT / "comparison_overview.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), constrained_layout=True)
    ablation(axes[0])
    cost(axes[1])
    fig.text(0.5, -0.02, "PROVISIONAL: the red markers are placeholders; replace them with the executed native/common and cost rows.",
             ha="center", va="top", color=RED, fontsize=6.8, style="italic")
    fig.savefig(OUT / "comparison_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / 'comparison_overview.pdf'}")
    print(f"wrote {OUT / 'comparison_diagnostics.pdf'}")


if __name__ == "__main__":
    main()
