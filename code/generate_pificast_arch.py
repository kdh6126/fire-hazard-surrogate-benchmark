# -*- coding: utf-8 -*-
"""Simulator-grounded benchmark framework — paper Figure 1.
High-level flowchart (fire-only): shows the *form* of each stage and the two
benchmark axes, not specific algorithms. Author-produced (matplotlib only; no
external or AI-generated icons)."""
from __future__ import annotations
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans"})

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)

# cohesive, muted palette (used as border/accent; boxes are light-filled)
NAVY = "#1F3A5F"; BLUE = "#2E6CB4"; TEAL = "#2A8C82"; AMBER = "#C98A1B"
RED = "#B5484B"; PURPLE = "#6E5AA6"; GOLD = "#B08A2E"; GREY = "#6B7280"
INK = "#1C2431"          # dark text
BG = "#FFFFFF"

fig, ax = plt.subplots(figsize=(12.0, 7.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.axis("off"); fig.patch.set_facecolor(BG)


def tint(hexc, a=0.10):
    """light tint of a hex color over white (a = color strength, 0..1)."""
    h = hexc.lstrip("#"); r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    r = int(r + (255 - r) * (1 - a)); g = int(g + (255 - g) * (1 - a)); b = int(b + (255 - b) * (1 - a))
    return f"#{r:02x}{g:02x}{b:02x}"


def box(x, y, w, h, text, accent, fs=10, tc=None, bold=True, fill=None):
    tc = tc or INK
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.4",
                                linewidth=1.6, edgecolor=accent,
                                facecolor=fill or tint(accent, 0.10)))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(x1, y1, x2, y2, color=GREY, style="-|>", lw=2.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                                 linewidth=lw, color=color, shrinkA=3, shrinkB=3))


def band(x, y, w, h, label, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor=tint(color, 0.05), edgecolor=color, lw=1.3, ls=(0, (5, 3))))
    ax.text(x + 2.0, y + h - 1.7, label, ha="left", va="top", fontsize=11,
            color=color, fontweight="bold")


# ===== Stage 1: simulator-based reference (offline) =====
band(2, 70, 96, 27, "Stage 1  ·  Simulator-based reference (offline)", NAVY)
box(7, 82, 26, 9, "High-fidelity simulator\n(FDS, CFD reference)", BLUE, fs=10)
box(40, 82, 26, 9, "Fast simulator\n(FDS-calibrated CFAST)", TEAL, fs=10)
box(73, 82, 20, 9, "Structural model\n(OpenSees)", AMBER, fs=10)
arrow(33, 86.5, 40, 86.5, TEAL)
ax.text(36.5, 88.6, "calibrate", ha="center", fontsize=8.5, color=TEAL, style="italic")
box(7, 71.5, 59, 6.8, "Hazard-state curves  T(x, t)   +   damage grade  (HAZUS / Eurocode-informed rule)",
    BLUE, tc=NAVY, fs=9.5, fill=tint(BLUE, 0.07))
box(73, 71.5, 20, 6.8, "Structural\nresponse", AMBER, tc="#7a4d00", fs=9, fill=tint(AMBER, 0.10))
arrow(20, 82, 20, 78.3, BLUE); arrow(53, 82, 53, 78.3, TEAL)
arrow(83, 82, 83, 78.3, AMBER); arrow(73, 74.9, 66, 74.9, AMBER)

# ===== Stage 2: two benchmark axes =====
band(2, 33, 96, 33, "Stage 2  ·  Benchmark: forecast the hazard state from partial observation", BLUE)
ax.text(50, 61.8, "Axis A  —  data source", ha="center", fontsize=10.5, color=NAVY, fontweight="bold")
box(14, 54, 32, 5.6, "Single high-fidelity (FDS)", BLUE, tc=NAVY, fs=9.5, fill=tint(BLUE, 0.07))
box(54, 54, 32, 5.6, "Lightweight FDS / CFAST combination", TEAL, tc="#1b5e4f", fs=9.5, fill=tint(TEAL, 0.09))

ax.text(50, 51.6, "Axis B  —  forecasting model", ha="center", fontsize=10.5, color=NAVY, fontweight="bold")
box(8, 41, 40, 8.2, "Corpus-free (per-event)\nclassical baselines  +\nphysics-informed (PINN / PIKAN)", PURPLE, fs=9.2)
box(52, 41, 40, 8.2, "Corpus-trained\nmodern deep forecasters\n(linear / patch / convolutional)", BLUE, fs=9.2)
box(22, 33.4, 56, 5.6, "CD-PINN (proposed):  corpus-distilled physics-informed forecaster",
    GOLD, tc="#5d4708", fs=9.5, fill=tint(GOLD, 0.16))
arrow(24, 41, 34, 39.2, GOLD, lw=1.4)
arrow(72, 41, 66, 39.2, GOLD, lw=1.4)
arrow(50, 33.4, 50, 30.2, NAVY, lw=2.0)

# ===== Stage 3: evaluation / analysis =====
band(2, 6, 96, 24, "Stage 3  ·  Evaluation and analysis", RED)
box(6, 16, 27, 9, "Accuracy & cost\nforecast nRMSE,\nruntime, model size", NAVY, fs=9.3)
box(37, 16, 27, 9, "Robustness\ncorpus-size crossover,\nout-of-distribution shift", RED, fs=9.3)
box(68, 16, 26, 9, "Downstream damage\ngrade recovery,\nsimple vs. complex", PURPLE, fs=9.3)
arrow(33, 35.5, 19, 25.2, GREY); arrow(60, 35.5, 50, 25.2, GREY); arrow(72, 35.5, 81, 25.2, GREY)
box(14, 8, 72, 5.4, "When is forecasting complexity worth its cost?    "
    "sufficient corpus → data-driven;    scarce data → physics-informed",
    GOLD, tc=NAVY, fs=9.5, fill=tint(GOLD, 0.12))
arrow(50, 16, 50, 13.6, GREY)

fig.tight_layout()
fig.savefig(OUT / "fig1_pificast_architecture.png", dpi=200, bbox_inches="tight", facecolor=BG)
print("saved", OUT / "fig1_pificast_architecture.png")
