"""System architecture diagram: data -> simulators -> structural GT -> validation
backbone -> PINN forecasting (physics ON vs OFF)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams["font.family"] = "DejaVu Sans"

fig, ax = plt.subplots(figsize=(13, 8.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

NAVY = "#1F3355"; RED = "#C0392B"; BLUE = "#1F6FB2"; GREEN = "#2E7D32"; GRAY = "#555"


def box(x, y, w, h, text, fc, tc="white", fs=10, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=2",
                                fc=fc, ec="black", lw=1.2, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
            fontsize=fs, fontweight="bold" if bold else "normal", zorder=3)


def arrow(x1, y1, x2, y2, c="black", lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                                 color=c, lw=lw, zorder=1))


# Title
ax.text(50, 97, "Building-Damage GT Pipeline  (Simulater_v1.0)", ha="center", fontsize=15, fontweight="bold", color=NAVY)

# Row 0: input
box(36, 87, 28, 7, "Land-register input\n(floors, area, height)", "#888", fs=10)

# Row 1: hazard simulators  (fire / flood branches)
box(8, 71, 26, 9, "FIRE hazard\nCFAST 7.7.x  (multi-room)\n+ FDS 6.10.1 (CFD, hi-fi)", RED, fs=9)
box(66, 71, 26, 9, "FLOOD hazard\nEPA-SWMM  (pyswmm)\nstorage / inundation", BLUE, fs=9)
arrow(46, 87, 26, 80); arrow(54, 87, 76, 80)

# Row 2: real outputs
box(8, 58, 26, 7, "compartment temps\nT(floor,comp,t)", "#E0E0E0", "black", 9)
box(66, 58, 26, 7, "inundation depth / flow\nh(t), v(t)", "#E0E0E0", "black", 9)
arrow(21, 71, 21, 65); arrow(79, 71, 79, 65)

# Row 3: structural (merge)
box(30, 44, 40, 8, "OpenSees FE structural analysis\n(thermal / RC frame: drift, DCR, flotation, runaway)", NAVY, fs=10)
arrow(21, 58, 38, 52); arrow(79, 58, 62, 52)

# Row 4: GT labels
box(30, 31, 40, 8, "Damage GT — 4 classes\nnormal / damage / high_risk / collapse", GREEN, fs=11)
arrow(50, 44, 50, 39)

# Validation backbone (left side)
box(2, 31, 22, 16, "VALIDATION backbone\n\n• FDS vs CFAST  r=0.97\n  (fire-room x2.23 calib)\n• Classifier acc\n  fire 90% / flood 86%", "#37474F", fs=8.5)
arrow(30, 35, 24, 38, c=GRAY)

# Row 5: forecasting
box(28, 16, 44, 9, "PINN forecasting   (observe early -> forecast future)\nablation:  PHYSICS ON (PINN)  vs  OFF (data-only)", "#6A1B9A", fs=10)
arrow(50, 31, 50, 25)

# Row 6: result
box(20, 3, 60, 8, "Result:  physics-loss (PINN) > data-only  ->  lower RMSE (better)\nenergy +33% | mass +18% | real CFAST +38% | real SWMM +17%", "#283593", fs=9.5)
arrow(50, 16, 50, 11)

fig.tight_layout()
out = ROOT / "figures" / "architecture_diagram.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140, bbox_inches="tight")
print("saved", out)
