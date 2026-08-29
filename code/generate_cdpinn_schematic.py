# -*- coding: utf-8 -*-
"""제안 모델 CD-PINN을 '신경망 다이어그램'으로 도식화(플로우차트 아님).
좌표망 T_theta(t)를 뉴런/연결로 그리고, 출력 T에서 데이터 손실과 물리(증류 ODE)
잔차 손실로 분기. 증류 계수(a,b,c)는 코퍼스 SINDy에서 잔차로 주입."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3864"; BLUE = "#1565C0"; INDIGO = "#3949AB"; PURPLE = "#6A1B9A"
GREEN = "#2E7D32"; ORANGE = "#EF6C00"; GREY = "#9aa0a6"

fig, ax = plt.subplots(figsize=(12, 6.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def neuron(x, y, r=2.0, fc=BLUE, ec="#0d2a52"):
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, lw=1.3, zorder=3))


def box(x, y, w, h, t, fc, ec=None, fs=9.5, tc="white", bold=True):
    ec = ec or fc
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.3,rounding_size=1.4",
                                lw=1.5, edgecolor=ec, facecolor=fc, zorder=4))
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", zorder=5)


def arrow(x1, y1, x2, y2, color="#444", lw=2.0, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                                 lw=lw, color=color, shrinkA=2, shrinkB=2, zorder=2))


ax.text(50, 96, "CD-PINN: a physics-informed coordinate network with a corpus-distilled residual",
        ha="center", fontsize=13, fontweight="bold", color=NAVY)

# ---- coordinate network: t -> hidden -> hidden -> T ----
xin, xh1, xh2, xout = 9, 26, 41, 56
h1 = [64, 57, 50, 43, 36]; h2 = [64, 57, 50, 43, 36]
neuron(xin, 50, r=2.4, fc=INDIGO)
ax.text(xin, 50, "$t$", ha="center", va="center", color="white", fontsize=11, fontweight="bold", zorder=5)
for y in h1: neuron(xh1, y)
for y in h2: neuron(xh2, y)
neuron(xout, 50, r=2.6, fc=PURPLE)
ax.text(xout, 50, r"$T_\theta$", ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=5)
# connections
for y in h1: arrow(xin+2.4, 50, xh1-2.0, y, GREY, lw=0.8, style="-")
for a in h1:
    for b in h2: arrow(xh1+2.0, a, xh2-2.0, b, GREY, lw=0.7, style="-")
for y in h2: arrow(xh2+2.0, y, xout-2.6, 50, GREY, lw=0.8, style="-")
ax.text((xh1+xh2)/2, 27, r"coordinate network  $T_\theta(t)$  (MLP / Fourier / KAN)",
        ha="center", fontsize=9.5, color=INDIGO, style="italic")
ax.annotate("", xy=(xh2+6, 30.5), xytext=(xh1-6, 30.5), arrowprops=dict(arrowstyle="-", color=INDIGO, lw=0.8))

# ---- output T feeds two losses ----
arrow(xout+2.6, 51, 70, 70, "#555")        # to data loss
arrow(xout+2.6, 49, 67, 35, "#555")        # to autodiff/physics
box(80, 73, 26, 9, r"data loss" + "\n" + r"$\| T_\theta(t_k)-T_k\|^2$  ($K$ obs)", GREEN, fs=9)

# physics branch: autodiff derivative -> residual -> physics loss
box(67, 32, 13, 7.5, r"$\partial_t$" + "\n(autodiff)", "#455A64", fs=9)
arrow(73.5, 32, 78.5, 32, "#555")
box(89, 32, 19, 12, r"residual $R=$" + "\n" + r"$\dot T-(a\,q+b(T{-}T_a))$", PURPLE, fs=8.5)
arrow(89, 38, 89, 49, PURPLE, lw=1.6)
box(89, 54, 19, 7, r"physics loss $\| R\|^2$", PURPLE, fs=9)

# ---- distilled coefficients injected from corpus ----
box(34, 86, 40, 8.5, r"corpus  $\rightarrow$  SINDy  $\rightarrow$  distilled law $a,b,c$", "#7E57C2", fs=9.2)
arrow(54, 84, 86, 39, "#7E57C2", lw=1.8, style="-|>")
ax.text(75, 64, "distilled\ncoefficients", ha="center", fontsize=8, color=PURPLE, fontweight="bold")

# ---- total loss ----
box(80, 12, 40, 8, r"total loss  $\mathcal{L}=\mathcal{L}_{\mathrm{data}}+\lambda\,\mathcal{L}_{\mathrm{phys}}$",
    "#ECEFF1", ec=NAVY, tc=NAVY, fs=10)
arrow(80, 68.5, 80, 16, GREEN, lw=1.3, style="-|>")
arrow(89, 50.5, 84, 16, PURPLE, lw=1.3, style="-|>")

fig.tight_layout(); fig.savefig(OUT / "fig_cdpinn_schematic.png", dpi=160, bbox_inches="tight")
print("saved fig_cdpinn_schematic.png")
