# -*- coding: utf-8 -*-
"""P1 figure (classical benchmarks) + P3 figure (accuracy-vs-cost Pareto)."""
from __future__ import annotations
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pinn"))
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ---- P1: classical benchmarks bar (log nRMSE) ----
cls_names = ["TimesNet\n(corpus)", "PatchTST\n(corpus)", "DLinear\n(corpus)", "PINN-MLP\n(physics)",
             "Mean", "SES", "Naive", "Theta", "Holt", "Linear"]
cls_nrmse = [0.108, 0.119, 0.124, 0.139, 0.427, 0.528, 0.559, 2.299, 3.402, 4.126]
cls_col = ["#1565C0", "#1565C0", "#1565C0", "#6A1B9A", "#9E9E9E", "#9E9E9E", "#9E9E9E", "#C62828", "#C62828", "#C62828"]
fig, ax = plt.subplots(figsize=(8.0, 4.2))
b = ax.bar(range(len(cls_names)), cls_nrmse, color=cls_col, edgecolor="#333")
ax.set_yscale("log"); ax.set_ylabel("forecast nRMSE (log, $\\downarrow$)")
ax.set_xticks(range(len(cls_names))); ax.set_xticklabels(cls_names, fontsize=8)
ax.axhline(0.139, color="#6A1B9A", ls=":", lw=1)
for r, v in zip(b, cls_nrmse): ax.text(r.get_x() + r.get_width() / 2, v * 1.05, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_title("Structure-free classical benchmarks fail on single-event extrapolation;\n"
             "trend methods (red) diverge. Minimal structure (physics/corpus) is needed.", fontsize=9.5)
import matplotlib.patches as mp
ax.legend(handles=[mp.Patch(color="#1565C0", label="data-driven (corpus)"),
                   mp.Patch(color="#6A1B9A", label="physics (per-event)"),
                   mp.Patch(color="#9E9E9E", label="classical flat"),
                   mp.Patch(color="#C62828", label="classical trend (diverges)")], fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig_classical.png", dpi=160); plt.close(fig)
print("saved fig_classical.png")

# ---- P3: accuracy-vs-cost Pareto (damage classifiers) ----
try:
    from ts_damage_strong import TSCNN, InceptionTime, CurveMLP
    peakmlp = nn.Sequential(nn.Linear(5, 48), nn.ReLU(), nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 4))
    models = {
        "peakMLP (tabular)":    (nparams(peakmlp), 0.952, "#C62828"),
        "peakGBDT (tabular)":   (300, 0.912, "#C62828"),          # ~trees; nominal
        "Curve-MLP":            (nparams(CurveMLP()), 0.888, "#1565C0"),
        "1D-CNN":               (nparams(TSCNN()), 0.863, "#1565C0"),
        "InceptionTime":        (nparams(InceptionTime()), 0.542, "#1565C0"),
        "ROCKET":               (2000, 0.902, "#1565C0"),          # ~2k kernel features + ridge
    }
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for nm, (p, acc, c) in models.items():
        ax.scatter(p, acc, s=90, color=c, edgecolors="#333", zorder=3)
        ax.annotate(nm, (p, acc), fontsize=8, xytext=(6, 4), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("model size (parameters, log)"); ax.set_ylabel("damage-grade accuracy")
    ax.set_title("Accuracy vs. cost: the smallest (tabular) model is the most accurate", fontsize=10)
    import matplotlib.patches as mp2
    ax.legend(handles=[mp2.Patch(color="#C62828", label="simple / tabular"),
                       mp2.Patch(color="#1565C0", label="complex / curve")], fontsize=8, loc="lower left")
    ax.set_ylim(0.45, 1.0)
    fig.tight_layout(); fig.savefig(OUT / "fig_pareto.png", dpi=160); plt.close(fig)
    print("saved fig_pareto.png | params:", {k: v[0] for k, v in models.items()})
except Exception as e:
    print("pareto skip:", e)
