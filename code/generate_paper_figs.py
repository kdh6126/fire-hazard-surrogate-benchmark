# -*- coding: utf-8 -*-
"""논문용 추가 그림: 교차점·관측창·손상 단순vs복잡 비교."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
OUT = Path(__file__).resolve().parent.parent / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)

# ---- Fig: corpus-size crossover ----
corpus = [10, 20, 30]
patch = [0.249, 0.127, 0.119]; times = [0.225, 0.114, 0.108]; pinn = [0.139, 0.139, 0.139]; pikan = [0.139, 0.139, 0.139]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(corpus, patch, "s-", color="#1565C0", label="PatchTST (complex)")
ax.plot(corpus, times, "^-", color="#0D7C66", label="TimesNet (complex)")
ax.plot(corpus, pinn, "o--", color="#6A1B9A", label="PINN-MLP (physics, corpus-free)")
ax.fill_between([8, 22], 0.10, 0.26, color="#FFE0B2", alpha=0.5, zorder=0)
ax.text(15, 0.252, "physics regime", ha="center", fontsize=9, color="#8a5a00")
ax.axvline(20, color="#888", ls=":", lw=1); ax.text(20.5, 0.16, "crossover ≈20", fontsize=9, color="#555")
ax.set_xlabel("corpus size (#scenarios)"); ax.set_ylabel("forecast nRMSE ($\\downarrow$)")
ax.set_xticks(corpus); ax.set_ylim(0.09, 0.26); ax.legend(fontsize=9)
ax.set_title("Complex deep models need data; physics wins when scarce")
fig.tight_layout(); fig.savefig(OUT / "fig_crossover.png", dpi=160); plt.close(fig)

# ---- Fig: observation window ----
obs = [10, 20, 30]; pinn_o = [0.165, 0.139, 0.137]; patch_o = [0.208, 0.224, 0.148]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(obs, pinn_o, "o-", color="#6A1B9A", lw=2, label="PINN-MLP (physics)")
ax.plot(obs, patch_o, "s-", color="#1565C0", lw=2, label="PatchTST (complex, corpus=10)")
ax.set_xlabel("observation window (%)"); ax.set_ylabel("forecast nRMSE ($\\downarrow$)")
ax.set_xticks(obs); ax.legend(fontsize=9)
ax.set_title("Short observation + scarce corpus favors physics")
fig.tight_layout(); fig.savefig(OUT / "fig_obswindow.png", dpi=160); plt.close(fig)

# ---- Fig: damage simple vs complex ----
names = ["peakMLP\n(tabular)", "peakGBDT\n(tabular)", "ROCKET\n(curve)", "Curve-MLP\n(curve)", "1D-CNN\n(curve)", "Inception\nTime (curve)"]
acc = [0.952, 0.912, 0.902, 0.888, 0.863, 0.542]
cols = ["#C62828", "#C62828", "#1565C0", "#1565C0", "#1565C0", "#1565C0"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
b = ax.bar(range(len(names)), acc, color=cols, edgecolor="#333")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylabel("damage-grade accuracy"); ax.set_ylim(0.4, 1.0)
ax.axhline(0.952, color="#C62828", ls=":", lw=1)
ax.text(4.5, 0.96, "simple tabular = best", color="#C62828", fontsize=9, ha="center")
for r, v in zip(b, acc): ax.text(r.get_x() + r.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=8)
ax.set_title("Damage label is peak-determined: simple beats complex")
fig.tight_layout(); fig.savefig(OUT / "fig_damage_bar.png", dpi=160); plt.close(fig)

print("saved 3 figures ->", OUT)
