# -*- coding: utf-8 -*-
"""외부 실측 검증 — 덤벨(dumbbell) 그래프. 각 모델의 분포내(ID)->외부(real) 이동을
선으로 연결. ID 점은 넓게 퍼지지만 외부 점은 0.31~0.41 밴드로 수렴 -> 순위 전이 안 됨."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#888"})

# 정렬: ID 오름차순
data = [("PatchTST", 0.076, 0.331, "corpus"),
        ("TimesNet", 0.085, 0.360, "corpus"),
        ("CD-PINN (proposed)", 0.091, 0.356, "cd"),
        ("DLinear", 0.096, 0.310, "corpus"),
        ("Physics (forcing-agnostic)", 0.455, 0.413, "phys")]
labels = [d[0] for d in data]; ID = [d[1] for d in data]; EXT = [d[2] for d in data]
y = np.arange(len(data))[::-1]   # 위에서부터
C_ID = "#42A5F5"; C_EXT = "#C62828"

fig, ax = plt.subplots(figsize=(8.8, 4.6))
ax.axvspan(0.31, 0.41, color="#C62828", alpha=0.06, zorder=0)
ax.text(0.405, 2.0, "real-fire band (all converge)", rotation=90, ha="center", va="center",
        fontsize=8.5, color="#B71C1C", alpha=0.9)
for yi, a, b in zip(y, ID, EXT):
    ax.plot([a, b], [yi, yi], color="#bbb", lw=2.4, zorder=1, solid_capstyle="round")
ax.scatter(ID, y, s=130, color=C_ID, edgecolors="#0d47a1", zorder=3, label="in-distribution (our simulator)")
ax.scatter(EXT, y, s=130, color=C_EXT, edgecolors="#7f1010", zorder=3, label="external real fires (UL FSRI)")
for yi, a, b in zip(y, ID, EXT):
    ax.annotate(f"{a:.3f}", (a, yi), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color="#0d47a1")
    ax.annotate(f"{b:.3f}", (b, yi), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color="#7f1010")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
# CD-PINN 라벨 강조
for t in ax.get_yticklabels():
    if "CD-PINN" in t.get_text(): t.set_color("#4A148C"); t.set_fontweight("bold")
ax.set_xlabel("forecast nRMSE (lower is better)"); ax.set_xlim(0, 0.50)
ax.set_title("In-distribution rankings do not transfer to real fires:\n"
             "a 4--6$\\times$ spread (blue) collapses to a narrow band (red)", fontsize=11)
ax.legend(loc="lower left", bbox_to_anchor=(0.26, 0.02), fontsize=9, frameon=True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "fig_external.png", dpi=160); plt.close(fig)
print("saved fig_external.png (dumbbell)")
