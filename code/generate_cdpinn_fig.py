# -*- coding: utf-8 -*-
"""제안 모델 CD-PINN — 롤리팝(lollipop) 그래프. 방정식을 손으로 정하지 말고
코퍼스에서 증류하면 per-event 물리가 코퍼스 딥 수준으로 올라감."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#888"})

# nRMSE 오름차순(좋은 게 위)
data = [("PatchTST  (corpus deep)", 0.076, "#1565C0"),
        ("TimesNet  (corpus deep)", 0.085, "#1565C0"),
        ("CD-PINN  (proposed)", 0.091, "#4A148C"),
        ("DLinear  (corpus deep)", 0.096, "#1565C0"),
        ("Hand-set physics PINN", 0.153, "#9575CD")]
labels = [d[0] for d in data]; vals = [d[1] for d in data]; cols = [d[2] for d in data]
y = np.arange(len(data))[::-1]

fig, ax = plt.subplots(figsize=(8.6, 4.4))
# 코퍼스-딥 수준 음영
ax.axvspan(0.076, 0.096, color="#1565C0", alpha=0.07, zorder=0)
ax.text(0.086, 1.5, "corpus-deep level", rotation=90, ha="center", va="center", fontsize=8.5, color="#0d47a1", alpha=0.9)
for yi, v, c in zip(y, vals, cols):
    ax.plot([0, v], [yi, yi], color=c, lw=2.2, alpha=0.45, zorder=1, solid_capstyle="round")
    ax.scatter(v, yi, s=170 if "proposed" in labels[list(y).index(yi)] else 130,
               color=c, edgecolors="#222", zorder=3)
    ax.annotate(f"{v:.3f}", (v, yi), textcoords="offset points", xytext=(10, 0), va="center", fontsize=9, fontweight="bold", color=c)
# 손-설정 -> CD-PINN 개선 화살표
ax.annotate("", xy=(0.097, y[2]), xytext=(0.150, y[4]),
            arrowprops=dict(arrowstyle="-|>", color="#4A148C", lw=2, connectionstyle="arc3,rad=-0.25"))
ax.text(0.122, (y[2]+y[4])/2 + 0.15, "distill the law\nfrom the corpus\n($-41\\%$)",
        ha="center", fontsize=8.5, color="#4A148C", fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
for t in ax.get_yticklabels():
    if "proposed" in t.get_text(): t.set_color("#4A148C"); t.set_fontweight("bold")
ax.set_xlabel("in-distribution forecast nRMSE (lower is better)"); ax.set_xlim(0, 0.185)
ax.set_title("Corpus-distilled physics (CD-PINN) reaches corpus-deep accuracy\n"
             "as a per-event, interpretable model", fontsize=11)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.25)
fig.text(0.5, -0.02, r"discovered law:  $dT/dt = +0.040\,q - 0.0088\,(T-T_{amb}) + 0.50$  ($R^2=0.48$ on corpus)",
         ha="center", fontsize=9, style="italic", color="#444")
fig.tight_layout(); fig.savefig(OUT / "fig_cdpinn.png", dpi=160, bbox_inches="tight"); plt.close(fig)
print("saved fig_cdpinn.png (lollipop)")
