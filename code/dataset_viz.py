# -*- coding: utf-8 -*-
"""대규모 데이터셋(1200 샘플) IoU 분포 시각화."""
import os, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
rows = list(csv.reader(open(OUT / "manifest.csv")))
hdr = rows[0]; data = rows[1:]
scn = np.array([r[hdr.index("scenario")] for r in data])
iou = np.array([float(r[hdr.index("iou")]) for r in data])
prec = np.array([float(r[hdr.index("precision")]) for r in data])
col = {"가스": "#1f8a9e", "터널": "#c0392b", "창고": "#dd7b1a"}
scns = ["가스", "터널", "창고"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.1, 1]})
# 바이올린 IoU per scenario + 전체
groups = [iou[scn == s] for s in scns] + [iou]
labels = [f"{s}\n(n={ (scn==s).sum() })" for s in scns] + [f"전체\n(n={len(iou)})"]
vp = a1.violinplot(groups, showmeans=True, showextrema=True)
for i, b in enumerate(vp["bodies"]):
    b.set_facecolor(list(col.values())[i] if i < 3 else "#1f3860"); b.set_alpha(0.6)
a1.set_xticks(range(1, len(labels) + 1)); a1.set_xticklabels(labels, fontsize=10)
a1.set_ylabel("IoU (고위험)"); a1.set_ylim(0, 1.05); a1.grid(alpha=0.3, axis="y")
for i, g in enumerate(groups, 1):
    a1.text(i, np.nanmean(g) + 0.03, f"{np.nanmean(g):.2f}", ha="center", fontsize=9.5, fontweight="bold")
a1.set_title("시나리오별 IoU 분포 (1200 샘플)", fontsize=12, fontweight="bold")
# 히스토그램
a2.hist([iou[scn == s] for s in scns], bins=np.linspace(0, 1, 21), stacked=True,
        color=[col[s] for s in scns], label=scns, alpha=0.85)
a2.axvline(np.nanmean(iou), color="#111", ls="--", lw=1.5)
a2.text(np.nanmean(iou) + 0.01, a2.get_ylim()[1] * 0.9, f"macro {np.nanmean(iou):.2f}", fontsize=9.5, fontweight="bold")
a2.set_xlabel("IoU"); a2.set_ylabel("샘플 수"); a2.legend(fontsize=9); a2.grid(alpha=0.3, axis="y")
a2.set_title("IoU 히스토그램", fontsize=12, fontweight="bold")
fig.suptitle("대규모 격자 데이터셋 — IoU 분포 (30 조건 × 10 스냅샷 × 4 변형 = 1200 샘플)",
             fontsize=13.5, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "dataset_iou_dist.png", dpi=130, bbox_inches="tight")
print("saved", OUT / "dataset_iou_dist.png")
