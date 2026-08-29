# -*- coding: utf-8 -*-
"""조건-외삽 비교: 순수 CNN vs CD-PICNN(물리항) + 학습 계수 해석."""
import os, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
B = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
d = json.load(open(B/"dataset_extrap_summary.json"))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
# (1) 조건-외삽 CNN vs CD-PICNN — 전체 + 시나리오별 IoU
scns = ["가스", "터널", "창고"]; groups = ["전체"] + scns
cnn_i = [d["CNN"]["iou"]] + [d["per_scenario"][s]["CNN"]["iou"] for s in scns]
pic_i = [d["CD-PICNN"]["iou"]] + [d["per_scenario"][s]["CD-PICNN"]["iou"] for s in scns]
x = np.arange(len(groups)); w = 0.38
b1 = a1.bar(x - w/2, cnn_i, w, label="순수 CNN", color="#9aa7bd")
b2 = a1.bar(x + w/2, pic_i, w, label="CD-PICNN(물리항)", color="#1f8a9e")
for bb, v in list(zip(b1, cnn_i)) + list(zip(b2, pic_i)):
    a1.text(bb.get_x()+bb.get_width()/2, v+0.012, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
a1.set_xticks(x); a1.set_xticklabels(groups); a1.set_ylim(0, max(max(cnn_i), max(pic_i))*1.25)
a1.set_ylabel("IoU (미학습 조건)"); a1.legend(fontsize=9.5); a1.grid(alpha=.3, axis="y")
a1.set_title(f"조건-외삽(leave-condition-out) IoU\n전체: CNN {d['CNN']['iou']:.2f} → CD-PICNN {d['CD-PICNN']['iou']:.2f}", fontsize=12, fontweight="bold")
# (2) 학습된 물리계수 해석 (외삽 조건들의 u,v,D)
ax = a2
cc = d.get("coeffs", {})
labels = []; us = []; vs = []; Ds = []
for scn, items in cc.items():
    for cid, (u, v, D) in items.items():
        labels.append(cid.replace("가스-", "").replace("터널-", "").replace("창고-", "")); us.append(u); vs.append(v); Ds.append(D)
xi = np.arange(len(labels))
ax.bar(xi-0.25, us, 0.25, label="u (x이류)", color="#c0392b")
ax.bar(xi, vs, 0.25, label="v (y이류)", color="#1f3860")
ax.bar(xi+0.25, np.array(Ds)*20, 0.25, label="D×20 (확산)", color="#2e8b57")
ax.axhline(0, color="#888", lw=0.8)
ax.set_xticks(xi); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
ax.legend(fontsize=8.5); ax.grid(alpha=.3, axis="y")
ax.set_title("CD-PICNN 하이퍼넷 학습 물리계수 (외삽 조건별)", fontsize=12, fontweight="bold")
fig.suptitle("CD-PICNN — 조건 외삽 일반화 + 계수 discovery 해석 (novelty)", fontsize=13.5, fontweight="bold")
fig.tight_layout(); fig.savefig(B/"extrap_compare.png", dpi=130, bbox_inches="tight")
print("saved extrap_compare.png")
print(f"조건-외삽 IoU — CNN {d['CNN']['iou']:.3f} / CD-PICNN {d['CD-PICNN']['iou']:.3f} (Prec {d['CNN']['precision']:.3f}/{d['CD-PICNN']['precision']:.3f})")
for s in scns:
    print(f"  {s}: CNN {d['per_scenario'][s]['CNN']['iou']:.2f} / CD-PICNN {d['per_scenario'][s]['CD-PICNN']['iou']:.2f}")
