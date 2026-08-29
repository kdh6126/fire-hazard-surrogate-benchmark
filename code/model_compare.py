# -*- coding: utf-8 -*-
"""대체모델 3자 비교 — 좌표-PINN(Fourier) vs 격자 CNN vs 공간 CD-PINN(물리항). held-out."""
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

M = [("좌표-PINN\n(Fourier)", "dataset_pinn_summary.json", "#9aa7bd"),
     ("격자 CNN", "dataset_cnn_summary.json", "#c0392b"),
     ("공간 CD-PINN\n(물리항)", "dataset_cdpinn_summary.json", "#1f8a9e")]
models = [(n, json.load(open(B/f)), c) for n, f, c in M if (B/f).exists()]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1, 1.2]})
# (1) 전체 지표
labels = ["Precision", "IoU", "mIoU"]; x = np.arange(3); w = 0.8/len(models)
for i, (n, d, c) in enumerate(models):
    t = d["test_only"]; vals = [t["precision"], t["iou"], t["mIoU"]]
    b = a1.bar(x + (i - (len(models)-1)/2)*w, vals, w, label=n.replace("\n", " "), color=c)
    for bb, v in zip(b, vals): a1.text(bb.get_x()+bb.get_width()/2, v+0.012, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
a1.set_xticks(x); a1.set_xticklabels(labels); a1.set_ylim(0, 0.85); a1.grid(alpha=.3, axis="y")
a1.legend(fontsize=8.5); a1.set_title("전체 held-out 정확도 (성능지표)", fontsize=12, fontweight="bold")
# (2) 시나리오별 IoU
scns = ["가스", "터널", "창고"]; xs = np.arange(3)
for i, (n, d, c) in enumerate(models):
    ps = d["per_scenario_test"]; vals = [ps[s]["iou"] for s in scns]
    b = a2.bar(xs + (i-(len(models)-1)/2)*w, vals, w, label=n.replace("\n", " "), color=c)
    for bb, v in zip(b, vals): a2.text(bb.get_x()+bb.get_width()/2, v+0.012, f"{v:.2f}", ha="center", fontsize=8)
a2.set_xticks(xs); a2.set_xticklabels(scns); a2.set_ylim(0, 0.85); a2.grid(alpha=.3, axis="y")
a2.legend(fontsize=8.5); a2.set_title("시나리오별 IoU (held-out)", fontsize=12, fontweight="bold")
fig.suptitle("대체모델 비교 — 좌표-PINN vs 격자 CNN vs 공간 CD-PINN (동일 데이터·동일 held-out)",
             fontsize=13.5, fontweight="bold")
fig.tight_layout(); fig.savefig(B/"model_compare.png", dpi=130, bbox_inches="tight")
print("saved model_compare.png")
for n, d, c in models:
    t = d["test_only"]; print(f"  {n.replace(chr(10),' '):18} Prec {t['precision']:.3f} IoU {t['iou']:.3f} mIoU {t['mIoU']:.3f}")
    if "coeffs" in d: print("      물리계수:", json.dumps(d["coeffs"], ensure_ascii=False))
