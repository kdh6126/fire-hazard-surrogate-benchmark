# -*- coding: utf-8 -*-
"""대체모델 스케일링 스터디 — 표현력(Fourier)·데이터(FDS)·용량(hidden) 지렛대별 held-out 정확도."""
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


def tt(fn):
    return json.load(open(B/fn))["test_only"]


# 실험 경로 (v4 용량↑는 백업 없어 관측값 하드코딩)
stages = [
    ("기본 좌표망\n(30조건)", tt("dataset_pinn_summary_v1.json")),
    ("+Fourier\n(30조건)", tt("dataset_pinn_summary_v2_30cond.json")),
    ("+FDS확장\n(43조건)", tt("dataset_pinn_summary_v3_43cond.json")),
    ("+용량↑ hid256\n(49조건)", {"precision": 0.662, "iou": 0.570, "mIoU": 0.533}),
    ("최종 효율구성\n(54조건)", tt("dataset_pinn_summary.json")),
]
x = np.arange(len(stages))
prec = [s[1]["precision"] for s in stages]
iou = [s[1]["iou"] for s in stages]
mio = [s[1]["mIoU"] for s in stages]

fig, ax = plt.subplots(figsize=(11.5, 6))
ax.plot(x, prec, "-o", lw=2.6, ms=9, color="#1f3860", label="Precision (성능지표 주지표)")
ax.plot(x, iou, "-s", lw=2.2, ms=8, color="#2e8b57", label="IoU (보조)")
ax.plot(x, mio, "-^", lw=2.0, ms=8, color="#7a5ea5", label="mIoU (등급별)")
for xi in range(len(stages)):
    ax.text(xi, prec[xi]+0.018, f"{prec[xi]:.2f}", ha="center", fontsize=10, fontweight="bold", color="#1f3860")
    ax.text(xi, iou[xi]-0.032, f"{iou[xi]:.2f}", ha="center", fontsize=9, color="#2e8b57")
# 주석: Fourier 도약, plateau
ax.annotate("표현력 도약\n(Fourier)", xy=(1, iou[1]), xytext=(0.6, 0.40),
            arrowprops=dict(arrowstyle="->", color="#c0392b"), fontsize=9.5, color="#c0392b", ha="center")
ax.axhspan(0.55, 0.60, xmin=0.42, color="#2e8b57", alpha=0.07)
ax.annotate("plateau — 데이터·용량 추가로도\nIoU ~0.57 수렴(좌표-MLP 한계)", xy=(3.5, 0.575), xytext=(2.7, 0.30),
            arrowprops=dict(arrowstyle="->", color="#555"), fontsize=9.5, color="#333", ha="center")
ax.set_xticks(x); ax.set_xticklabels([s[0] for s in stages], fontsize=9.5)
ax.set_ylim(0.25, 0.80); ax.set_ylabel("held-out 정확도"); ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=10, loc="upper right")
ax.set_title("CD-PINN 대체모델 스케일링 스터디 — 지렛대별 held-out 정확도 (성능지표 #6)",
             fontsize=13.5, fontweight="bold")
fig.tight_layout(); fig.savefig(B/"scaling_study.png", dpi=130, bbox_inches="tight")
print("saved", B/"scaling_study.png")
print("최종 Precision %.3f · IoU %.3f · mIoU %.3f" % (prec[-1], iou[-1], mio[-1]))
