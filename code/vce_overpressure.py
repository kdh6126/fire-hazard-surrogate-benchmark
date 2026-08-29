# -*- coding: utf-8 -*-
"""예시: 가연성 가스운 → TNT 등가 폭발 과압-거리 곡선 (Kinney-Graham). 방안 설명용."""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

FIG = "/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/ppt_fig/vce_overpressure.png"
P0 = 101.325  # kPa
Hc, Htnt, eta = 50.0, 4.6, 0.05   # 메탄 연소열, TNT, 수율계수(대표)


def kinney(Z):  # 과압비 (Z: 환산거리 m/kg^1/3)
    Z = np.maximum(Z, 0.05)
    num = 808 * (1 + (Z / 4.5) ** 2)
    den = np.sqrt(1 + (Z / 0.048) ** 2) * np.sqrt(1 + (Z / 0.32) ** 2) * np.sqrt(1 + (Z / 1.35) ** 2)
    return num / den * P0  # kPa


R = np.linspace(3, 90, 300)
fig, ax = plt.subplots(figsize=(8.4, 5.2))
for M, c, lab in [(5, "#4a90d9", "5 kg (경미)"), (15, "#d98a1a", "15 kg (중간)"), (30, "#c0392b", "30 kg (심각)")]:
    W = eta * M * Hc / Htnt          # TNT 등가질량 kg
    Z = R / W ** (1 / 3.0)
    ax.plot(R, kinney(Z), lw=2.2, color=c, label=f"CH₄ {lab}  →  TNT {W:.0f} kg")
# 손상 임계
for p, txt, col in [(1, "유리창 파손", "#888"), (7, "건물 부분손상", "#d98a1a"),
                    (20, "건물 심각손상", "#c0392b"), (35, "인명 치명(폐손상)", "#7a0d0d")]:
    ax.axhline(p, ls="--", lw=1, color=col, alpha=0.7)
    ax.text(88, p * 1.03, txt, ha="right", va="bottom", fontsize=8.5, color=col)
ax.set_yscale("log"); ax.set_ylim(0.5, 300); ax.set_xlim(3, 90)
ax.set_xlabel("폭발 중심으로부터 거리 R (m)"); ax.set_ylabel("최대 과압 (kPa, 로그)")
ax.set_title("[예시] 가연성 가스운 폭발 과압-거리 — TNT 등가법(η=0.05, Kinney-Graham)",
             fontsize=12, fontweight="bold")
ax.legend(title="가연성 메탄 질량(대표)", fontsize=9, loc="upper right")
ax.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(FIG, dpi=130); print("saved", FIG)
