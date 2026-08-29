# -*- coding: utf-8 -*-
"""4x4 gas-leak matrix: rupture severity (파단 4단계) x wind (4단계).
Grid of concentration sections with flammable overlay + a quantitative flammable-size heatmap.
"""
from __future__ import annotations
import sys, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
from matplotlib import colors
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
DK = ROOT / "datasets" / "gasleak_bridge_fds" / "fds_decks"
OUT = ROOT / "datasets" / "gasleak_bridge_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)
LX, LZ = 36.0, 15.0
LEL, UEL = 0.05, 0.15
MFLUX = [0.4, 1.0, 2.0, 3.5]        # f1..f4 (파단 심각도)
WIND = [0, 2, 4, 6]
STEPS = [(4, 8, 5.2, 5.8), (8, 12, 4.2, 4.8), (12, 15, 2.6, 3.2), (15, 17.5, 1.0, 1.6)]
GAS = colors.LinearSegmentedColormap.from_list(
    "gas", [(0, (1, 1, 1, 0)), (0.15, (0.6, 0.85, 0.95, 0.6)), (0.5, (0.2, 0.55, 0.8, 0.85)), (1.0, (0.1, 0.2, 0.5, 0.95))])


def sect(f, w, t=100.0):
    p = DK / f"gasleak_bridge_f{f}_w{w}_1_1.sf"
    if not p.exists(): return None, None
    s = read_slice(p); d = s["data"][:, :, 0, :].transpose(0, 2, 1)
    k = int(np.argmin(np.abs(s["times"] - min(t, s["times"][-1]))))
    return d[k], s["times"][k]


def outline(ax):
    ax.add_patch(Rectangle((0, 0), LX, 0.2, color="#333"))
    ax.add_patch(Rectangle((2.5, 0), 1.0, 6.0, fill=False, ec="#888", lw=0.6))
    for x0, x1, z0, z1 in STEPS: ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="#888", lw=0.6))
    ax.plot([10], [0.6], "r^", ms=5)


def main():
    Cn = colors.Normalize(0, 0.30)
    fig, axes = plt.subplots(4, 4, figsize=(17, 10.5))
    flam_count = np.zeros((4, 4))
    for i in range(4):        # rows: severity f1..f4
        for j in range(4):    # cols: wind
            ax = axes[i, j]
            F, tk = sect(i + 1, WIND[j])
            if F is None:
                ax.text(0.5, 0.5, "계산 중", ha="center", va="center", transform=ax.transAxes, color="#999")
                ax.set_xticks([]); ax.set_yticks([]); continue
            ax.imshow(F, extent=[0, LX, 0, LZ], origin="lower", aspect="auto", cmap=GAS, norm=Cn, interpolation="bilinear")
            m = np.where((F >= LEL) & (F <= UEL), 1.0, np.nan)
            ax.imshow(m, extent=[0, LX, 0, LZ], origin="lower", aspect="auto",
                      cmap=colors.ListedColormap(["#e11"]), alpha=0.5, interpolation="nearest", vmin=0, vmax=1)
            outline(ax)
            flam_count[i, j] = int(((F >= LEL) & (F <= UEL)).sum())
            ax.set_xlim(0, LX); ax.set_ylim(0, LZ); ax.set_xticks([]); ax.set_yticks([])
            if i == 0: ax.set_title(f"바람 {WIND[j]} m/s", fontsize=12, fontweight="bold")
            if j == 0: ax.set_ylabel(f"파단 {i+1}단계\n({MFLUX[i]} kg/m²/s)", fontsize=11, fontweight="bold")
    fig.suptitle("도심 가스누출 4×4 매트릭스 — 파단 심각도 × 바람세기  (빨강 = 인화성 5–15%, t~100 s)",
                 fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "matrix_gas_4x4.png", dpi=120); plt.close(fig)
    print("saved matrix_gas_4x4.png")

    # quantitative heatmap of flammable cloud size
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    im = ax.imshow(flam_count, cmap="OrRd", aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{int(flam_count[i,j])}", ha="center", va="center",
                    color="#111" if flam_count[i, j] < flam_count.max() * 0.6 else "w", fontsize=11, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{w} m/s" for w in WIND])
    ax.set_yticks(range(4)); ax.set_yticklabels([f"{i+1}단계\n{MFLUX[i]}" for i in range(4)])
    ax.set_xlabel("바람세기"); ax.set_ylabel("파단 심각도")
    ax.set_title("인화성 구름 규모 (단면 인화성 셀 수, t~100 s)", fontsize=12, fontweight="bold")
    fig.colorbar(im, label="인화성 셀 수")
    fig.tight_layout(); fig.savefig(OUT / "matrix_gas_heatmap.png", dpi=130); plt.close(fig)
    print("saved matrix_gas_heatmap.png")
    print("flammable counts:\n", flam_count.astype(int))


if __name__ == "__main__":
    main()
