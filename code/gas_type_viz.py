# -*- coding: utf-8 -*-
"""가스 종류별 확산 비교: 메탄(도시가스·경량) / 프로판(LPG·중량) / 수소(초경량).
누출점 연직 단면 농도 + 가연성(인화한계) 구름 규모 시계열."""
from __future__ import annotations
import sys, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm, colors
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
DK = ROOT / "datasets" / "gasleak_bridge_fds" / "fds_decks"
FIG = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/ppt_fig"); FIG.mkdir(parents=True, exist_ok=True)
LX, LZ = 36.0, 15.0
# (파일접두, 라벨, LEL, UEL, 색)
GASES = [("gasleak_bridge", "메탄 (도시가스·공기보다 가벼움)", 0.05, 0.15, "#e2445c"),
         ("gasleak_bridge_g_propane", "프로판 (LPG·공기보다 무거움)", 0.021, 0.095, "#f0932b"),
         ("gasleak_bridge_g_hydrogen", "수소 (초경량·광범위 인화)", 0.04, 0.75, "#4a90d9")]
GAScm = colors.LinearSegmentedColormap.from_list(
    "gas", [(0, (1, 1, 1)), (0.15, (0.6, 0.85, 0.95)), (0.4, (0.95, 0.75, 0.2)),
            (0.7, (0.88, 0.27, 0.36)), (1.0, (0.45, 0.1, 0.4))])


def sec(pfx):
    p = DK / f"{pfx}_1_1.sf"
    if not p.exists(): return None
    s = read_slice(p); return s["times"], s["data"][:, :, 0, :].transpose(0, 2, 1)  # (nt,nz,nx)


def main():
    avail = [(g, l, lel, uel, c) for g, l, lel, uel, c in GASES if (DK / f"{g}_1_1.sf").exists()]
    if not avail:
        print("가스 종류 비교: 데이터 없음"); return
    # 단면 (각 가스 t=말기, 농도 vol%)
    fig, axes = plt.subplots(len(avail), 1, figsize=(11, 2.6 * len(avail) + 1),
                             gridspec_kw={"hspace": 0.5})
    if len(avail) == 1: axes = [axes]
    for ax, (g, lab, lel, uel, c) in zip(axes, avail):
        ts, V = sec(g); k = len(ts) - 1; F = V[k] * 100
        im = ax.imshow(F, extent=[0, LX, 0, LZ], origin="lower", aspect="auto",
                       cmap=GAScm, vmin=0, vmax=15, interpolation="bilinear")
        # 인화성(LEL~UEL) 윤곽
        ax.contour(np.linspace(0, LX, F.shape[1]), np.linspace(0, LZ, F.shape[0]),
                   F, levels=[lel * 100, uel * 100], colors=["#b00", "#600"], linewidths=1.1)
        ax.set_title(f"{lab}   (t={ts[k]:.0f}s, 인화 {lel*100:.1f}–{uel*100:.0f}%)", fontsize=10, loc="left")
        ax.set_ylabel("z (m)"); ax.axhline(7.5, color="#333", lw=0.6, ls="--", alpha=0.5)
    axes[-1].set_xlabel("x — 하천/도로 폭 (m)   |   붕괴 상판 하부 정체 영역 확인")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="농도 (vol %)")
    fig.suptitle("가스 종류별 누출·확산 비교 — 밀도 차이에 따른 축적 거동", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "gas_type_sections.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    # 가연성 구름 규모 시계열
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for g, lab, lel, uel, c in avail:
        ts, V = sec(g)
        flam = np.array([((V[k] >= lel) & (V[k] <= uel)).sum() for k in range(len(ts))])
        ax.plot(ts, flam, lw=2, color=c, label=lab.split(" (")[0])
    ax.set_xlabel("시간 (s)"); ax.set_ylabel("가연성 영역 (단면 셀 수)")
    ax.set_title("가스 종류별 가연성(인화한계 내) 구름 규모 시계열", fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "gas_type_flam.png", dpi=130); plt.close(fig)
    print("saved gas_type_sections.png + gas_type_flam.png  gases:", [a[0] for a in avail])


if __name__ == "__main__":
    main()
