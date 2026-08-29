# -*- coding: utf-8 -*-
"""Parametric-study comparison figures:
  - tunnel wind sweep (0 / 2.5 / 5 m/s)  -> param_tunnel_wind.png
  - coupang venting (fail / work)        -> param_coupang_vent.png
Reads FDS slices; renders only what exists. Copies outputs to the report figures dir.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf","/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
    import os
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"]=_fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
from matplotlib import colors
from matplotlib.patches import Rectangle, FancyArrow

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice

RPTFIG = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/figures")
SMOKE = colors.LinearSegmentedColormap.from_list(
    "smoke", [(0, (0.98, 0.98, 0.99)), (0.15, (0.72, 0.72, 0.75)),
              (0.5, (0.40, 0.40, 0.44)), (1.0, (0.05, 0.05, 0.07))])


def _soot_xz(sf):
    s = read_slice(sf)
    return s["times"], s["data"][:, :, 0, :].transpose(0, 2, 1)  # (nt,nz,nx)


def tunnel_wind():
    DK = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "fds_decks"
    OUT = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "viz"
    LX, LZ = 140.0, 8.0
    cases = [("w00", "0 m/s (무풍·자연환기)"), ("w25", "2.5 m/s"), ("w50", "5 m/s")]
    avail = [(c, lab, DK / f"sgi_soundtunnel_{c}_1_2.sf") for c, lab in cases
             if (DK / f"sgi_soundtunnel_{c}_1_2.sf").exists()]
    if len(avail) < 2:
        print("tunnel wind: not enough cases yet:", [a[0] for a in avail]); return False
    data = []
    smax = 1e-4; t_target = 150.0
    for c, lab, sf in avail:
        t, S = _soot_xz(sf)
        k = int(np.argmin(np.abs(t - min(t_target, t[-1]))))
        data.append((lab, t[k], S[k])); smax = max(smax, float(np.percentile(S, 99.0)))
    Sn = colors.Normalize(0, smax)
    n = len(data)
    fig, axes = plt.subplots(n, 1, figsize=(13, 2.1 * n + 1.4), gridspec_kw={'hspace':0.55})
    if n == 1: axes = [axes]
    for ax, (lab, tk, S) in zip(axes, data):
        im = ax.imshow(S, extent=[0, LX, 0, LZ], origin="lower", aspect=3.0,
                       cmap=SMOKE, norm=Sn, interpolation="bilinear")
        ax.add_patch(Rectangle((45, 0.15), 8, 2.8, fill=False, ec="#c00", lw=1.2))
        ax.set_title(f"종방향 풍속 = {lab}   (t={tk:.0f} s)", fontsize=10, loc="left")
        ax.set_ylabel("z (m)"); ax.set_xlim(0, LX); ax.set_ylim(0, LZ)
        if "0 m/s" not in lab:
            ax.annotate("", xy=(14, 7.0), xytext=(2, 7.0),
                        arrowprops=dict(arrowstyle="-|>", color="#06c", lw=2))
    axes[-1].set_xlabel("x — 터널 길이 (m)")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="soot")
    fig.suptitle("터널 바람 민감도 — 종방향 풍속에 따른 연기 분포 (제2경인 방음터널 재현)",
                 fontsize=13, fontweight="bold")
    for p in (OUT / "param_tunnel_wind.png", RPTFIG / "param_tunnel_wind.png"):
        fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved param_tunnel_wind.png  cases:", [a[0] for a in avail])
    # ceiling-temperature vs x profile (backlayering quantification)
    prof = []
    for c, lab, _ in avail:
        tf = DK / f"sgi_soundtunnel_{c}_1_1.sf"
        if not tf.exists(): continue
        t, T = _soot_xz(tf)
        k = int(np.argmin(np.abs(t - min(t_target, t[-1]))))
        Tc = T[k][-2, :]  # near-ceiling row
        prof.append((lab, np.linspace(0, LX, Tc.size), Tc))
    if prof:
        fig, ax = plt.subplots(figsize=(11, 4))
        for lab, xg, Tc in prof:
            ax.plot(xg, Tc, lw=1.8, label=f"{lab}")
        ax.axvline(49, color="#c00", ls="--", lw=1, alpha=0.6); ax.text(49, ax.get_ylim()[1]*0.9, " 화원(트럭)", color="#c00", fontsize=8)
        ax.set_xlabel("x — 터널 길이 (m)"); ax.set_ylabel("천장부 온도 (°C)")
        ax.set_title("바람에 따른 천장부 온도 분포 — 상류(좌) 역기류 억제 확인", fontsize=11)
        ax.legend(title="풍속"); ax.grid(alpha=0.3)
        for p in (OUT / "param_tunnel_wind_profile.png", RPTFIG / "param_tunnel_wind_profile.png"):
            fig.savefig(p, dpi=130, bbox_inches="tight")
        plt.close(fig); print("saved param_tunnel_wind_profile.png")
    return True


def coupang_vent():
    DK = ROOT / "datasets" / "coupang_icheon_fds" / "fds_decks"
    OUT = ROOT / "datasets" / "coupang_icheon_fds" / "viz"
    LX, LZ = 24.0, 33.0
    cases = [("vfail", "배연 실패 (수동 배연구만)"), ("vwork", "배연 작동 (기계 배연)")]
    avail = [(c, lab, DK / f"coupang_icheon_{c}_1_2.sf") for c, lab in cases
             if (DK / f"coupang_icheon_{c}_1_2.sf").exists()]
    if len(avail) < 2:
        print("coupang vent: not enough cases yet:", [a[0] for a in avail]); return False
    data = []; smax = 1e-4; t_target = 330.0
    for c, lab, sf in avail:
        t, S = _soot_xz(sf)
        k = int(np.argmin(np.abs(t - min(t_target, t[-1]))))
        data.append((lab, t[k], S[k])); smax = max(smax, float(np.percentile(S, 99.0)))
    Sn = colors.Normalize(0, smax)
    fig, axes = plt.subplots(1, len(data), figsize=(6.2 * len(data), 7))
    if len(data) == 1: axes = [axes]
    for ax, (lab, tk, S) in zip(axes, data):
        im = ax.imshow(S, extent=[0, LX, 0, LZ], origin="lower", aspect="auto",
                       cmap=SMOKE, norm=Sn, interpolation="bilinear")
        ax.set_title(f"{lab}\n(t={tk:.0f} s)", fontsize=11); ax.set_xlabel("x (m)")
    axes[0].set_ylabel("z (m)")
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="soot")
    fig.suptitle("쿠팡 배연 조건 민감도 — 제연·배연 실패 vs 작동에 따른 연기 축적",
                 fontsize=13, fontweight="bold")
    for p in (OUT / "param_coupang_vent.png", RPTFIG / "param_coupang_vent.png"):
        fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig); print("saved param_coupang_vent.png  cases:", [a[0] for a in avail])
    return True


def coupang_sprinkler():
    DK = ROOT / "datasets" / "coupang_icheon_fds" / "fds_decks"
    OUT = ROOT / "datasets" / "coupang_icheon_fds" / "viz"
    LX, LZ = 24.0, 33.0
    cases = [("s_off", "스프링클러 미작동 (사건 조건)"), ("s_on", "스프링클러 작동 (화세 억제)")]
    avail = [(c, lab, DK / f"coupang_icheon_{c}_1_2.sf") for c, lab in cases
             if (DK / f"coupang_icheon_{c}_1_2.sf").exists()]
    if len(avail) < 2:
        print("coupang sprinkler: not enough cases yet:", [a[0] for a in avail]); return False
    data = []; smax = 1e-4; t_target = 330.0
    for c, lab, sf in avail:
        t, S = _soot_xz(sf)
        k = int(np.argmin(np.abs(t - min(t_target, t[-1]))))
        data.append((lab, t[k], S[k])); smax = max(smax, float(np.percentile(S, 99.5)))
    Sn = colors.Normalize(0, smax)
    fig, axes = plt.subplots(1, len(data), figsize=(6.2 * len(data), 7))
    if len(data) == 1: axes = [axes]
    for ax, (lab, tk, S) in zip(axes, data):
        im = ax.imshow(S, extent=[0, LX, 0, LZ], origin="lower", aspect="auto",
                       cmap=SMOKE, norm=Sn, interpolation="bilinear")
        ax.set_title(f"{lab}\n(t={tk:.0f} s)", fontsize=11); ax.set_xlabel("x (m)")
    axes[0].set_ylabel("z (m)")
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="soot")
    fig.suptitle("쿠팡 스프링클러 조건 민감도 — 미작동(사건) vs 작동(화세 억제)에 따른 연기·확산",
                 fontsize=13, fontweight="bold")
    for p in (OUT / "param_coupang_sprinkler.png", RPTFIG / "param_coupang_sprinkler.png"):
        fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig); print("saved param_coupang_sprinkler.png  cases:", [a[0] for a in avail])
    return True


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("tunnel", "both"): tunnel_wind()
    if which in ("coupang", "both"): coupang_vent()
    if which in ("sprinkler", "both"): coupang_sprinkler()
