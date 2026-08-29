# -*- coding: utf-8 -*-
"""2D visualization of the bridge-collapse methane-leak FDS run.

Vertical section + plan views of methane concentration, with the FLAMMABLE envelope
(5-15% vol) highlighted. Key-time stills + animated GIF.
"""
from __future__ import annotations
import sys, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
from matplotlib import colors
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice

CHID = "gasleak_bridge"
DK = ROOT / "datasets" / "gasleak_bridge_fds" / "fds_decks"
OUT = ROOT / "datasets" / "gasleak_bridge_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)

LX, LY, LZ = 36.0, 18.0, 15.0
LEAK_X, LEAK_Y = 10.0, 9.0
LEL, UEL = 0.05, 0.15
STEPS = [(4.0, 8.0, 5.2, 5.8), (8.0, 12.0, 4.2, 4.8), (12.0, 15.0, 2.6, 3.2), (15.0, 17.5, 1.0, 1.6)]

GAS = colors.LinearSegmentedColormap.from_list(
    "gas", [(0, (1, 1, 1, 0)), (0.15, (0.6, 0.85, 0.95, 0.6)), (0.5, (0.2, 0.55, 0.8, 0.85)),
            (1.0, (0.1, 0.2, 0.5, 0.95))])


def load():
    C = read_slice(DK / f"{CHID}_1_1.sf")          # x-z volume fraction
    Ph = read_slice(DK / f"{CHID}_1_2.sf")         # x-y @1.5m
    Pd = read_slice(DK / f"{CHID}_1_3.sf")         # x-y @4m
    nt = min(len(x["times"]) for x in (C, Ph, Pd))
    return dict(t=C["times"][:nt],
                Cxz=C["data"][:nt, :, 0, :].transpose(0, 2, 1),
                Ph=Ph["data"][:nt, :, :, 0].transpose(0, 2, 1),
                Pd=Pd["data"][:nt, :, :, 0].transpose(0, 2, 1)), nt


def struct_section(ax):
    ax.add_patch(Rectangle((0, 0), LX, 0.15, color="#333"))                 # ground
    ax.add_patch(Rectangle((2.5, 0), 1.0, 6.0, color="#888"))               # pier
    for x0, x1, z0, z1 in STEPS:                                            # collapsed deck
        ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, color="#999"))
    ax.add_patch(Rectangle((15, 0), 3, 1.2, color="#777"))                  # debris
    ax.add_patch(Rectangle((24, 0), 6, 13, color="#bbb"))                   # building
    ax.plot([LEAK_X], [0.5], marker="^", color="#c00", ms=9)               # rupture
    ax.text(LEAK_X, 0.9, "가스관 파손", color="#c00", ha="center", fontsize=8)


def flammable_overlay(ax, field, ext):
    """red mask where LEL <= X <= UEL (flammable / explosive)."""
    mask = np.where((field >= LEL) & (field <= UEL), 1.0, np.nan)
    ax.imshow(mask, extent=ext, origin="lower", aspect="auto",
              cmap=colors.ListedColormap(["#e11"]), alpha=0.55, interpolation="nearest",
              vmin=0, vmax=1)


def make_fig(d, k, Cn):
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.0, 1.0], hspace=0.45,
                          left=0.06, right=0.9, top=0.9, bottom=0.06)
    aS = fig.add_subplot(gs[0]); ah = fig.add_subplot(gs[1]); ad = fig.add_subplot(gs[2])
    extZ = [0, LX, 0, LZ]; extY = [0, LX, 0, LY]

    imC = aS.imshow(d["Cxz"][k], extent=extZ, origin="lower", aspect="auto", cmap=GAS,
                    norm=Cn, interpolation="bilinear")
    flammable_overlay(aS, d["Cxz"][k], extZ); struct_section(aS)
    aS.set_title("수직 단면 — 메탄 농도 + 인화성 영역(빨강, 5–15%)", fontsize=10.5, loc="left")
    aS.set_ylabel("z (m)"); aS.set_xlim(0, LX); aS.set_ylim(0, LZ)

    imh = ah.imshow(d["Ph"][k], extent=extY, origin="lower", aspect="auto", cmap=GAS,
                    norm=Cn, interpolation="bilinear")
    flammable_overlay(ah, d["Ph"][k], extY)
    ah.plot([LEAK_X], [LEAK_Y], "r^", ms=7)
    ah.set_title("평면 — 머리높이 z=1.5 m", fontsize=10, loc="left"); ah.set_ylabel("y (m)")

    imd = ad.imshow(d["Pd"][k], extent=extY, origin="lower", aspect="auto", cmap=GAS,
                    norm=Cn, interpolation="bilinear")
    flammable_overlay(ad, d["Pd"][k], extY)
    ad.plot([LEAK_X], [LEAK_Y], "r^", ms=7)
    ad.set_title("평면 — 상판 하부 z=4 m (가스 정체)", fontsize=10, loc="left")
    ad.set_ylabel("y (m)"); ad.set_xlabel("x (m)")

    cb = fig.add_axes([0.915, 0.62, 0.014, 0.26]); fig.colorbar(imC, cax=cb, label="CH$_4$ 체적분율")
    fig.suptitle(f"교량 붕괴 → 도시가스(메탄) 누출 확산 — FDS    t = {d['t'][k]:5.0f} s",
                 fontsize=13, fontweight="bold", x=0.06, ha="left")
    fig.text(0.06, 0.925, "▲ 파손 가스관   빨강 = 인화성(폭발가능) 영역 5–15%   회색 = 붕괴 상판·잔해·건물",
             fontsize=8.5, color="#444")
    return fig, (imC, imh, imd)


def main():
    d, nt = load()
    cmax = max(float(np.percentile(d["Cxz"], 99.5)), 0.18)
    Cn = colors.Normalize(0, cmax)
    print(f"frames={nt} t_end={d['t'][-1]:.0f}s CH4max={d['Cxz'].max():.3f}")
    for tt in (20, 60, 100, 150):
        k = int(np.argmin(np.abs(d["t"] - tt)))
        fig, _ = make_fig(d, k, Cn); fig.savefig(OUT / f"gasleak_t{int(round(d['t'][k])):03d}.png", dpi=130)
        plt.close(fig); print("still:", int(round(d['t'][k])), "s")
    ks = np.linspace(0, nt - 1, min(50, nt)).astype(int)
    frames_dir = OUT / "_frames"; frames_dir.mkdir(exist_ok=True)
    imgs = []
    for i, kk in enumerate(ks):
        f2, _ = make_fig(d, kk, Cn)
        p = frames_dir / f"f{i:03d}.png"; f2.savefig(p, dpi=90); plt.close(f2); imgs.append(p)
    from PIL import Image
    frs = [Image.open(p).convert("RGB") for p in imgs]
    frs[0].save(OUT / "gasleak_section.gif", save_all=True, append_images=frs[1:], duration=140, loop=0)
    print("GIF: gasleak_section.gif")


if __name__ == "__main__":
    main()
