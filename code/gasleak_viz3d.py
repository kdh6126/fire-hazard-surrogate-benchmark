# -*- coding: utf-8 -*-
"""3D perspective GIF of the bridge-collapse methane leak — smooth plane-based rendering
(same style as the fire/smoke 3D). Structure skeleton (collapsed overpass + buildings) as
3D boxes; methane cloud as translucent colour planes with the flammable band (5-15%) in red.

  python code/gasleak_viz3d.py [suffix]     # default 'gcity'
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
from matplotlib.animation import PillowWriter, FuncAnimation
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
DK = ROOT / "datasets" / "gasleak_bridge_fds" / "fds_decks"
OUT = ROOT / "datasets" / "gasleak_bridge_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)

LX, LY, LZ = 36.0, 18.0, 13.0
YC = 9.0
CMAX, LEL, UEL = 0.30, 0.05, 0.15
ZH = [(3.5, 7), (6.5, 9)]   # horizontal planes: (z, slice index _1_<idx>)
STRUCT = [
    (2.5, 3.5, 7, 11, 0, 6), (4, 8, 3, 15, 5.2, 5.8), (8, 12, 3, 15, 4.2, 4.8),
    (12, 15, 3, 15, 2.6, 3.2), (15, 17.5, 3, 15, 1.0, 1.6), (15, 18, 4, 14, 0, 1.2),
    (24, 30, 0.5, 5, 0, 13), (22, 28, 13, 17.5, 0, 10), (9.6, 10.4, 8.6, 9.4, 0, 0.5),
]
# gas colormap: lean=cyan(faint) -> flammable 5-15%=red -> rich=purple  (RGBA)
GAS = colors.LinearSegmentedColormap.from_list("gasf", [
    (0.00, (0.40, 0.80, 0.95, 0.00)),
    (LEL / CMAX - 1e-3, (0.40, 0.78, 0.95, 0.34)),
    (LEL / CMAX, (0.95, 0.16, 0.12, 0.78)),
    (UEL / CMAX - 1e-3, (0.95, 0.16, 0.12, 0.82)),
    (UEL / CMAX, (0.62, 0.26, 0.82, 0.70)),
    (1.00, (0.50, 0.16, 0.70, 0.85))])
NORM = colors.Normalize(0, CMAX)


def box_edges(x0, x1, y0, y1, z0, z1):
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(c[a], c[b]) for a, b in e]


def box_faces(x0, x1, y0, y1, z0, z1):
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    return [[c[i] for i in f] for f in [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]]


def draw_struct(ax):
    for b in STRUCT:
        ax.add_collection3d(Poly3DCollection(box_faces(*b), facecolor="#9aa3b0",
                                             edgecolor="#5b6472", lw=0.35, alpha=0.5))
    ax.scatter([10], [9], [0.4], color="#c00", marker="^", s=40, depthshade=False)


def main():
    suffix = sys.argv[1] if len(sys.argv) > 1 else "gcity"
    chid = f"gasleak_bridge_{suffix}"
    Vz = read_slice(DK / f"{chid}_1_1.sf")                 # x-z at y=YC
    times = Vz["times"]; Cxz = Vz["data"][:, :, 0, :].transpose(0, 2, 1)   # (nt,nz,nx)
    hor = []
    for z, idx in ZH:
        p = DK / f"{chid}_1_{idx}.sf"
        if p.exists():
            s = read_slice(p); hor.append((z, s["data"][:, :, :, 0].transpose(0, 2, 1)))  # (nt,ny,nx)
    nt = len(times)
    print(f"{chid}: frames={nt} t_end={times[-1]:.0f}s  horiz planes={len(hor)}")
    nz, nx = Cxz.shape[1], Cxz.shape[2]
    Xv, Zv = np.meshgrid(np.linspace(0, LX, nx), np.linspace(0, LZ, nz)); Yv = np.full_like(Xv, YC)

    fig = plt.figure(figsize=(11, 7.5))

    def render(k):
        fig.clf(); ax = fig.add_subplot(111, projection="3d")
        ax.add_collection3d(Line3DCollection(box_edges(0, LX, 0, LY, 0, LZ), colors="#ccc", lw=0.5))
        draw_struct(ax)
        # vertical section plane (smooth, coloured by concentration)
        fc = GAS(NORM(Cxz[k]))
        ax.plot_surface(Xv, Yv, Zv, facecolors=fc, shade=False, rstride=1, cstride=1,
                        linewidth=0, antialiased=False)
        # horizontal planes
        for z, H in hor:
            ny, nx2 = H.shape[1], H.shape[2]
            Xh, Yh = np.meshgrid(np.linspace(0, LX, nx2), np.linspace(0, LY, ny))
            ax.plot_surface(Xh, Yh, np.full_like(Xh, z), facecolors=GAS(NORM(H[k])), shade=False,
                            rstride=1, cstride=1, linewidth=0, antialiased=False)
        ax.set_xlim(0, LX); ax.set_ylim(0, LY); ax.set_zlim(0, LZ)
        ax.set_box_aspect((LX, LY, LZ * 1.3)); ax.view_init(elev=16, azim=-58)
        ax.set_xlabel("x (m)", fontsize=8); ax.set_zlabel("z (m)", fontsize=8)
        ax.set_yticks([0, 9, 18]); ax.tick_params(labelsize=7)
        ax.set_title(f"교량 붕괴 → 도시가스(메탄) 누출 — FDS 3D    t = {times[k]:4.0f} s\n"
                     f"빨강 = 인화성(폭발위험 5–15%) · 자주 = 과농 · 청 = 희박", fontsize=11)

    for tt in (20, 60, 100, 150):
        k = int(np.argmin(np.abs(times - tt))); render(k)
        fig.savefig(OUT / f"gasleak3d_t{int(round(times[k])):03d}.png", dpi=125)
        print("still:", int(round(times[k])), "s")
    ks = np.linspace(0, nt - 1, min(40, nt)).astype(int)
    FuncAnimation(fig, lambda i: (render(ks[i]), [])[1], frames=len(ks), blit=False).save(
        OUT / "gasleak_3d_scene.gif", writer=PillowWriter(fps=7)); plt.close(fig)
    print("GIF: gasleak_3d_scene.gif")


if __name__ == "__main__":
    main()
