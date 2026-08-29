# -*- coding: utf-8 -*-
"""3D visualization of the Icheon Coupang fire FDS run (6 levels B2..4F).

Slice planes (vertical section + B2/2F horizontal smoke planes) inside a 3D building
box with storage racks (blue) and insulation facade (gold), colored by temperature
and soot. Writes key-time PNG stills and an animated GIF.

  python code/coupang_viz3d.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice

CHID = "coupang_icheon"
DK = ROOT / "datasets" / "coupang_icheon_fds" / "fds_decks"
OUT = ROOT / "datasets" / "coupang_icheon_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)

LX, LY, LZ = 24.0, 6.0, 33.0
CLEAR, SLAB = 5.0, 0.5
LEVELS = [("B2", 0.0), ("B1", 5.5), ("1F", 11.0), ("2F", 16.5), ("3F", 22.0), ("4F", 27.5)]
RACK_X = [5.0, 12.0]; RACK_W = 2.4; RACK_Y0, RACK_Y1 = 1.0, 5.0; RACK_H = 4.2
YC, ZB2, Z2F = 3.0, 2.5, 19.0

SMOKE = colors.LinearSegmentedColormap.from_list(
    "smoke", [(0, (0.97, 0.97, 0.98)), (0.15, (0.75, 0.75, 0.78)),
              (0.5, (0.40, 0.40, 0.44)), (1.0, (0.06, 0.06, 0.08))])


def load():
    T = read_slice(DK / f"{CHID}_1_1.sf"); S = read_slice(DK / f"{CHID}_1_2.sf")
    P2F = read_slice(DK / f"{CHID}_1_3.sf"); PB2 = read_slice(DK / f"{CHID}_1_4.sf")
    nt = min(len(x["times"]) for x in (T, S, P2F, PB2))
    return dict(t=T["times"][:nt],
                Txz=T["data"][:nt, :, 0, :].transpose(0, 2, 1),
                Sxz=S["data"][:nt, :, 0, :].transpose(0, 2, 1),
                P2F=P2F["data"][:nt, :, :, 0].transpose(0, 2, 1),
                PB2=PB2["data"][:nt, :, :, 0].transpose(0, 2, 1)), nt


def box_edges(x0, x1, y0, y1, z0, z1):
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(c[a], c[b]) for a, b in e]


def draw_building(ax):
    ax.add_collection3d(Line3DCollection(box_edges(0, LX, 0, LY, 0, LZ), colors="#444", lw=1.0))
    for name, zf in LEVELS:
        if zf > 0:
            ax.add_collection3d(Line3DCollection(box_edges(0, LX, 0, LY, zf - SLAB, zf),
                                                 colors="#888", lw=0.4))
        for cx in RACK_X:  # blue racks
            ax.add_collection3d(Line3DCollection(
                box_edges(cx - RACK_W / 2, cx + RACK_W / 2, RACK_Y0, RACK_Y1, zf + 0.2, zf + RACK_H),
                colors="#1a80c0", lw=0.5))
        # gold insulation facade (right wall)
        ax.add_collection3d(Line3DCollection(
            box_edges(LX - 0.4, LX, 0.5, LY - 0.5, zf + 0.2, zf + CLEAR),
            colors="#d4a017", lw=0.5))


def surfaces(ax, fxz, fp2, fp1, cmap, norm, smoke=True):
    nz, nx = fxz.shape
    Xv, Zv = np.meshgrid(np.linspace(0, LX, nx), np.linspace(0, LZ, nz)); Yv = np.full_like(Xv, YC)
    fc = cmap(norm(fxz))
    if smoke:
        fc[..., 3] = np.clip(norm(fxz) * 1.4, 0.05, 0.95)
    ax.plot_surface(Xv, Yv, Zv, facecolors=fc, shade=False, rstride=1, cstride=1,
                    linewidth=0, antialiased=False)
    ny, nx2 = fp2.shape
    Xh, Yh = np.meshgrid(np.linspace(0, LX, nx2), np.linspace(0, LY, ny))
    for fp, zc in ((fp2, ZB2), (fp1, Z2F)):
        c = cmap(norm(fp)); c[..., 3] = np.clip(norm(fp) * 1.4, 0.03, 0.9)
        ax.plot_surface(Xh, Yh, np.full_like(Xh, zc), facecolors=c, shade=False,
                        rstride=1, cstride=1, linewidth=0, antialiased=False)


def setup_ax(ax, title):
    ax.set_xlim(0, LX); ax.set_ylim(0, LY); ax.set_zlim(0, LZ)
    ax.set_box_aspect((LX, LY, LZ * 0.7))
    ax.view_init(elev=12, azim=-70)
    ax.set_xlabel("x (m)", fontsize=8); ax.set_zlabel("z (m)", fontsize=8)
    ax.set_yticks([0, 6]); ax.tick_params(labelsize=7); ax.set_title(title, fontsize=11)
    for name, zf in LEVELS:
        ax.text(0.5, YC, zf + 2.4, name, color="#036", fontsize=7, fontweight="bold")


def render_frame(fig, d, k, Tn, Sn):
    fig.clf()
    axT = fig.add_subplot(1, 2, 1, projection="3d"); axS = fig.add_subplot(1, 2, 2, projection="3d")
    draw_building(axT); draw_building(axS)
    surfaces(axT, d["Txz"][k], d["PB2"][k], d["P2F"][k], plt.cm.inferno, Tn, smoke=False)
    surfaces(axS, d["Sxz"][k], d["PB2"][k], d["P2F"][k], SMOKE, Sn, smoke=True)
    setup_ax(axT, "Temperature (fire)"); setup_ax(axS, "Smoke (soot)")
    fig.suptitle(f"Icheon Coupang logistics-center fire (2021) — FDS 3D reconstruction  (B2–4F)    t = {d['t'][k]:5.0f} s",
                 fontsize=12.5, fontweight="bold")


def main():
    d, nt = load()
    Tn = colors.Normalize(20, max(400, float(np.percentile(d["Txz"], 99.5))))
    smax = max(float(np.percentile(np.concatenate([d["Sxz"].ravel(), d["P2F"].ravel(), d["PB2"].ravel()]), 99.0)), 1e-4)
    Sn = colors.Normalize(0, smax)
    print(f"frames={nt} t_end={d['t'][-1]:.0f}s")

    fig = plt.figure(figsize=(13.5, 8))
    for tt in (60, 180, 320, 480):
        k = int(np.argmin(np.abs(d["t"] - tt)))
        render_frame(fig, d, k, Tn, Sn)
        fig.savefig(OUT / f"section3d_t{int(round(d['t'][k])):03d}.png", dpi=125)
        print("still:", int(round(d['t'][k])), "s")

    ks = np.linspace(0, nt - 1, min(50, nt)).astype(int)
    FuncAnimation(fig, lambda fi: (render_frame(fig, d, ks[fi], Tn, Sn), [])[1],
                  frames=len(ks), blit=False).save(
        OUT / "coupang_3d.gif", writer=PillowWriter(fps=8)); plt.close(fig)
    print("GIF: coupang_3d.gif")


if __name__ == "__main__":
    main()
