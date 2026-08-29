# -*- coding: utf-8 -*-
"""3D perspective visualization of the soundproof-tunnel fire FDS run."""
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

CHID = "sgi_soundtunnel"
DK = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "fds_decks"
OUT = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)
LX, LY, LZ, WALL_H, R = 140.0, 10.0, 8.0, 3.0, 5.0
YC, ZC = 5.0, WALL_H + R * 0.7
FIRE_X, TRUCK_L, TRUCK_W, TRUCK_H = 49.0, 8.0, 2.4, 2.8

SMOKE = colors.LinearSegmentedColormap.from_list(
    "smoke", [(0, (0.97, 0.97, 0.98)), (0.15, (0.72, 0.72, 0.75)),
              (0.5, (0.4, 0.4, 0.44)), (1.0, (0.05, 0.05, 0.07))])


def load():
    T = read_slice(DK / f"{CHID}_1_1.sf"); S = read_slice(DK / f"{CHID}_1_2.sf")
    Sc = read_slice(DK / f"{CHID}_1_3.sf")
    nt = min(len(x["times"]) for x in (T, S, Sc))
    return dict(t=T["times"][:nt],
                Txz=T["data"][:nt, :, 0, :].transpose(0, 2, 1),
                Sxz=S["data"][:nt, :, 0, :].transpose(0, 2, 1),
                Sc=Sc["data"][:nt, :, :, 0].transpose(0, 2, 1)), nt


def arch_pts(x, n=24):
    th = np.linspace(0, np.pi, n)
    return [(x, YC - R * np.cos(th[i]), WALL_H + R * np.sin(th[i])) for i in range(n)]


def draw_tunnel(ax):
    segs = []
    # side rails + floor edges
    for y in (0, LY):
        segs += [((0, y, 0), (LX, y, 0)), ((0, y, WALL_H), (LX, y, WALL_H))]
    segs += [((0, 0, 0), (0, LY, 0)), ((LX, 0, 0), (LX, LY, 0))]
    # arch ribs at several x-stations
    for x in np.linspace(0, LX, 8):
        p = arch_pts(x)
        segs += [(p[i], p[i + 1]) for i in range(len(p) - 1)]
    # crown line
    segs += [((0, YC, LZ), (LX, YC, LZ))]
    ax.add_collection3d(Line3DCollection(segs, colors="#0aa", lw=0.5, alpha=0.6))
    # truck
    tx0, tx1 = FIRE_X - TRUCK_L / 2, FIRE_X + TRUCK_L / 2
    c = [(tx0, YC - TRUCK_W / 2, 0), (tx1, YC - TRUCK_W / 2, 0), (tx1, YC + TRUCK_W / 2, 0), (tx0, YC + TRUCK_W / 2, 0),
         (tx0, YC - TRUCK_W / 2, TRUCK_H), (tx1, YC - TRUCK_W / 2, TRUCK_H), (tx1, YC + TRUCK_W / 2, TRUCK_H), (tx0, YC + TRUCK_W / 2, TRUCK_H)]
    e = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    ax.add_collection3d(Line3DCollection([(c[a], c[b]) for a, b in e], colors="#c00", lw=1.0))


def surfaces(ax, fxz, fc_plan, cmap, norm, smoke=True):
    nz, nx = fxz.shape
    Xv, Zv = np.meshgrid(np.linspace(0, LX, nx), np.linspace(0, LZ, nz)); Yv = np.full_like(Xv, YC)
    fc = cmap(norm(fxz))
    if smoke:
        fc[..., 3] = np.clip(norm(fxz) * 1.5, 0.06, 0.96)
    ax.plot_surface(Xv, Yv, Zv, facecolors=fc, shade=False, rstride=1, cstride=1, linewidth=0, antialiased=False)
    ny, nx2 = fc_plan.shape
    Xh, Yh = np.meshgrid(np.linspace(0, LX, nx2), np.linspace(0, LY, ny))
    c = cmap(norm(fc_plan)); c[..., 3] = np.clip(norm(fc_plan) * 1.3, 0.03, 0.85)
    ax.plot_surface(Xh, Yh, np.full_like(Xh, ZC), facecolors=c, shade=False, rstride=1, cstride=1, linewidth=0, antialiased=False)


def setup(ax, title):
    ax.set_xlim(0, LX); ax.set_ylim(0, LY); ax.set_zlim(0, LZ)
    ax.set_box_aspect((LX, LY * 3.0, LZ * 3.0))
    ax.view_init(elev=16, azim=-60)
    ax.set_xlabel("x — tunnel length (m)", fontsize=8); ax.set_zlabel("z (m)", fontsize=7)
    ax.set_yticks([]); ax.tick_params(labelsize=7); ax.set_title(title, fontsize=11)


def frame(fig, d, k, Tn, Sn):
    fig.clf()
    axT = fig.add_subplot(2, 1, 1, projection="3d"); axS = fig.add_subplot(2, 1, 2, projection="3d")
    draw_tunnel(axT); draw_tunnel(axS)
    surfaces(axT, d["Txz"][k], d["Sc"][k], plt.cm.inferno, Tn, smoke=False)
    surfaces(axS, d["Sxz"][k], d["Sc"][k], SMOKE, Sn, smoke=True)
    setup(axT, "Temperature (fire)"); setup(axS, "Smoke (soot)")
    fig.suptitle(f"Second Gyeongin soundproof-tunnel fire (2022) — FDS 3D    t = {d['t'][k]:5.0f} s",
                 fontsize=12.5, fontweight="bold")


def main():
    d, nt = load()
    Tn = colors.Normalize(5, max(400, float(np.percentile(d["Txz"], 99.5))))
    smax = max(float(np.percentile(np.concatenate([d["Sxz"].ravel(), d["Sc"].ravel()]), 99.0)), 1e-4)
    Sn = colors.Normalize(0, smax)
    print(f"frames={nt}")
    fig = plt.figure(figsize=(15, 8))
    for tt in (60, 120, 180, 280):
        k = int(np.argmin(np.abs(d["t"] - tt)))
        frame(fig, d, k, Tn, Sn); fig.savefig(OUT / f"tunnel3d_t{int(round(d['t'][k])):03d}.png", dpi=120)
        print("still:", int(round(d['t'][k])), "s")
    ks = np.linspace(0, nt - 1, min(45, nt)).astype(int)
    FuncAnimation(fig, lambda fi: (frame(fig, d, ks[fi], Tn, Sn), [])[1], frames=len(ks), blit=False).save(
        OUT / "tunnel_3d.gif", writer=PillowWriter(fps=8)); plt.close(fig)
    print("GIF: tunnel_3d.gif")


if __name__ == "__main__":
    main()
