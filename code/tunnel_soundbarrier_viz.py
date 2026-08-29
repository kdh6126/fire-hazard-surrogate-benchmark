# -*- coding: utf-8 -*-
"""2D visualization of the Second Gyeongin soundproof-tunnel fire FDS run.

Longitudinal section (temperature + smoke), ceiling smoke plan, and head-height
visibility (evacuation constraint). Key-time PNG stills + animated GIF.

  python code/tunnel_soundbarrier_viz.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice

CHID = "sgi_soundtunnel"
DK = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "fds_decks"
OUT = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)

LX, LY, LZ = 140.0, 10.0, 8.0
WALL_H, R = 3.0, 5.0
FIRE_X, TRUCK_L, TRUCK_W, TRUCK_H = 49.0, 8.0, 2.4, 2.8
PANEL_LEN = 10.0

SMOKE = colors.LinearSegmentedColormap.from_list(
    "smoke", [(0, (0.97, 0.97, 0.98)), (0.15, (0.72, 0.72, 0.75)),
              (0.5, (0.40, 0.40, 0.44)), (1.0, (0.05, 0.05, 0.07))])
VIS = colors.LinearSegmentedColormap.from_list(  # clear(green)->dangerous(red)
    "vis", [(0, (0.6, 0.05, 0.05)), (0.15, (0.85, 0.4, 0.1)),
            (0.4, (0.9, 0.85, 0.2)), (1.0, (0.2, 0.7, 0.3))])


def load():
    T = read_slice(DK / f"{CHID}_1_1.sf"); S = read_slice(DK / f"{CHID}_1_2.sf")
    Sc = read_slice(DK / f"{CHID}_1_3.sf")
    V = read_slice(DK / f"{CHID}_1_5.sf")
    nt = min(len(x["times"]) for x in (T, S, Sc, V))
    return dict(t=T["times"][:nt],
                Txz=T["data"][:nt, :, 0, :].transpose(0, 2, 1),
                Sxz=S["data"][:nt, :, 0, :].transpose(0, 2, 1),
                Sc=Sc["data"][:nt, :, :, 0].transpose(0, 2, 1),
                Vis=V["data"][:nt, :, :, 0].transpose(0, 2, 1)), nt


def draw_tunnel(ax, section=True):
    if section:
        ax.add_patch(Rectangle((0, 0), LX, 0.15, color="#333"))     # road
        ax.plot([0, LX], [LZ, LZ], color="#0aa", lw=1.5)            # PMMA crown
        for xp in np.arange(PANEL_LEN, LX, PANEL_LEN):              # panel joints
            ax.axvline(xp, color="#3aa", lw=0.4, alpha=0.5)
        ax.add_patch(Rectangle((FIRE_X - TRUCK_L / 2, 0.15), TRUCK_L, TRUCK_H,
                               fill=False, ec="#c00", lw=1.4))
        ax.text(FIRE_X, TRUCK_H + 0.5, "truck", color="#c00", ha="center", fontsize=8)
        ax.set_ylim(0, LZ)
    else:
        ax.add_patch(Rectangle((0, 0), LX, LY, fill=False, ec="#333", lw=1.0))
        ax.add_patch(Rectangle((FIRE_X - TRUCK_L / 2, LY / 2 - TRUCK_W / 2), TRUCK_L, TRUCK_W,
                               fill=False, ec="#c00", lw=1.2))
        ax.set_ylim(0, LY)
    ax.set_xlim(0, LX)


def make_fig(d, k, Tn, Sn, Vn):
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(4, 1, hspace=0.55, left=0.055, right=0.9, top=0.9, bottom=0.06)
    aT, aS, aC, aV = [fig.add_subplot(gs[i, 0]) for i in range(4)]
    extZ = [0, LX, 0, LZ]; extY = [0, LX, 0, LY]

    imT = aT.imshow(d["Txz"][k], extent=extZ, origin="lower", aspect=3.0, cmap="inferno",
                    norm=Tn, interpolation="bilinear"); draw_tunnel(aT)
    aT.set_title("Longitudinal section — temperature", fontsize=10.5, loc="left"); aT.set_ylabel("z (m)")
    imS = aS.imshow(d["Sxz"][k], extent=extZ, origin="lower", aspect=3.0, cmap=SMOKE,
                    norm=Sn, interpolation="bilinear"); draw_tunnel(aS)
    aS.set_title("Longitudinal section — smoke (soot)", fontsize=10.5, loc="left"); aS.set_ylabel("z (m)")
    imC = aC.imshow(d["Sc"][k], extent=extY, origin="lower", aspect=3.0, cmap=SMOKE,
                    norm=Sn, interpolation="bilinear"); draw_tunnel(aC, section=False)
    aC.set_title("Ceiling plan — smoke", fontsize=10.5, loc="left"); aC.set_ylabel("y (m)")
    imV = aV.imshow(d["Vis"][k], extent=extY, origin="lower", aspect=3.0, cmap=VIS,
                    norm=Vn, interpolation="bilinear"); draw_tunnel(aV, section=False)
    aV.set_title("Visibility at head height z=1.8 m (evacuation)", fontsize=10.5, loc="left")
    aV.set_ylabel("y (m)"); aV.set_xlabel("x  —  tunnel length (m)")

    fig.colorbar(imT, ax=aT, fraction=0.012, pad=0.006, label="T (°C)")
    fig.colorbar(imS, ax=aS, fraction=0.012, pad=0.006, label="soot")
    fig.colorbar(imC, ax=aC, fraction=0.012, pad=0.006, label="soot")
    fig.colorbar(imV, ax=aV, fraction=0.012, pad=0.006, label="vis (m)")
    fig.suptitle(f"Second Gyeongin soundproof-tunnel fire (2022) — FDS reconstruction    t = {d['t'][k]:5.0f} s",
                 fontsize=13, fontweight="bold", x=0.055, ha="left")
    fig.text(0.055, 0.925, "cyan = PMMA soundproof panels   red = waste truck (ignition)   "
             "no mechanical smoke extraction (ends open only)", fontsize=8.5, color="#444")
    return fig, (imT, imS, imC, imV)


def main():
    d, nt = load()
    Tn = colors.Normalize(5, max(400, float(np.percentile(d["Txz"], 99.5))))
    smax = max(float(np.percentile(np.concatenate([d["Sxz"].ravel(), d["Sc"].ravel()]), 99.0)), 1e-4)
    Sn = colors.Normalize(0, smax)
    Vn = colors.Normalize(0, 30)   # visibility 0..30 m (10 m ~ evacuation limit)
    print(f"frames={nt} t_end={d['t'][-1]:.0f}s Tmax={d['Txz'].max():.0f}C")

    for tt in (45, 100, 160, 260):
        k = int(np.argmin(np.abs(d["t"] - tt)))
        fig, _ = make_fig(d, k, Tn, Sn, Vn)
        fig.savefig(OUT / f"tunnel_t{int(round(d['t'][k])):03d}.png", dpi=125); plt.close(fig)
        print("still:", int(round(d['t'][k])), "s")

    ks = np.linspace(0, nt - 1, min(60, nt)).astype(int)
    fig, ims = make_fig(d, ks[0], Tn, Sn, Vn); ttl = fig.texts[0]

    def upd(fi):
        k = ks[fi]
        ims[0].set_data(d["Txz"][k]); ims[1].set_data(d["Sxz"][k])
        ims[2].set_data(d["Sc"][k]); ims[3].set_data(d["Vis"][k])
        ttl.set_text(f"Second Gyeongin soundproof-tunnel fire (2022) — FDS reconstruction    t = {d['t'][k]:5.0f} s")
        return ims

    FuncAnimation(fig, upd, frames=len(ks), blit=False).save(
        OUT / "tunnel_section.gif", writer=PillowWriter(fps=10)); plt.close(fig)
    print("GIF: tunnel_section.gif")


if __name__ == "__main__":
    main()
