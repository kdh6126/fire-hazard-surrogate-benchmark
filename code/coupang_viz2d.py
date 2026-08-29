# -*- coding: utf-8 -*-
"""2D visualization of the Icheon Coupang fire FDS run (6 levels B2..4F).

Vertical section (temperature + smoke) with building/rack/insulation overlay, plus
B2 and 2F floor-plan smoke. Writes key-time PNG stills and an animated GIF.

  python code/coupang_viz2d.py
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

CHID = "coupang_icheon"
DK = ROOT / "datasets" / "coupang_icheon_fds" / "fds_decks"
OUT = ROOT / "datasets" / "coupang_icheon_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)

LX, LY, LZ = 24.0, 6.0, 33.0
CLEAR, SLAB = 5.0, 0.5
LEVELS = [("B2", 0.0), ("B1", 5.5), ("1F", 11.0), ("2F", 16.5), ("3F", 22.0), ("4F", 27.5)]
SHAFT_X0, SHAFT_X1 = 18.0, 22.0
RACK_X = [5.0, 12.0]; RACK_W = 2.4; RACK_Y0, RACK_Y1 = 1.0, 5.0; RACK_H = 4.2
Z_B2, Z_2F = 2.5, 19.0

SMOKE = colors.LinearSegmentedColormap.from_list(
    "smoke", [(0, (0.97, 0.97, 0.98)), (0.15, (0.75, 0.75, 0.78)),
              (0.5, (0.42, 0.42, 0.46)), (1.0, (0.07, 0.07, 0.09))])


def load():
    T = read_slice(DK / f"{CHID}_1_1.sf"); S = read_slice(DK / f"{CHID}_1_2.sf")
    P2F = read_slice(DK / f"{CHID}_1_3.sf"); PB2 = read_slice(DK / f"{CHID}_1_4.sf")
    nt = min(len(x["times"]) for x in (T, S, P2F, PB2))
    return dict(t=T["times"][:nt],
                Txz=T["data"][:nt, :, 0, :].transpose(0, 2, 1),
                Sxz=S["data"][:nt, :, 0, :].transpose(0, 2, 1),
                P2F=P2F["data"][:nt, :, :, 0].transpose(0, 2, 1),
                PB2=PB2["data"][:nt, :, :, 0].transpose(0, 2, 1)), nt


def draw_section(ax):
    ax.add_patch(Rectangle((0, 0), LX, 0.2, color="#333"))                    # ground
    ax.add_patch(Rectangle((0, LZ - 0.2), LX, 0.2, color="#333"))             # roof
    for name, zf in LEVELS:
        if zf > 0:  # slab below this level, with shaft gap
            ax.add_patch(Rectangle((0, zf - SLAB), SHAFT_X0, SLAB, color="#555"))
            ax.add_patch(Rectangle((SHAFT_X1, zf - SLAB), LX - SHAFT_X1, SLAB, color="#555"))
        for cx in RACK_X:  # BLUE storage racks
            ax.add_patch(Rectangle((cx - RACK_W / 2, zf + 0.2), RACK_W, RACK_H,
                                   fill=False, ec="#0af", lw=1.0))
        # GOLD insulation facade panel on the right wall
        ax.add_patch(Rectangle((LX - 0.5, zf + 0.2), 0.5, CLEAR - 0.0, color="#d4a017", alpha=0.55))
        ax.text(0.3, zf + 2.4, name, color="#036", fontsize=8, fontweight="bold")
    ax.axvspan(SHAFT_X0, SHAFT_X1, color="none")
    ax.text((SHAFT_X0 + SHAFT_X1) / 2, LZ - 1.4, "shaft", color="#c33", ha="center",
            va="top", fontsize=7, style="italic")


def draw_plan(ax, z, shaft=False):
    ax.add_patch(Rectangle((0, 0), LX, LY, fill=False, ec="#333", lw=1.2))
    for cx in RACK_X:
        ax.add_patch(Rectangle((cx - RACK_W / 2, RACK_Y0), RACK_W, RACK_Y1 - RACK_Y0,
                               fill=False, ec="#0af", lw=1.0))
    ax.add_patch(Rectangle((LX - 0.5, 0.5), 0.5, LY - 1.0, color="#d4a017", alpha=0.55))  # insulation wall
    if shaft:
        ax.add_patch(Rectangle((SHAFT_X0, 0), SHAFT_X1 - SHAFT_X0, LY, fill=False,
                               ec="#c33", lw=1.2, ls="--"))


def make_fig(d, k, Tn, Sn):
    fig = plt.figure(figsize=(12.5, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[3.1, 0.85], width_ratios=[1, 1, 0.05],
                          hspace=0.2, wspace=0.28, left=0.06, right=0.93, top=0.9, bottom=0.06)
    aT = fig.add_subplot(gs[0, 0]); aS = fig.add_subplot(gs[0, 1])
    a2 = fig.add_subplot(gs[1, 0]); a1 = fig.add_subplot(gs[1, 1])
    extZ = [0, LX, 0, LZ]; extY = [0, LX, 0, LY]

    imT = aT.imshow(d["Txz"][k], extent=extZ, origin="lower", aspect="auto",
                    cmap="inferno", norm=Tn, interpolation="bilinear")
    draw_section(aT); aT.set_title("Vertical section — temperature", fontsize=10.5, loc="left")
    aT.set_ylabel("z (m)"); aT.set_xlabel("x (m)")
    imS = aS.imshow(d["Sxz"][k], extent=extZ, origin="lower", aspect="auto",
                    cmap=SMOKE, norm=Sn, interpolation="bilinear")
    draw_section(aS); aS.set_title("Vertical section — smoke (soot)", fontsize=10.5, loc="left")
    aS.set_xlabel("x (m)")
    im2 = a2.imshow(d["PB2"][k], extent=extY, origin="lower", aspect="equal",
                    cmap=SMOKE, norm=Sn, interpolation="bilinear")
    draw_plan(a2, Z_B2); a2.set_title(f"B2 plan — smoke (z={Z_B2:.0f} m)", fontsize=9, loc="left")
    a2.set_ylabel("y (m)"); a2.set_xlabel("x (m)")
    im1 = a1.imshow(d["P2F"][k], extent=extY, origin="lower", aspect="equal",
                    cmap=SMOKE, norm=Sn, interpolation="bilinear")
    draw_plan(a1, Z_2F, shaft=True); a1.set_title(f"2F plan — smoke (z={Z_2F:.0f} m)", fontsize=9, loc="left")
    a1.set_xlabel("x (m)")

    cbT = fig.add_axes([0.945, 0.55, 0.014, 0.28]); fig.colorbar(imT, cax=cbT, label="T (°C)")
    cbS = fig.add_axes([0.945, 0.20, 0.014, 0.28]); fig.colorbar(imS, cax=cbS, label="soot (kg/kg)")
    fig.suptitle(f"Icheon Coupang logistics-center fire (2021) — FDS reconstruction  (B2–4F)    t = {d['t'][k]:5.0f} s",
                 fontsize=12.5, fontweight="bold", x=0.06, ha="left")
    # legend note
    fig.text(0.06, 0.925, "blue = storage racks   gold = insulation (sandwich-panel) facade   red-dash = shaft",
             fontsize=8, color="#444")
    return fig, (imT, imS, im2, im1)


def main():
    d, nt = load()
    Tn = colors.Normalize(20, max(400, float(np.percentile(d["Txz"], 99.5))))
    smax = max(float(np.percentile(np.concatenate([d["Sxz"].ravel(), d["P2F"].ravel(), d["PB2"].ravel()]), 99.0)), 1e-4)
    Sn = colors.Normalize(0, smax)
    print(f"frames={nt} t_end={d['t'][-1]:.0f}s Tmax={d['Txz'].max():.0f}C soot_norm={smax:.2e}")

    for tt in (60, 180, 320, 480):
        k = int(np.argmin(np.abs(d["t"] - tt)))
        fig, _ = make_fig(d, k, Tn, Sn)
        fig.savefig(OUT / f"section_t{int(round(d['t'][k])):03d}.png", dpi=130); plt.close(fig)
        print("still:", int(round(d['t'][k])), "s")

    ks = np.linspace(0, nt - 1, min(70, nt)).astype(int)
    fig, ims = make_fig(d, ks[0], Tn, Sn); ttl = fig.texts[0]

    def upd(fi):
        k = ks[fi]
        ims[0].set_data(d["Txz"][k]); ims[1].set_data(d["Sxz"][k])
        ims[2].set_data(d["PB2"][k]); ims[3].set_data(d["P2F"][k])
        ttl.set_text(f"Icheon Coupang logistics-center fire (2021) — FDS reconstruction  (B2–4F)    t = {d['t'][k]:5.0f} s")
        return ims

    FuncAnimation(fig, upd, frames=len(ks), blit=False).save(
        OUT / "coupang_section.gif", writer=PillowWriter(fps=10)); plt.close(fig)
    print("GIF: coupang_section.gif")


if __name__ == "__main__":
    main()
