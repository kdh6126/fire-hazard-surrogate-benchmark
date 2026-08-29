"""Gradient field visualizations with structural-vulnerability overlay + GIF.

Fire  : (A) temperature field over the building section (smooth gradient)
        (B) structural integrity = steel strength ratio fy(T)/fy0 (green->red),
            weakened members (ratio<0.5) hatched.
Flood : (A) water column filling the building elevation (depth gradient)
        (B) structural stress on the storeys from water load (red gradient),
            vulnerable storeys (inundated + high load) outlined.

Each renders an animated GIF over time.

  python visualize_hazard_fields.py --hazard fire  --dataset-dir building_fire_200_v4   --scenario scenario_040
  python visualize_hazard_fields.py --hazard flood --dataset-dir building_flood_200      --scenario scenario_004
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from matplotlib import cm


# ---- steel strength reduction fy(T)/fy0 (EC3-style, matches enrich module) ----
def steel_strength_ratio(T):
    T = np.asarray(T, dtype=float)
    r = np.where(T <= 100, 1.0,
        np.where(T <= 400, 1.0 - 0.08 * (T - 100) / 300,
        np.where(T <= 600, 0.92 - 0.47 * (T - 400) / 200,
        np.where(T <= 800, 0.45 - 0.30 * (T - 600) / 200, 0.15))))
    return r


# ===========================================================================
# FIRE
# ===========================================================================
def render_fire(dataset, scenario, out_dir, fps, max_frames):
    rows = list(csv.DictReader((dataset / "scenario_csv" / f"{scenario}.csv").open()))
    floors = int(rows[0]["floors"]); comps = int(rows[0]["compartments_per_floor"])
    frames = defaultdict(lambda: np.full((floors, comps), 20.0))
    for r in rows:
        frames[float(r["time_s"])][int(r["floor_id"]) - 1, int(r["compartment_id"]) - 1] = float(r["temperature_c"])
    times = sorted(frames)
    if len(times) > max_frames:
        times = [times[i] for i in np.linspace(0, len(times) - 1, max_frames).astype(int)]
    # adaptive scale so the gradient uses the full colour range for this scenario
    vmax = max(200.0, max(frames[t].max() for t in times) * 1.05)

    fig, (axT, axS) = plt.subplots(1, 2, figsize=(13, 6))
    normT = Normalize(20, vmax); normS = Normalize(0, 1)
    imT = axT.imshow(frames[times[0]], origin="lower", cmap="inferno", norm=normT,
                     interpolation="bilinear", aspect="auto", extent=[0, comps, 0, floors])
    imS = axS.imshow(steel_strength_ratio(frames[times[0]]), origin="lower", cmap="RdYlGn",
                     norm=normS, interpolation="bilinear", aspect="auto", extent=[0, comps, 0, floors])
    fig.colorbar(imT, ax=axT, label="Temperature (°C)", shrink=0.85)
    fig.colorbar(imS, ax=axS, label="Steel strength ratio fy(T)/fy0", shrink=0.85)
    for ax in (axT, axS):
        ax.set_xticks(range(comps + 1)); ax.set_yticks(range(floors + 1))
        ax.set_xlabel("compartment"); ax.set_ylabel("floor")
        ax.grid(color="w", lw=0.5, alpha=0.3)

    def draw(i):
        t = times[i]; T = frames[t]; sr = steel_strength_ratio(T)
        imT.set_data(T); imS.set_data(sr)
        axT.set_title(f"Fire heat distribution   t = {t:.0f} s   (max {T.max():.0f}°C)")
        axS.set_title("Structural integrity (red = weakened steel)")
        # mark weakened compartments (strength<0.5) with hatch markers
        [c.remove() for c in list(axS.collections)]
        ys, xs = np.where(sr < 0.5)
        if len(xs):
            axS.scatter(xs + 0.5, ys + 0.5, marker="x", c="k", s=60, linewidths=1.5)
        return imT, imS

    anim = FuncAnimation(fig, draw, frames=len(times), blit=False)
    fig.suptitle(f"{scenario} — fire", fontsize=13)
    fig.tight_layout()
    gif = out_dir / f"{scenario}_fire_fields.gif"
    anim.save(gif, writer=PillowWriter(fps=fps)); plt.close(fig)
    print("saved", gif)


# ===========================================================================
# FLOOD
# ===========================================================================
def render_flood(dataset, scenario, out_dir, fps, max_frames):
    rows = list(csv.DictReader((dataset / "scenario_csv" / f"{scenario}.csv").open()))
    floors = int(rows[0]["floors"]); fh = float(rows[0]["floor_height_m"])
    ffe = float(rows[0]["first_floor_elevation_m"])
    side = float(rows[0]["floor_area_m2"]) ** 0.5
    frames = {}
    for r in rows:
        t = float(r["time_min"]); f = int(r["floor_id"])
        d = frames.setdefault(t, {"water": float(r["water_surface_m"]), "load": {}, "inund": {}, "margin": {}})
        d["load"][f] = float(r["total_lateral_kn"]); d["inund"][f] = float(r["inundation_depth_m"])
        d["margin"][f] = float(r["failure_margin"])
    times = sorted(frames)
    if len(times) > max_frames:
        times = [times[i] for i in np.linspace(0, len(times) - 1, max_frames).astype(int)]

    y0 = min(0.0, ffe) - 0.3                 # ground/basement bottom
    roof = ffe + floors * fh
    ny, nx = 240, 80
    ygrid = np.linspace(y0, roof, ny)
    max_water = max(frames[t]["water"] for t in times)
    max_load = max((max(frames[t]["load"].values()) for t in times), default=1.0) or 1.0

    fig, (axW, axS) = plt.subplots(1, 2, figsize=(12, 6.5))
    normW = Normalize(0, max(max_water, 0.5)); normS = Normalize(0, max_load)
    blank = np.full((ny, nx), np.nan)
    imW = axW.imshow(blank, origin="lower", cmap="Blues", norm=normW, aspect="auto",
                     extent=[0, side, y0, roof], interpolation="bilinear")
    imS = axS.imshow(blank, origin="lower", cmap="Reds", norm=normS, aspect="auto",
                     extent=[0, side, y0, roof], interpolation="bilinear")
    fig.colorbar(imW, ax=axW, label="Water depth (m)", shrink=0.85)
    fig.colorbar(imS, ax=axS, label="Lateral water load on storey (kN)", shrink=0.85)

    def floor_lines(ax):
        for k in range(floors + 1):
            y = ffe + k * fh
            ax.axhline(y, color="0.3", lw=0.8)
        ax.axhline(0, color="saddlebrown", lw=2)        # ground line
        ax.set_xlim(0, side); ax.set_ylim(y0, roof)
        ax.set_xlabel("width (m)"); ax.set_ylabel("elevation (m)")

    def draw(i):
        t = times[i]; fr = frames[t]
        # water depth field (gradient by depth below surface)
        W = np.full((ny, nx), np.nan)
        wmask = ygrid < fr["water"]
        depth_col = np.where(wmask, fr["water"] - ygrid, np.nan)
        W[:] = depth_col[:, None]
        imW.set_data(W)
        # structural stress field: each storey band colored by its lateral load
        S = np.full((ny, nx), np.nan)
        for f in range(1, floors + 1):
            lo = ffe + (f - 1) * fh; hi = ffe + f * fh
            band = (ygrid >= lo) & (ygrid < hi)
            if fr["load"].get(f, 0) > 0:
                S[band, :] = fr["load"][f]
        imS.set_data(S)
        for ax in (axW, axS):
            ax.clear()
        floor_lines(axW); floor_lines(axS)
        axW.imshow(W, origin="lower", cmap="Blues", norm=normW, aspect="auto",
                   extent=[0, side, y0, roof], interpolation="bilinear", zorder=0)
        axS.imshow(S, origin="lower", cmap="Reds", norm=normS, aspect="auto",
                   extent=[0, side, y0, roof], interpolation="bilinear", zorder=0)
        # water surface line
        axW.axhline(fr["water"], color="navy", lw=1.5, ls="--")
        # outline vulnerable storeys (inundated + weakened margin)
        for f in range(1, floors + 1):
            if fr["inund"].get(f, 0) > 0 and fr["margin"].get(f, 1) < 0.85:
                lo = ffe + (f - 1) * fh
                axS.add_patch(plt.Rectangle((0, lo), side, fh, fill=False, edgecolor="red", lw=2.5, zorder=5))
        axW.set_title(f"Water distribution   t = {t:.0f} min   (surface {fr['water']:.2f} m)")
        axS.set_title("Structural stress (red box = vulnerable storey)")
        return imW, imS

    anim = FuncAnimation(fig, draw, frames=len(times), blit=False)
    fig.suptitle(f"{scenario} — flood", fontsize=13)
    fig.tight_layout()
    gif = out_dir / f"{scenario}_flood_fields.gif"
    anim.save(gif, writer=PillowWriter(fps=fps)); plt.close(fig)
    print("saved", gif)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazard", choices=["fire", "flood"], required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--scenario", default="scenario_001")
    ap.add_argument("--out-dir", type=Path, default=Path("viz_fields"))
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=36)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.hazard == "fire":
        render_fire(a.dataset_dir, a.scenario, a.out_dir, a.fps, a.max_frames)
    else:
        render_flood(a.dataset_dir, a.scenario, a.out_dir, a.fps, a.max_frames)


if __name__ == "__main__":
    main()
