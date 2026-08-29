"""Building-shape (3D) visualization of REAL CFAST/SWMM hazard data — type 2.

Renders the building as a 3D stack of compartment boxes whose colours follow the
real simulator field (CFAST temperature / SWMM water depth), with structural
vulnerability highlighted, animated over time as a GIF.  Complements the grid /
section view (visualize_hazard_fields.py, type 1).

  python visualize_building_form.py --hazard fire  --dataset-dir datasets/real_fire_test  --scenario fire_0006
  python visualize_building_form.py --hazard flood --dataset-dir datasets/real_flood_test --scenario scenario_002
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def steel_strength_ratio(T):
    T = np.asarray(T, float)
    return np.where(T <= 100, 1.0,
           np.where(T <= 400, 1.0 - 0.08 * (T - 100) / 300,
           np.where(T <= 600, 0.92 - 0.47 * (T - 400) / 200,
           np.where(T <= 800, 0.45 - 0.30 * (T - 600) / 200, 0.15))))


def _box(x0, x1, y0, y1, z0, z1):
    return [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]


def render_fire(dataset, scenario, out_dir, fps, max_frames):
    scen = {s["scenario_id"]: s for s in json.load((dataset / "scenarios.json").open())}[scenario]
    ts = json.load((dataset / "compartment_timeseries" / f"{scenario}.json").open())
    floors = scen["floors"]; comps = scen["comps_per_floor"]
    h = scen["floor_height_m"]; side = (scen["floor_area_m2"]) ** 0.5
    cw = side / comps
    times = ts["times_s"]
    # field[t][f-1, c-1] = upper layer temp
    T = np.full((len(times), floors, comps), 20.0)
    for name, ser in ts["compartments"].items():
        if not name.startswith("R"):
            continue
        f, c = name[1:].split("_"); f = int(f); c = int(c)
        ult = ser.get("ult", [])
        for k in range(min(len(times), len(ult))):
            T[k, f - 1, c - 1] = ult[k]
    idx = np.linspace(0, len(times) - 1, min(max_frames, len(times))).astype(int)
    vmax = max(150.0, T.max() * 1.05)
    cmap = cm.get_cmap("inferno"); norm = colors.Normalize(20, vmax)

    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(111, projection="3d")
    mapp = cm.ScalarMappable(norm=norm, cmap=cmap); mapp.set_array([])
    fig.colorbar(mapp, ax=ax, shrink=0.6, label="CFAST upper-layer temp (°C)")

    def draw(i):
        ax.clear()
        k = idx[i]
        for f in range(floors):
            for c in range(comps):
                temp = T[k, f, c]
                col = cmap(norm(temp))
                pc = Poly3DCollection(_box(c * cw, (c + 1) * cw, 0, side, f * h, (f + 1) * h),
                                      facecolor=col, edgecolor="k", linewidths=0.25, alpha=0.93)
                ax.add_collection3d(pc)
                # mark structurally weakened compartment (steel strength < 0.6)
                if steel_strength_ratio(temp) < 0.6:
                    ax.text(c * cw + cw / 2, side / 2, f * h + h / 2, "✕", color="lime",
                            fontsize=12, ha="center", va="center", weight="bold")
        ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_zlim(0, floors * h)
        ax.set_box_aspect((1, 1, max(0.6, floors * h / side)))
        ax.set_title(f"{scenario}  fire (CFAST)  t={times[k]:.0f}s  max {T[k].max():.0f}°C")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("height (m)")
        ax.view_init(elev=16, azim=-62)
        return []

    anim = FuncAnimation(fig, draw, frames=len(idx), blit=False)
    gif = out_dir / f"{scenario}_fire_building.gif"
    anim.save(gif, writer=PillowWriter(fps=fps)); plt.close(fig)
    print("saved", gif)


def render_flood(dataset, scenario, out_dir, fps, max_frames):
    scen = {s["scenario_id"]: s for s in json.load((dataset / "scenarios.json").open())}[scenario]
    ts = json.load((dataset / "depth_timeseries" / f"{scenario}.json").open())
    floors = scen["floors"]; h = scen["floor_height_m"]; ffe = scen["first_floor_elevation_m"]
    side = (scen["floor_area_m2"]) ** 0.5
    times = ts["times_min"]; depth = ts["depth_m"]
    idx = np.linspace(0, len(times) - 1, min(max_frames, len(times))).astype(int)
    roof = ffe + floors * h; y0 = min(0.0, ffe) - 0.3
    vmax = max(0.5, max(depth) if depth else 0.5)
    cmap = cm.get_cmap("Blues"); norm = colors.Normalize(0, vmax)

    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(111, projection="3d")
    mapp = cm.ScalarMappable(norm=norm, cmap=cmap); mapp.set_array([])
    fig.colorbar(mapp, ax=ax, shrink=0.6, label="SWMM inundation depth (m)")

    def draw(i):
        ax.clear()
        k = idx[i]; wl = depth[k]
        for f in range(1, floors + 1):
            z0 = ffe + (f - 1) * h; z1 = ffe + f * h
            inund = max(0.0, wl - z0)
            col = cmap(norm(min(inund, vmax))) if inund > 0 else (0.85, 0.85, 0.85, 1.0)
            pc = Poly3DCollection(_box(0, side, 0, side, z0, z1),
                                  facecolor=col, edgecolor="k", linewidths=0.3, alpha=0.93)
            ax.add_collection3d(pc)
            if inund > 0:  # mark inundated (structurally loaded) storey
                ax.text(side / 2, side / 2, z0 + h / 2, "≈", color="red", fontsize=13,
                        ha="center", va="center", weight="bold")
        # translucent water surface plane
        if wl > 0.01:
            wx = side * 1.2
            ax.add_collection3d(Poly3DCollection(
                [[(-0.2 * side, -0.2 * side, wl), (wx, -0.2 * side, wl), (wx, wx, wl), (-0.2 * side, wx, wl)]],
                facecolor=(0.2, 0.4, 0.9), alpha=0.25))
        ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_zlim(y0, roof)
        ax.set_box_aspect((1, 1, max(0.6, (roof - y0) / side)))
        ax.set_title(f"{scenario}  flood (SWMM)  t={times[k]:.0f}min  water {wl:.2f}m")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("elevation (m)")
        ax.view_init(elev=16, azim=-62)
        return []

    anim = FuncAnimation(fig, draw, frames=len(idx), blit=False)
    gif = out_dir / f"{scenario}_flood_building.gif"
    anim.save(gif, writer=PillowWriter(fps=fps)); plt.close(fig)
    print("saved", gif)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazard", choices=["fire", "flood"], required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("visualizations/viz_building"))
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=30)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.hazard == "fire":
        render_fire(a.dataset_dir, a.scenario, a.out_dir, a.fps, a.max_frames)
    else:
        render_flood(a.dataset_dir, a.scenario, a.out_dir, a.fps, a.max_frames)


if __name__ == "__main__":
    main()
