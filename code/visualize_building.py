"""BIM-style block visualization of fire/flood scenarios (per-frame animation).

Extrudes the building footprint into a simple box, stacks floors, and colors
each floor (and compartment, for fire) by the hazard intensity at each time
frame.  Proof-of-concept: not architecturally faithful, just a colored block
that updates over time.

    python visualize_building.py --hazard fire  --dataset-dir building_fire_200_v4 --scenario scenario_001
    python visualize_building.py --hazard flood --dataset-dir building_flood_200    --scenario scenario_007

Output: an animated GIF (one frame per sampled timestep) + a PNG of the peak frame.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def _box_faces(x0, x1, y0, y1, z0, z1):
    """Return the 6 quad faces of a cuboid for Poly3DCollection."""
    p = {
        "bottom": [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        "top":    [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        "front":  [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        "back":   [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        "left":   [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        "right":  [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    }
    return list(p.values())


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_fire(scenario_csv: Path):
    """frames[time] = {(floor, comp): temperature_c}; geometry info."""
    rows = list(csv.DictReader(scenario_csv.open()))
    frames = defaultdict(dict)
    for r in rows:
        t = float(r["time_s"])
        frames[t][(int(r["floor_id"]), int(r["compartment_id"]))] = float(r["temperature_c"])
    floors = int(rows[0]["floors"])
    comps = int(rows[0]["compartments_per_floor"])
    h = float(rows[0]["floor_height_m"])
    side = float(rows[0]["floor_area_m2"]) ** 0.5
    return frames, floors, comps, h, side, "fire"


def load_flood(scenario_csv: Path):
    """frames[time] = {floor: (inundation_depth, water_surface)}; geometry."""
    rows = list(csv.DictReader(scenario_csv.open()))
    frames = defaultdict(dict)
    water = {}
    for r in rows:
        t = float(r["time_min"])
        frames[t][int(r["floor_id"])] = float(r["inundation_depth_m"])
        water[t] = float(r["water_surface_m"])
    floors = int(rows[0]["floors"])
    h = float(rows[0]["floor_height_m"])
    side = float(rows[0]["floor_area_m2"]) ** 0.5
    ffe = float(rows[0]["first_floor_elevation_m"])
    return frames, floors, h, side, ffe, water, "flood"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render(hazard: str, dataset_dir: Path, scenario: str, out_dir: Path, fps: int, max_frames: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dataset_dir / "scenario_csv" / f"{scenario}.csv"

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    if hazard == "fire":
        frames, floors, comps, h, side, _ = load_fire(csv_path)
        times = sorted(frames)
        cmap = cm.get_cmap("hot")
        norm = colors.Normalize(vmin=20, vmax=max(800, max(max(f.values()) for f in frames.values())))
        cbar_label = "Temperature (°C)"
        # compartment grid
        cols = int(np.ceil(np.sqrt(comps)))
        rows_ = int(np.ceil(comps / cols))
        cw, cd = side / cols, side / rows_
    else:
        frames, floors, h, side, ffe, water, _ = load_flood(csv_path)
        times = sorted(frames)
        cmap = cm.get_cmap("Blues")
        norm = colors.Normalize(vmin=0.0, vmax=max(0.5, max(max(f.values()) for f in frames.values())))
        cbar_label = "Inundation depth (m)"

    # subsample frames for a reasonable gif
    if len(times) > max_frames:
        idx = np.linspace(0, len(times) - 1, max_frames).astype(int)
        times = [times[i] for i in idx]

    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    fig.colorbar(mappable, ax=ax, shrink=0.6, label=cbar_label)

    def draw(frame_i):
        ax.clear()
        t = times[frame_i]
        if hazard == "fire":
            for fl in range(1, floors + 1):
                for c in range(1, comps + 1):
                    ci = c - 1
                    r, cc = ci // cols, ci % cols
                    x0, x1 = cc * cw, (cc + 1) * cw
                    y0, y1 = r * cd, (r + 1) * cd
                    z0, z1 = (fl - 1) * h, fl * h
                    temp = frames[t].get((fl, c), 20.0)
                    col = cmap(norm(temp))
                    pc = Poly3DCollection(_box_faces(x0, x1, y0, y1, z0, z1),
                                          facecolor=col, edgecolor="k", linewidths=0.2, alpha=0.92)
                    ax.add_collection3d(pc)
            ax.set_title(f"{scenario}  fire  t = {t:.0f} s")
            zmax = floors * h
        else:
            for fl in range(1, floors + 1):
                z0, z1 = (fl - 1) * h, fl * h
                depth = frames[t].get(fl, 0.0)
                col = cmap(norm(depth)) if depth > 0 else (0.85, 0.85, 0.85, 1.0)
                pc = Poly3DCollection(_box_faces(0, side, 0, side, z0, z1),
                                      facecolor=col, edgecolor="k", linewidths=0.3, alpha=0.92)
                ax.add_collection3d(pc)
            # translucent water plane at the external water surface
            wl = water[t]
            if wl > 0.01:
                wx = side * 1.25
                plane = [[(-0.2 * side, -0.2 * side, wl), (wx, -0.2 * side, wl),
                          (wx, wx, wl), (-0.2 * side, wx, wl)]]
                ax.add_collection3d(Poly3DCollection(plane, facecolor=(0.2, 0.4, 0.9), alpha=0.25))
            ax.set_title(f"{scenario}  flood  t = {t:.0f} min   water={water[t]:.2f} m")
            zmax = floors * h

        ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_zlim(0, zmax)
        ax.set_box_aspect((1, 1, max(0.6, zmax / side)))
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("height (m)")
        ax.view_init(elev=18, azim=-60)
        return []

    anim = FuncAnimation(fig, draw, frames=len(times), blit=False)
    gif_path = out_dir / f"{scenario}_{hazard}.gif"
    anim.save(gif_path, writer=PillowWriter(fps=fps))

    # peak frame as a still
    if hazard == "fire":
        peak_i = max(range(len(times)), key=lambda i: max(frames[times[i]].values()))
    else:
        peak_i = max(range(len(times)), key=lambda i: water[times[i]])
    draw(peak_i)
    png_path = out_dir / f"{scenario}_{hazard}_peak.png"
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    print(f"frames rendered: {len(times)}")
    print(f"GIF: {gif_path}")
    print(f"peak still: {png_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazard", choices=["fire", "flood"], required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--scenario", default="scenario_001")
    ap.add_argument("--out-dir", type=Path, default=Path("viz_frames"))
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=40)
    args = ap.parse_args()
    render(args.hazard, args.dataset_dir, args.scenario, args.out_dir, args.fps, args.max_frames)


if __name__ == "__main__":
    main()
