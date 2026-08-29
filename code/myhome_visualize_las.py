"""Visualize hazard (v1) and structural vulnerability (v2) on the user's REAL
building LAS point cloud, with the building split into 2 rooms per floor.

v1 (hazard):       fire temperature / flood inundation depth
v2 (structural):   fire steel-strength fy(T)/fy0 (weakened=red) / flood load stress

  python code/myhome_visualize_las.py --all              # v1 + v2 for all
  python code/myhome_visualize_las.py --scenario X.json --mode structural
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
LAS = ROOT / "myhome" / "building_splat.las"
OUTDIR = ROOT / "myhome" / "renders"; OUTDIR.mkdir(parents=True, exist_ok=True)
FLOORS = 27
GRAY = np.array([0.80, 0.80, 0.82, 1.0])


def load_points(max_pts=45000):
    las = laspy.read(str(LAS))
    x, y, z = np.array(las.x), np.array(las.y), np.array(las.z)
    n = len(x)
    if n > max_pts:
        idx = np.random.default_rng(0).choice(n, max_pts, replace=False)
        x, y, z = x[idx], y[idx], z[idx]
    zf = (z - z.min()) / (z.max() - z.min())
    floor = np.clip((zf * FLOORS).astype(int) + 1, 1, FLOORS)
    # 2 rooms per floor: split along the wider horizontal axis (x or y)
    if np.ptp(x) >= np.ptp(y):
        comp = (x >= (x.min() + x.max()) / 2).astype(int) + 1   # 1=left, 2=right
    else:
        comp = (y >= (y.min() + y.max()) / 2).astype(int) + 1
    return x, y, z, floor, comp


CAL = 2.23   # FDS fire-room calibration (CFAST underestimates fire-room temp)


def _fire_floors(d):
    """Floors that are actively burning -> get the FDS ×CAL calibration.
    Single-compartment fire = the fire floor; travelling (spread) fire =
    every floor from the origin upward (each has its own &FIRE)."""
    ff = int(d.get("fire_floor", 0))
    if "spread" in d.get("scenario_id", ""):
        return set(range(ff, FLOORS + 1))
    return {ff}


def _calibrated_comp_temp(d):
    """FDS-calibrated per-compartment temperature — the physically-real value.
    BOTH panels (heat + structural) are derived from THIS so they stay
    consistent (no raw-vs-calibrated mismatch)."""
    raw = {int(f): {int(c): list(v) for c, v in cc.items()}
           for f, cc in d["per_comp_temp"].items()}
    fire = _fire_floors(d)
    out = {}
    for f, cc in raw.items():
        k = CAL if f in fire else 1.0
        out[f] = {c: [min(1200.0, 20 + (t - 20) * k) for t in arr] for c, arr in cc.items()}
    return out


def series_lookup(d, mode):
    """Return (get(floor,comp)->list, times, cmap, norm, label, vmax, kind)."""
    haz = d["hazard"]
    times = d.get("times_s") or d.get("times_min")
    if haz == "fire" and mode == "hazard":
        pc = _calibrated_comp_temp(d)
        vmax = max(120.0, max(max(v) for cc in pc.values() for v in cc.values()) * 1.05)
        return (lambda f, c: pc.get(f, {}).get(c, pc.get(f, {}).get(1, [20]*len(times))),
                times, cm.get_cmap("inferno"), colors.Normalize(20, vmax),
                "Temperature (°C, FDS-calibrated)", "fire heat", "gray_below", 40.0)
    if haz == "fire" and mode == "structural":
        # strength derived from the SAME calibrated temperature as the heat panel
        from myhome_structural import steel_strength_ratio
        ct = _calibrated_comp_temp(d)
        pc = {f: {c: [round(float(x), 4) for x in steel_strength_ratio(arr)]
                  for c, arr in cc.items()} for f, cc in ct.items()}
        return (lambda f, c: pc.get(f, {}).get(c, pc.get(f, {}).get(1, [1.0]*len(times))),
                times, cm.get_cmap("RdYlGn"), colors.Normalize(0.1, 1.0),
                "steel strength fy(T)/fy0", "structural integrity", "gray_above", 0.95)
    if haz == "flood" and mode == "hazard":
        pf = {int(f): v for f, v in d["per_floor"].items()}
        vmax = max(0.5, max(max(v) for v in pf.values()) * 1.05)
        return (lambda f, c: pf.get(f, [0]*len(times)), times, cm.get_cmap("Blues"),
                colors.Normalize(0, vmax), "Inundation depth (m)", "flood water", "gray_below", 0.01)
    if haz == "flood" and mode == "structural":
        pf = {int(f): v for f, v in d["per_floor_vuln"].items()}
        return (lambda f, c: pf.get(f, [0]*len(times)), times, cm.get_cmap("YlOrRd"),
                colors.Normalize(0, 1.0), "flood load stress (0–1)", "structural stress", "gray_below", 0.02)
    raise ValueError("bad")


def _panel(d, mode, floor, comp, times):
    """Return (vals_at(k), cmap, norm, clabel, gmode, gthr, kind)."""
    get, _, cmap, norm, clabel, kind, gmode, gthr = series_lookup(d, mode)
    cache = {(f, c): np.array(get(f, c)) for f in range(1, FLOORS + 1) for c in (1, 2)}
    def vals_at(k):
        return cache_arr[:, k]
    # vectorize: build a (npoints, nframes) array
    cache_arr = np.array([cache[(floor[i], comp[i])] for i in range(len(floor))])
    return vals_at, cmap, norm, clabel, gmode, gthr, kind


def render(scenario_json: Path, mode: str = "both", fps=6, max_frames=24):
    """Render ONE figure with LEFT = hazard, RIGHT = structural damage."""
    d = json.load(scenario_json.open())
    x, y, z, floor, comp = load_points(max_pts=32000)
    times = d.get("times_s") or d.get("times_min")
    idx = np.linspace(0, len(times) - 1, min(max_frames, len(times))).astype(int)
    aspect = (np.ptp(x), np.ptp(y), np.ptp(z))
    tunit = "s" if d["hazard"] == "fire" else "min"

    HL = _panel(d, "hazard", floor, comp, times)
    SL = _panel(d, "structural", floor, comp, times)

    fig = plt.figure(figsize=(12.5, 7.6))
    axH = fig.add_subplot(121, projection="3d")
    axS = fig.add_subplot(122, projection="3d")
    for ax, P, ttl in [(axH, HL, "재해 (hazard)"), (axS, SL, "구조 데미지 (structure)")]:
        mp = cm.ScalarMappable(norm=P[2], cmap=P[1]); mp.set_array([])
        fig.colorbar(mp, ax=ax, shrink=0.5, label=P[3], pad=0.02)

    def paint(ax, P, k):
        vals_at, cmap, norm, clabel, gmode, gthr, kind = P
        v = vals_at(k)
        active = v > gthr if gmode == "gray_below" else v < gthr
        inact = ~active
        # inactive structure faint+small, active (hazard/damage) bright+large
        ax.scatter(x[inact], y[inact], z[inact], c=[GRAY], s=1.0, marker=".", linewidths=0)
        if active.any():
            ax.scatter(x[active], y[active], z[active], c=cmap(norm(v[active])),
                       s=4.5, marker=".", linewidths=0)
        ax.set_box_aspect(aspect); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=10, azim=-62)
        return v

    GTCOL = {"normal": "#2E7D32", "damage": "#B86A00", "high_risk": "#C0392B", "collapse": "#7B1FA2"}

    def draw(fi):
        k = idx[fi]
        axH.clear(); axS.clear()
        paint(axH, HL, k)
        vS = paint(axS, SL, k)
        if d["hazard"] == "fire":
            wk = float((vS < 0.6).mean()) * 100
            dmgtxt = f"steel weakened {wk:.0f}%  (min fy/fy0 {vS.min():.2f})"
        else:
            st = float((vS > 0.05).mean()) * 100
            dmgtxt = f"load-stressed storeys {st:.0f}%"
        axH.set_title(f"LEFT: hazard  ({d['hazard']} {'heat' if d['hazard']=='fire' else 'water'})", fontsize=12)
        axS.set_title(f"RIGHT: structural damage  ·  {dmgtxt}", fontsize=12)
        gt = d.get("gt_risk_level", "")
        fig.suptitle(f"{d['scenario_id']}  ({d.get('label','')})    t={times[k]:.0f}{tunit}",
                     fontsize=13, fontweight="bold")
        # prominent damage-GT badge
        fig.text(0.5, 0.90, f"Damage GT:  {gt.upper()}", ha="center", fontsize=15,
                 fontweight="bold", color=GTCOL.get(gt, "#333"),
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GTCOL.get(gt, "#333"), lw=2))
        return []

    anim = FuncAnimation(fig, draw, frames=len(idx), blit=False)
    gif = OUTDIR / f"{d['scenario_id']}_dual.gif"
    anim.save(gif, writer=PillowWriter(fps=fps))
    # peak frame = hazard max
    Hget = HL[0]
    peak_fi = max(range(len(idx)), key=lambda fi: Hget(idx[fi]).max())
    draw(peak_fi)
    fig.savefig(OUTDIR / f"{d['scenario_id']}_dual_peak.png", dpi=115, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {gif.name} (+peak)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=Path)
    ap.add_argument("--mode", choices=["hazard", "structural", "both"], default="both")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    files = ([a.scenario] if a.scenario else
             sorted((ROOT / "datasets" / "myhome").glob("myhome_*.json")))
    for f in files:
        print(f"rendering {f.name} (dual panel) ...", flush=True)
        render(f)


if __name__ == "__main__":
    main()
