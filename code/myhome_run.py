"""Generate + run 5 fire and 5 flood scenarios for the user's real building
(RC, 27 floors, 206.0548 m2/floor, seismic VII 0.2039g) and save per-floor
hazard time series for LAS visualization.
"""

from __future__ import annotations
import json, math, dataclasses
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import real_fire_cfast as rfc
import building_flood_pipeline as bfp
from pyswmm import Simulation, Nodes

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "myhome"
OUT.mkdir(parents=True, exist_ok=True)

FLOORS = 27
AREA = 206.0548
FLOOR_H = 2.9          # ~78 m total (27 floors)

# ---------------- FIRE: 5 scenarios ----------------
FIRE_CFG = [   # (fire_floor, hrr_kw, plateau_s, label)
    (2,  5000, 700, "low-floor large fire"),
    (7,  3500, 600, "mid-low office fire"),
    (14, 4500, 650, "mid-rise fire"),
    (20, 3000, 500, "high-floor fire"),
    (26, 6000, 800, "top-floor severe fire"),
]


def run_fire():
    decks = OUT / "fire" / "cfast_decks"; decks.mkdir(parents=True, exist_ok=True)
    scen = []
    for i, (ff, hrr, plat, lab) in enumerate(FIRE_CFG, 1):
        s = rfc.FireScenario(scenario_id=f"myhome_fire_{i}", floors=FLOORS, comps_per_floor=2,
                             floor_area_m2=AREA, floor_height_m=FLOOR_H, opening_ratio=0.10,
                             fire_floor=ff, fire_comp=1, hrr_peak_kw=hrr, rise_time_s=120,
                             decay_time_s=400, burn_plateau_s=plat, soot_yield=0.03,
                             sim_time_s=1800)
        (decks / f"{s.scenario_id}.in").write_text(rfc.render_building_deck(s))
        scen.append((s, lab))
    names = [f"{s.scenario_id}.in" for s, _ in scen]
    print(f"running {len(names)} myhome FIRE CFAST decks (27 floors)...", flush=True)
    rfc.run_cfast_pool(decks, names, workers=5, timeout_each=300)
    for s, lab in scen:
        cp = decks / f"{s.scenario_id}_compartments.csv"
        if not cp.exists():
            print(f"  [MISS] {s.scenario_id}"); continue
        comps, times = rfc.parse_compartments(cp)
        per_floor = {}
        for k, v in comps.items():
            fl = int(k[1:].split("_")[0])
            arr = v["ult"]
            per_floor[fl] = [max(per_floor.get(fl, [0] * len(arr))[j], arr[j]) for j in range(len(arr))]
        json.dump({"hazard": "fire", "scenario_id": s.scenario_id, "label": lab,
                   "fire_floor": s.fire_floor, "times_s": times, "per_floor": per_floor},
                  (OUT / f"{s.scenario_id}.json").open("w"))
        peak = max(max(v) for v in per_floor.values())
        print(f"  {s.scenario_id} ({lab}): peak {peak:.0f}C", flush=True)


# ---------------- FLOOD: 5 scenarios ----------------
FLOOD_CFG = [  # (return_period, flood_type, building_class, ffe, river_stage, label)
    (10,  "pluvial",  "ground",        0.2,  0.0, "10yr urban ponding"),
    (30,  "pluvial",  "semi_basement", -1.2, 0.0, "30yr basement flooding"),
    (50,  "riverine", "ground",        0.1,  3.5, "50yr river flood"),
    (100, "pluvial",  "elevated",      0.8,  0.0, "100yr extreme rain"),
    (100, "riverine", "semi_basement", -1.5, 5.5, "100yr severe river flood"),
]


def run_flood():
    from real_flood_swmm import write_swmm_storage_deck, run_swmm_depth
    inp_dir = OUT / "flood" / "swmm_inputs"; inp_dir.mkdir(parents=True, exist_ok=True)
    for i, (rp, ft, bc, ffe, river, lab) in enumerate(FLOOD_CFG, 1):
        s = bfp.FloodScenario(
            scenario_id=f"myhome_flood_{i}", building_id="myhome", floors=FLOORS,
            floor_area_m2=AREA, floor_height_m=FLOOR_H, building_class=bc,
            first_floor_elevation_m=ffe, catchment_area_m2=50000.0, curve_number=88.0,
            imperviousness=0.75, ground_slope=0.008, drainage_capacity_mmhr=25.0,
            flood_type=ft, return_period_yr=float(rp), storm_duration_min=180.0,
            total_rainfall_mm=0.0, rain_pattern="q2", river_peak_stage_m=river,
            river_rise_time_min=60.0, debris_factor=0.5, flow_obstruction=0.2)
        # set rainfall from IDF
        a, b, c = bfp._IDF_COEFFS[bfp._nearest_return_period(rp)]
        s.total_rainfall_mm = a / (s.storm_duration_min + b) ** c * (s.storm_duration_min / 60.0)
        inp = inp_dir / f"{s.scenario_id}.inp"
        write_swmm_storage_deck(s, inp)
        times, depth = run_swmm_depth(inp)
        # time-varying water level = max(pluvial ponding(t), riverine stage(t))
        water = []
        tr = s.river_rise_time_min; tf = tr * 2.5
        for k, tmin in enumerate(times):
            pluv = depth[k] if k < len(depth) else 0.0
            rstage = 0.0
            if ft == "riverine" and river > 0:
                if tmin <= tr:
                    rstage = river * (tmin / max(tr, 1e-6))
                elif tmin <= tr + tf:
                    rstage = river * max(0.0, 1.0 - (tmin - tr) / tf)
            water.append(max(pluv, rstage))
        peak_depth = max(water) if water else 0.0
        # reach-scale approach velocity (Froude closure, v = Fr*sqrt(g*h)) feeds
        # the 2D shallow-water solver as the inflow; the solver then resolves the
        # real building-scale field (windward run-up + corner acceleration) that
        # the Froude closure alone cannot capture.
        import flood_swe2d as swe
        Fr = 0.7 if ft == "riverine" else 0.25
        approach_vel = [Fr * (9.81 * max(w, 0.0)) ** 0.5 for w in water]
        side = AREA ** 0.5                      # ~square footprint side (m)
        nb = swe.near_building_series(water, approach_vel, side, side,
                                      manning=0.03, riverine=(ft == "riverine"))
        velocity = nb["velocity"]               # 2D-resolved load velocity
        print(f"    2D field: runup x{nb['runup_factor']}, vel x{nb['vel_factor']}, "
              f"max v {nb['max_velocity_ms']:.2f} m/s", flush=True)
        per_floor = {}
        for f in range(1, FLOORS + 1):
            fb = ffe + (f - 1) * FLOOR_H
            per_floor[f] = [max(0.0, w - fb) for w in water]
        json.dump({"hazard": "flood", "scenario_id": s.scenario_id, "label": lab,
                   "building_class": bc, "times_min": times, "per_floor": per_floor,
                   "water_m": water, "velocity_ms": velocity,
                   "approach_velocity_ms": approach_vel, "peak_depth_m": peak_depth,
                   "hydraulic_model": "2D shallow-water (Saint-Venant), Rusanov FV",
                   "runup_factor_2d": nb["runup_factor"], "vel_factor_2d": nb["vel_factor"],
                   "max_velocity_ms_2d": nb["max_velocity_ms"],
                   "ffe": ffe, "flood_type": ft, "river_peak_stage_m": river,
                   "debris_factor": s.debris_factor, "flow_obstruction": s.flow_obstruction},
                  (OUT / f"{s.scenario_id}.json").open("w"))
        print(f"  {s.scenario_id} ({lab}): peak depth {peak_depth:.2f}m, peak vel {max(velocity):.2f}m/s", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fire", action="store_true"); ap.add_argument("--flood", action="store_true")
    a = ap.parse_args()
    if not (a.fire or a.flood):
        a.fire = a.flood = True
    if a.flood:
        print("=== FLOOD scenarios ==="); run_flood()
    if a.fire:
        print("=== FIRE scenarios ==="); run_fire()
    print("done -> datasets/myhome/")
