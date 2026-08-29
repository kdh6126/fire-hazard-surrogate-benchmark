"""Add per-compartment (2-room) data + OpenSees structural damage labels to the
myhome scenarios, for the v2 (structural vulnerability) LAS visualization."""

from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import real_fire_cfast as rfc
import fire_structural_opensees as fs
import flood_structural_opensees as fst

ROOT = Path(__file__).resolve().parent.parent
MY = ROOT / "datasets" / "myhome"
CAL = 2.23   # FDS fire-room calibration


def steel_strength_ratio(T):
    T = np.asarray(T, float)
    return np.where(T <= 100, 1.0,
           np.where(T <= 400, 1.0 - 0.08 * (T - 100) / 300,
           np.where(T <= 600, 0.92 - 0.47 * (T - 400) / 200,
           np.where(T <= 800, 0.45 - 0.30 * (T - 600) / 200, 0.15))))


def _fire_floor_set(sid, fire_fl, floors=27):
    """Floors that are actively burning (get the FDS x2.23 calibration):
    single-compartment fire = the fire floor; travelling (spread) fire =
    every floor from the origin upward."""
    if "spread" in sid:
        return set(range(int(fire_fl), floors + 1))
    return {int(fire_fl)}


def do_fire():
    # handle BOTH single-compartment (fire_*) and travelling (spread_*) so the
    # extent-aware damage_state is applied consistently to all fire scenarios.
    for p in sorted(MY.glob("myhome_fire_*.json")) + sorted(MY.glob("myhome_spread_*.json")):
        sid = p.stem
        d = json.load(p.open())
        if d.get("hazard") != "fire" or "per_comp_temp" not in d:
            continue
        per_comp = {int(f): {int(c): v for c, v in cc.items()} for f, cc in d["per_comp_temp"].items()}
        fire_fl = int(d["fire_floor"])
        fire_floors = _fire_floor_set(sid, fire_fl)
        # FDS-calibrated per-compartment temperature -> steel strength ratio
        per_comp_strength = {}
        peakT = {}
        for fl, cc in per_comp.items():
            per_comp_strength[fl] = {}
            k = CAL if fl in fire_floors else 1.0
            for c, arr in cc.items():
                Tcal = [min(1200.0, 20 + (t - 20) * k) for t in arr]
                per_comp_strength[fl][c] = [round(float(x), 4) for x in steel_strength_ratio(Tcal)]
                peakT[fl] = max(peakT.get(fl, 0.0), max(Tcal))
        geom = {"floors": 27, "floor_area_m2": 206.0548, "floor_height_m": 2.9, "fire_floor": fire_fl}
        try:
            fe = fs.analyze_fire_frame(peakT, geom)
            level, lab = fs.damage_state(fe)
            severe = fe.get("severe_hot_floors", 0)
        except Exception:
            level, severe = "n/a", 0
        d["per_comp_strength"] = per_comp_strength
        d["gt_risk_level"] = level
        d["severe_hot_floors"] = severe
        json.dump(d, p.open("w"))
        mins = min(min(min(c) for c in fl.values()) for fl in per_comp_strength.values())
        print(f"{sid}: damage={level}, severe_floors(>=500C)={severe}, min steel strength={mins:.2f}")


def do_flood():
    import building_flood_pipeline as bfp
    for i in range(1, 6):
        sid = f"myhome_flood_{i}"
        p = MY / f"{sid}.json"
        if not p.exists():
            continue
        d = json.load(p.open())
        per = {int(k): v for k, v in d["per_floor"].items()}
        water = d.get("water_m", []); vel = d.get("velocity_ms", [])
        # reconstruct a FloodScenario for the ASCE-7 load formulas (depth+velocity)
        s = bfp.FloodScenario(scenario_id=sid, building_id="myhome", floors=27,
            floor_area_m2=206.0548, floor_height_m=2.9, building_class=d.get("building_class","ground"),
            first_floor_elevation_m=d.get("ffe",0.0), catchment_area_m2=50000.0, curve_number=88.0,
            imperviousness=0.75, ground_slope=0.008, drainage_capacity_mmhr=25.0,
            flood_type=d.get("flood_type","pluvial"), return_period_yr=100.0, storm_duration_min=180.0,
            total_rainfall_mm=0.0, rain_pattern="q2", river_peak_stage_m=d.get("river_peak_stage_m",0.0),
            river_rise_time_min=60.0, debris_factor=d.get("debris_factor",0.5),
            flow_obstruction=d.get("flow_obstruction",0.2))
        # per-floor PEAK demands incl. hydrodynamic (velocity) + buoyancy + debris
        demands = {}
        per_floor_stress = {}
        n = len(water)
        for f in range(1, 28):
            fb = d.get("ffe", 0.0) + (f - 1) * 2.9
            lat_series, buoy_peak, inund_peak = [], 0.0, 0.0
            for t in range(n):
                inund = max(0.0, water[t] - fb)
                ld = bfp.flood_loads(inund, vel[t] if t < len(vel) else 0.0, s)
                lat_series.append(ld["total_lateral_kn"])
                buoy_peak = max(buoy_peak, ld["buoyancy_kn"]); inund_peak = max(inund_peak, inund)
            demands[f] = {"peak_lateral_kn": max(lat_series), "peak_buoyancy_kn": buoy_peak,
                          "peak_inund_m": inund_peak}
            per_floor_stress[f] = lat_series   # raw lateral load (kN) over time
        # OpenSees frame analysis -> real damage
        scen_d = {"floors": 27, "floor_area_m2": 206.0548, "floor_height_m": 2.9,
                  "first_floor_elevation_m": d.get("ffe", 0.0)}
        try:
            fe = fst.analyze_frame(scen_d, demands)
            W = fst.building_self_weight_kn(scen_d)
            buoy = max((dm["peak_buoyancy_kn"] for dm in demands.values()), default=0.0)
            shear = fe.get("max_col_shear_dcr", 0.0)
            level, _ = fst.damage_state(fe["max_idr"], buoy, W, shear)
            flot = buoy / max(W, 1e-6)
        except Exception:
            level, flot, shear = "n/a", 0.0, 0.0
        # per-floor stress for viz = lateral load / floor shear capacity (0..1)
        col_side = min(0.9, 0.35 + 0.04 * 27); Vn = 1.5 * 0.17 * (24 ** 0.5) * (col_side*1e3) * (0.9*col_side*1e3) / 1e3
        ncol = (max(2, round((206.0548**0.5)/6.0)) + 1) * 2  # cols sharing per storey (2 frames)
        per_floor_vuln = {f: [round(min(1.0, (l / ncol) / max(Vn, 1e-6)), 4) for l in series]
                          for f, series in per_floor_stress.items()}
        d["per_floor_vuln"] = per_floor_vuln
        d["gt_risk_level"] = level
        d["flotation_ratio"] = round(flot, 3)
        d["max_col_shear_dcr"] = round(shear, 4)
        d["max_idr"] = round(fe.get("max_idr", 0.0), 6) if level != "n/a" else 0.0
        json.dump(d, p.open("w"))
        print(f"{sid}: depth={d['peak_depth_m']:.2f}m vel={max(vel) if vel else 0:.1f}m/s "
              f"shearDCR={shear:.3f} flot={flot:.2f} -> {level}")


if __name__ == "__main__":
    print("=== FIRE structural ==="); do_fire()
    print("=== FLOOD structural ==="); do_flood()
