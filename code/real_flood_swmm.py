"""REAL flood training data via EPA-SWMM (pyswmm) -> OpenSees -> GT.

Builds a SWMM model where rainfall on a catchment drains into a STORAGE node
representing the flood-prone area at the building; the storage depth IS the
real inundation depth at the building (SWMM dynamic-wave routing + SCS-CN
infiltration + undersized outlet -> ponding).  That real depth + flow drive the
ASCE 7 hydro loads on the OpenSees frame to produce the structural damage GT.

Pipeline:  scenario -> SWMM .inp -> pyswmm run -> storage depth(t) (= inundation)
           -> ASCE 7 loads per floor -> OpenSees RC frame -> GT damage label
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from pyswmm import Simulation, Nodes

import building_flood_pipeline as bfp          # FloodScenario, hyetograph, flood_loads
import flood_structural_opensees as fst        # analyze_frame, damage_state, building_self_weight_kn


def write_swmm_storage_deck(s: bfp.FloodScenario, path: Path) -> None:
    """SWMM deck: subcatchment -> storage node (building) -> undersized outfall."""
    area_ha = s.catchment_area_m2 / 10_000.0
    width_m = math.sqrt(s.catchment_area_m2)
    slope_pct = max(s.ground_slope, 1e-3) * 100.0
    imperv_pct = s.imperviousness * 100.0
    # flood-prone storage footprint: the low ground that actually ponds water.
    # Scaled to the catchment so that depth (= runoff volume / pond area) stays
    # in a realistic range and varies with storm severity.
    pond_area = s.floor_area_m2 + 0.25 * s.catchment_area_m2
    # outlet conduit sized to the drainage capacity (smaller -> more ponding)
    outlet_d = max(0.45, math.sqrt(s.drainage_capacity_mmhr / 25.0))
    gage_dt = 5.0
    hyeto = bfp.hyetograph(s, gage_dt)
    ts = []
    for k, inten in enumerate(hyeto):
        tmin = k * gage_dt
        ts.append(f"STORM  {int(tmin//60)}:{int(tmin%60):02d}  {inten:.3f}")
    ts.append(f"STORM  {int(len(hyeto)*gage_dt//60)}:{int(len(hyeto)*gage_dt%60):02d}  0.0")
    end_h = int(min(23, max(6, s.storm_duration_min / 60.0 * 3)))

    deck = f"""[TITLE]
{s.scenario_id} real flood (storage ponding)

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         CURVE_NUMBER
FLOW_ROUTING         DYNWAVE
START_DATE           01/01/2024
START_TIME           00:00:00
END_DATE             01/01/2024
END_TIME             {end_h:02d}:00:00
REPORT_STEP          00:01:00
WET_STEP             00:01:00
DRY_STEP             00:05:00
ROUTING_STEP         0:00:15
ALLOW_PONDING        YES

[RAINGAGES]
RG1  INTENSITY  0:05  1.0  TIMESERIES STORM

[SUBCATCHMENTS]
S1  RG1  BLDG  {area_ha:.4f}  {imperv_pct:.1f}  {width_m:.1f}  {slope_pct:.3f}  0

[SUBAREAS]
S1  0.011  0.10  1.5  5.0  25  OUTLET

[INFILTRATION]
S1  {s.curve_number:.1f}  0.5  7

[STORAGE]
;;Name Elev MaxDepth Init Shape  Curve(A=const via FUNCTIONAL a b c)
BLDG  0  6.0  0  FUNCTIONAL  0  0  {pond_area:.1f}

[OUTFALLS]
OUT  -1.0  FREE

[CONDUITS]
C1  BLDG  OUT  50  0.013  0  0

[XSECTIONS]
C1  CIRCULAR  {outlet_d:.3f}  0  0  0  1

[TIMESERIES]
{chr(10).join(ts)}

[REPORT]
INPUT      NO
NODES BLDG
"""
    path.write_text(deck)


def run_swmm_depth(inp: Path):
    """Run SWMM, return (times_min[], depth_m[]) of the building storage node."""
    times, depth = [], []
    with Simulation(str(inp)) as sim:
        bldg = Nodes(sim)["BLDG"]
        t0 = None
        for _ in sim:
            now = sim.current_time
            if t0 is None:
                t0 = now
            times.append((now - t0).total_seconds() / 60.0)
            depth.append(bldg.depth)            # m, water depth in storage = inundation
    return times, depth


def floods_to_demands(s: bfp.FloodScenario, water_depth_m: float, velocity_ms: float):
    """Per-floor peak load demands from a water surface depth (ASCE 7 loads)."""
    demands = {}
    for f in range(1, s.floors + 1):
        floor_bottom = s.first_floor_elevation_m + (f - 1) * s.floor_height_m
        inund = max(0.0, water_depth_m - floor_bottom)
        loads = bfp.flood_loads(inund, velocity_ms, s)
        demands[f] = {"peak_lateral_kn": loads["total_lateral_kn"],
                      "peak_buoyancy_kn": loads["buoyancy_kn"],
                      "peak_inund_m": inund}
    return demands


def main():
    ap = argparse.ArgumentParser(description="REAL SWMM flood -> OpenSees -> GT")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20260610)
    ap.add_argument("--collapse", action="store_true", help="bias scenarios toward collapse")
    args = ap.parse_args()

    inp_dir = args.out_dir / "swmm_inputs"
    ts_dir = args.out_dir / "depth_timeseries"
    struct_dir = args.out_dir / "structural"
    for d in (inp_dir, ts_dir, struct_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg = bfp.FloodBuildingConfig()
    scenarios = bfp.make_scenarios(cfg, args.count, args.seed)
    if args.collapse:
        # extreme: deep fast riverine + few floors (low weight) + semi-basement
        # -> buoyancy uplift exceeds self-weight (building floats away = collapse)
        import random as _r
        _r.seed(args.seed + 1)
        for s in scenarios:
            s.flood_type = "riverine"
            s.river_peak_stage_m = _r.uniform(4.0, 7.0)
            s.river_rise_time_min = _r.uniform(20.0, 60.0)
            s.floors = _r.randint(2, 3)
            s.building_class = "semi_basement"
            s.first_floor_elevation_m = _r.uniform(-1.8, -1.0)
            s.return_period_yr = 100.0
            s.drainage_capacity_mmhr = _r.uniform(5.0, 12.0)
            s.debris_factor = _r.uniform(0.8, 1.4)
    import dataclasses
    (args.out_dir / "scenarios.json").write_text(
        json.dumps([dataclasses.asdict(s) for s in scenarios], indent=2))

    results = []
    failures = 0
    for s in scenarios:
        inp = inp_dir / f"{s.scenario_id}.inp"
        write_swmm_storage_deck(s, inp)
        try:
            times, depth = run_swmm_depth(inp)
        except Exception as exc:
            failures += 1
            results.append({"scenario_id": s.scenario_id, "error": str(exc)[:140]})
            continue
        peak_depth = max(depth) if depth else 0.0
        # add riverine stage if applicable (real pluvial from SWMM; river superimposed)
        if s.flood_type == "riverine" and s.river_peak_stage_m > 0:
            peak_depth = max(peak_depth, s.river_peak_stage_m)
        velocity = 0.7 * math.sqrt(9.81 * peak_depth) if s.flood_type == "riverine" else 0.25 * math.sqrt(9.81 * max(peak_depth, 0.01))
        json.dump({"scenario_id": s.scenario_id, "times_min": times, "depth_m": depth,
                   "peak_depth_m": peak_depth}, (ts_dir / f"{s.scenario_id}.json").open("w"))

        demands = floods_to_demands(s, peak_depth, velocity)
        scen_d = dataclasses.asdict(s)
        try:
            fe = fst.analyze_frame(scen_d, demands)
        except Exception as exc:
            failures += 1
            results.append({"scenario_id": s.scenario_id, "error": str(exc)[:140]})
            continue
        peak_buoy = max((d["peak_buoyancy_kn"] for d in demands.values()), default=0.0)
        W = fst.building_self_weight_kn(scen_d)
        shear_dcr = fe.get("max_col_shear_dcr", 0.0)
        level, label = fst.damage_state(fe["max_idr"], peak_buoy, W, shear_dcr)
        results.append({
            "scenario_id": s.scenario_id, "hazard": "flood", "engine": "SWMM",
            "building_class": s.building_class, "flood_type": s.flood_type,
            "peak_inundation_depth_m": round(peak_depth, 4),
            "max_interstory_drift_ratio": round(fe["max_idr"], 6),
            "max_col_shear_dcr": round(shear_dcr, 4),
            "flotation_ratio": round(peak_buoy / max(W, 1e-6), 4),
            "gt_risk_level": level, "gt_risk_label": label,
            "label_source": "swmm_to_opensees",
        })

    ok = [r for r in results if "error" not in r]
    dist = Counter(r["gt_risk_level"] for r in ok)
    report = {"summary": {"n": len(ok), "failures": failures, "distribution": dict(dist),
                          "engine": "SWMM -> OpenSees"}, "scenarios": results}
    (struct_dir / "flood_gt_labels.json").write_text(json.dumps(report, indent=2))
    print(f"SWMM->OpenSees flood GT: {len(ok)} scenarios, failures={failures}")
    print(f"  GT distribution: {dict(dist)}")
    print(f"  peak depths: {[round(r.get('peak_inundation_depth_m',0),2) for r in ok[:8]]}")
    print(f"  -> {struct_dir/'flood_gt_labels.json'}")


if __name__ == "__main__":
    main()
