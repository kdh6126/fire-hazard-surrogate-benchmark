"""Couple REAL CFAST compartment temperatures -> OpenSees-thermal structure -> GT.

Reads the per-compartment Upper-Layer-Temperature time series produced by
real_fire_cfast.py and drives the OpenSees-thermal frame analysis
(fire_structural_opensees.analyze_fire_frame) to produce the ground-truth
structural damage label for each scenario.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import fire_structural_opensees as fs   # analyze_fire_frame, damage_state


def per_floor_peak_from_cfast(ts: dict) -> dict[int, float]:
    """{floor: peak upper-layer temp over its compartments} from CFAST JSON."""
    peak: dict[int, float] = {}
    for comp_name, series in ts["compartments"].items():
        # comp names are 'R{floor}_{c}'
        if not comp_name.startswith("R") or "_" not in comp_name:
            continue
        try:
            floor = int(comp_name[1:].split("_")[0])
        except ValueError:
            continue
        p = max(series.get("ult", [0.0]))
        peak[floor] = max(peak.get(floor, 0.0), p)
    return peak


def main():
    ap = argparse.ArgumentParser(description="CFAST temps -> OpenSees -> fire GT labels")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--fire-room-calibration", type=float, default=1.0,
                    help="multiply the fire-room (fire-floor peak) temp to match FDS "
                         "(validated factor ~2.23; CFAST underestimates the fire room)")
    args = ap.parse_args()
    out_dir = args.output_dir or (args.dataset_dir / "structural")
    out_dir.mkdir(parents=True, exist_ok=True)

    scen = {s["scenario_id"]: s for s in json.load((args.dataset_dir / "scenarios.json").open())}
    ts_dir = args.dataset_dir / "compartment_timeseries"

    results = []
    failures = 0
    for ts_path in sorted(ts_dir.glob("fire_*.json")):
        sid = ts_path.stem
        s = scen.get(sid)
        if s is None:
            continue
        ts = json.load(ts_path.open())
        peak_T = per_floor_peak_from_cfast(ts)
        # FDS-validated calibration: CFAST underestimates the fire-room peak ~2.2x
        ff = s["fire_floor"]
        if args.fire_room_calibration != 1.0 and ff in peak_T:
            amb = 20.0
            peak_T[ff] = min(1200.0, amb + (peak_T[ff] - amb) * args.fire_room_calibration)
        geom = {"floors": s["floors"], "floor_area_m2": s["floor_area_m2"],
                "floor_height_m": s["floor_height_m"], "fire_floor": s["fire_floor"]}
        try:
            fe = fs.analyze_fire_frame(peak_T, geom)
        except Exception as exc:
            failures += 1
            results.append({"scenario_id": sid, "error": str(exc)[:140]})
            continue
        level, label = fs.damage_state(fe)
        results.append({
            "scenario_id": sid,
            "hazard": "fire",
            "engine": "CFAST",
            "fire_floor": s["fire_floor"],
            "floors": s["floors"],
            "max_hot_floor_temp_c": round(fe["max_hot_T"], 2),
            "hot_floors": fe["hot_floors"],
            "max_interstory_drift_ratio": round(fe["max_idr"], 6),
            "max_col_axial_dcr": round(fe.get("max_col_axial_dcr", 0.0), 4),
            "thermal_converged": fe["thermal_converged"],
            "gt_risk_level": level,
            "gt_risk_label": label,
            "label_source": "cfast_to_opensees_thermal",
        })

    ok = [r for r in results if "error" not in r]
    dist = Counter(r["gt_risk_level"] for r in ok)
    report = {"summary": {"n": len(ok), "failures": failures, "distribution": dict(dist),
                          "engine": "CFAST -> OpenSees-thermal"},
              "scenarios": results}
    (out_dir / "fire_gt_labels.json").write_text(json.dumps(report, indent=2))
    print(f"CFAST->OpenSees fire GT: {len(ok)} scenarios, failures={failures}")
    print(f"  GT distribution: {dict(dist)}")
    print(f"  -> {out_dir/'fire_gt_labels.json'}")


if __name__ == "__main__":
    main()
