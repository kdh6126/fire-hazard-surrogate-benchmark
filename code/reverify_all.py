"""Consolidated re-verification of the fire + flood GT datasets and FE labels."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def load_csv(p: Path):
    return list(csv.DictReader(p.open()))


def check(label, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    return cond


def verify_flood(d: Path):
    print(f"\n=== FLOOD: {d} ===")
    rows = load_csv(d / "building_flood_timeseries.csv")
    num = ["inundation_depth_m", "flow_velocity_ms", "total_lateral_kn", "failure_margin",
           "water_surface_m", "cum_runoff_mm", "cum_rainfall_mm", "buoyancy_kn"]
    bad = sum(1 for r in rows for c in num if not math.isfinite(float(r[c])))
    check(f"no NaN/Inf ({len(rows)} rows)", bad == 0)
    check("inundation_depth >= 0", all(float(r["inundation_depth_m"]) >= 0 for r in rows))
    check("inundation_ratio in [0,1]", all(0 <= float(r["inundation_ratio"]) <= 1.0001 for r in rows))
    check("cum_runoff <= cum_rainfall", all(float(r["cum_runoff_mm"]) <= float(r["cum_rainfall_mm"]) + 1e-6 for r in rows))
    # inund>water only for semi_basement (negative FFE)
    viol = [r for r in rows if float(r["inundation_depth_m"]) > float(r["water_surface_m"]) + 1e-6 and r["building_class"] != "semi_basement"]
    check("inund>water only for semi_basement", len(viol) == 0)
    # GT labels present and consistent count
    gt = json.load((d / "gt_labels.json").open())
    sids_csv = {r["scenario_id"] for r in rows}
    sids_gt = {g["scenario_id"] for g in gt}
    check(f"GT covers all scenarios ({len(sids_gt)})", sids_csv == sids_gt)
    check("GT labels in {0,1,2}", all(g["gt_risk_label"] in (0, 1, 2) for g in gt))
    print(f"  GT dist: {dict(Counter(g['gt_risk_level'] for g in gt))}")


def verify_fire(d: Path, gt_dir: Path):
    print(f"\n=== FIRE: {d} (GT in {gt_dir}) ===")
    # check raw temps monotonic-ish and finite per scenario
    files = sorted((d / "scenario_csv").glob("scenario_*.csv"))
    bad = 0
    lower_le_total = True
    for f in files[:50]:
        rs = load_csv(f)
        for r in rs:
            if not math.isfinite(float(r["temperature_c"])):
                bad += 1
            # two-zone: upper >= lower (physical)
            if float(r["upper_layer_c"]) < float(r["lower_layer_c"]) - 1e-6:
                lower_le_total = False
    check("temperatures finite (first 50)", bad == 0)
    check("upper_layer >= lower_layer (first 50)", lower_le_total)
    gt = json.load((gt_dir / "gt_labels.json").open())
    check(f"GT covers {len(gt)} scenarios", len(gt) == len(files))
    check("GT labels in {0,1,2}", all(g["gt_risk_label"] in (0, 1, 2) for g in gt))
    # FE physical consistency: hotter -> higher label tendency
    hot = [g for g in gt if "max_hot_floor_temp_c" in g]
    if hot:
        norm_T = sum(g["max_hot_floor_temp_c"] for g in hot if g["gt_risk_level"] == "normal") / max(1, sum(1 for g in hot if g["gt_risk_level"] == "normal"))
        high_T = sum(g["max_hot_floor_temp_c"] for g in hot if g["gt_risk_level"] == "high_risk") / max(1, sum(1 for g in hot if g["gt_risk_level"] == "high_risk"))
        check(f"mean T(normal)={norm_T:.0f} < mean T(high_risk)={high_T:.0f}", norm_T < high_T)
    print(f"  GT dist: {dict(Counter(g['gt_risk_level'] for g in gt))}")


if __name__ == "__main__":
    verify_flood(Path("building_flood_200"))
    verify_fire(Path("building_fire_200_v4"), Path("building_fire_200_v4"))
    print("\nRe-verification complete.")
