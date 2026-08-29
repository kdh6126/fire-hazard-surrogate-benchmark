"""Real OpenSees structural analysis of flood-loaded buildings.

This replaces the reduced-order damage *proxy* in the flood pipeline with an
actual finite-element structural analysis.  For each scenario we:

    1. read the per-floor peak flood lateral force (hydrostatic + hydrodynamic
       + debris) and peak buoyancy uplift from the pipeline time-series;
    2. build a 2D reinforced-concrete moment frame whose member sizes scale
       with floor count and footprint (land-register-level inputs only);
    3. apply the flood lateral forces at the inundated storeys and run a static
       OpenSees analysis;
    4. extract the peak interstorey drift ratio (IDR) and check flotation
       (buoyancy uplift vs building self-weight);
    5. map IDR + flotation to a HAZUS-style damage state.

The result is a structural damage label grounded in a real FE response rather
than a closed-form proxy.  Mirrors the role of OpenSees-for-Fire on the fire
side of the project.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import openseespy.opensees as ops

# Reinforced concrete material / section constants.
_FC_MPA = 24.0        # MPa, concrete compressive strength (for shear capacity)
_E_CONC = 27.0e9      # Pa, Young's modulus (C24-ish)
_RHO_RC = 2400.0      # kg/m^3
_G = 9.81

# HAZUS-style interstorey drift thresholds for low/mid-rise RC moment frames.
# (drift ratio at onset of each damage state)
_IDR_SLIGHT = 0.0033
_IDR_MODERATE = 0.0066
_IDR_EXTENSIVE = 0.0150
_IDR_COMPLETE = 0.0400


# ---------------------------------------------------------------------------
# Read peak flood demands from the pipeline time-series
# ---------------------------------------------------------------------------


def per_floor_peak_demands(scenario_csv: Path) -> dict[int, dict[str, float]]:
    """Return {floor_id: {peak_lateral_kn, peak_buoyancy_kn, peak_inund_m}}."""
    rows = list(csv.DictReader(scenario_csv.open()))
    out: dict[int, dict[str, float]] = {}
    for r in rows:
        f = int(r["floor_id"])
        d = out.setdefault(f, {"peak_lateral_kn": 0.0, "peak_buoyancy_kn": 0.0, "peak_inund_m": 0.0})
        d["peak_lateral_kn"] = max(d["peak_lateral_kn"], float(r["total_lateral_kn"]))
        d["peak_buoyancy_kn"] = max(d["peak_buoyancy_kn"], float(r["buoyancy_kn"]))
        d["peak_inund_m"] = max(d["peak_inund_m"], float(r["inundation_depth_m"]))
    return out


# ---------------------------------------------------------------------------
# Build + analyze a 2D RC moment frame under flood lateral loads
# ---------------------------------------------------------------------------


def analyze_frame(scenario: dict, demands: dict[int, dict[str, float]]) -> dict[str, object]:
    """Build and statically analyze the frame; return drift + damage metrics."""
    floors = int(scenario["floors"])
    floor_area = float(scenario["floor_area_m2"])
    story_h = float(scenario["floor_height_m"])

    # Plan: square-ish footprint, ~6 m bays.
    plan_side = math.sqrt(floor_area)
    n_bays = max(2, int(round(plan_side / 6.0)))
    bay_w = plan_side / n_bays
    # Number of parallel frames sharing the lateral load in the analysis plane.
    n_frames = n_bays + 1

    # Member sizing grows with building height (taller -> bigger columns).
    col_side = min(0.9, 0.35 + 0.04 * floors)        # m, square column
    beam_b, beam_h = 0.30, min(0.75, 0.40 + 0.03 * floors)

    A_col = col_side ** 2
    I_col = col_side ** 4 / 12.0
    A_beam = beam_b * beam_h
    I_beam = beam_b * beam_h ** 3 / 12.0

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)

    # Node grid: columns x (floors+1) levels.  Node id = level*100 + col.
    def nid(level: int, col: int) -> int:
        return level * 100 + col

    for level in range(floors + 1):
        y = level * story_h
        for col in range(n_bays + 1):
            x = col * bay_w
            ops.node(nid(level, col), x, y)
            if level == 0:
                ops.fix(nid(level, col), 1, 1, 1)  # fixed base

    ops.geomTransf("Linear", 1)
    etag = 1
    # Columns (track element tags by the storey they belong to, for shear DCR)
    col_eles_by_story: dict[int, list[int]] = {}
    for level in range(floors):
        for col in range(n_bays + 1):
            ops.element("elasticBeamColumn", etag, nid(level, col), nid(level + 1, col),
                        A_col, _E_CONC, I_col, 1)
            col_eles_by_story.setdefault(level + 1, []).append(etag)
            etag += 1
    # Beams (connect adjacent columns at each floor level)
    for level in range(1, floors + 1):
        for col in range(n_bays):
            ops.element("elasticBeamColumn", etag, nid(level, col), nid(level, col + 1),
                        A_beam, _E_CONC, I_beam, 1)
            etag += 1

    # Lateral flood loads: apply each storey's flood force at that floor level,
    # divided by the number of parallel frames (one analysis plane), spread over
    # the level's nodes.  Flood forces act on the inundated lower storeys only.
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    total_applied_kn = 0.0
    for f in range(1, floors + 1):
        lat_kn = demands.get(f, {}).get("peak_lateral_kn", 0.0)
        if lat_kn <= 0.0:
            continue
        total_applied_kn += lat_kn
        force_per_frame_N = lat_kn * 1000.0 / n_frames
        nodes_at_level = n_bays + 1
        fx = force_per_frame_N / nodes_at_level
        for col in range(n_bays + 1):
            ops.load(nid(f, col), fx, 0.0, 0.0)

    if total_applied_kn <= 0.0:
        ops.wipe()
        return {"max_idr": 0.0, "applied_lateral_kn": 0.0, "max_col_shear_dcr": 0.0,
                "converged": True}

    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Linear")
    ops.analysis("Static")
    ok = ops.analyze(1)
    converged = (ok == 0)

    # Peak interstorey drift ratio across levels (use leftmost column line).
    max_idr = 0.0
    drift_profile = []
    for level in range(1, floors + 1):
        d_top = ops.nodeDisp(nid(level, 0), 1)
        d_bot = ops.nodeDisp(nid(level - 1, 0), 1)
        idr = abs(d_top - d_bot) / story_h
        drift_profile.append(round(idr, 6))
        max_idr = max(max_idr, idr)

    # Column shear demand-capacity ratio (local failure mode for flood: lateral
    # water load concentrates as base shear in the lowest, inundated storeys).
    # RC shear capacity Vn = (Vc + Vs); Vc = 0.17*sqrt(fc')*b*d  (ACI 318, SI).
    d_eff = 0.9 * col_side
    Vc = 0.17 * math.sqrt(_FC_MPA) * (col_side * 1e3) * (d_eff * 1e3)  # N
    Vn = 1.5 * Vc  # include modest transverse reinforcement contribution
    max_col_shear_dcr = 0.0
    for level, etags in col_eles_by_story.items():
        for et in etags:
            try:
                # eleForce is in GLOBAL coords; for a vertical column the
                # horizontal shear is Fx (dof 1)
                V = abs(ops.eleForce(et, 1))
            except Exception:
                continue
            max_col_shear_dcr = max(max_col_shear_dcr, V / max(Vn, 1e-6))

    ops.wipe()
    return {
        "max_idr": max_idr,
        "applied_lateral_kn": total_applied_kn,
        "max_col_shear_dcr": max_col_shear_dcr,
        "n_bays": n_bays,
        "col_side_m": round(col_side, 3),
        "drift_profile": drift_profile,
        "converged": converged,
    }


def building_self_weight_kn(scenario: dict) -> float:
    """Approximate seismic-style building weight (dead + partial live), kN."""
    floors = int(scenario["floors"])
    area = float(scenario["floor_area_m2"])
    # ~8 kPa per floor (RC slab + finishes + partial live).
    return floors * area * 8.0


def damage_state(max_idr: float, buoyancy_kn: float, self_weight_kn: float,
                 col_shear_dcr: float = 0.0) -> tuple[str, int]:
    """Map drift + flotation + column shear DCR to a 3-class label.

    Failure modes: (i) flotation (buoyancy vs weight), (ii) global drift,
    (iii) local column shear failure (DCR>=1) — the dominant structural
    failure mode when deep fast water loads the lowest storey.
    """
    flotation_ratio = buoyancy_kn / max(self_weight_kn, 1e-6)
    # --- COLLAPSE (3): floats away / overturns / collapse drift / shear failure ---
    if flotation_ratio >= 1.0 or max_idr >= _IDR_COMPLETE or col_shear_dcr >= 1.5:
        return "collapse", 3
    if flotation_ratio >= 0.9 or max_idr >= _IDR_EXTENSIVE or col_shear_dcr >= 1.0:
        return "high_risk", 2
    if flotation_ratio >= 0.5 or max_idr >= _IDR_SLIGHT or col_shear_dcr >= 0.7:
        return "damage", 1
    return "normal", 0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Real OpenSees structural analysis of flood-loaded buildings")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("flood_structural_results"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = {s["scenario_id"]: s for s in json.load((args.dataset_dir / "scenarios.json").open())}
    sids = sorted(scenarios)
    if args.limit:
        sids = sids[: args.limit]

    results = []
    failures = 0
    for sid in sids:
        sc = scenarios[sid]
        demands = per_floor_peak_demands(args.dataset_dir / "scenario_csv" / f"{sid}.csv")
        try:
            fe = analyze_frame(sc, demands)
        except Exception as exc:
            failures += 1
            results.append({"scenario_id": sid, "error": str(exc)})
            continue
        peak_buoy = max((d["peak_buoyancy_kn"] for d in demands.values()), default=0.0)
        W = building_self_weight_kn(sc)
        shear_dcr = fe.get("max_col_shear_dcr", 0.0)
        level, label = damage_state(fe["max_idr"], peak_buoy, W, shear_dcr)
        results.append({
            "scenario_id": sid,
            "building_class": sc.get("building_class", ""),
            "flood_type": sc["flood_type"],
            "applied_lateral_kn": round(fe["applied_lateral_kn"], 3),
            "peak_buoyancy_kn": round(peak_buoy, 3),
            "self_weight_kn": round(W, 1),
            "flotation_ratio": round(peak_buoy / max(W, 1e-6), 4),
            "max_interstory_drift_ratio": round(fe["max_idr"], 6),
            "max_col_shear_dcr": round(shear_dcr, 4),
            "converged": fe["converged"],
            "structural_risk_level": level,
            "structural_risk_label": label,
        })

    ok = [r for r in results if "error" not in r]
    from collections import Counter
    dist = Counter(r["structural_risk_level"] for r in ok)
    nonconv = sum(1 for r in ok if not r["converged"])
    report = {
        "summary": {
            "n_scenarios": len(ok),
            "analysis_failures": failures,
            "nonconverged": nonconv,
            "label_distribution": dict(dist),
        },
        "scenarios": results,
    }
    (args.output_dir / "flood_structural_results.json").write_text(json.dumps(report, indent=2))
    print("=== OpenSees structural analysis summary ===")
    print(f"  scenarios analyzed: {len(ok)}  failures: {failures}  nonconverged: {nonconv}")
    print(f"  structural label distribution: {dict(dist)}")
    print(f"  report: {args.output_dir / 'flood_structural_results.json'}")


if __name__ == "__main__":
    main()
