"""Real OpenSees-for-Fire thermomechanical analysis of fire-loaded buildings.

Fire analogue of ``flood_structural_opensees.py``.  Replaces the closed-form
fire damage proxy (failure_margin / deformation_index / cumulative_thermal_
damage) with an actual OpenSees thermo-mechanical FE analysis using the
OpenSees-for-Fire feature set that ships with pip ``openseespy``:

    - Concrete02Thermal + Steel01Thermal materials (temperature-dependent)
    - FiberThermal RC sections
    - dispBeamColumnThermal elements
    - eleLoad '-type' '-beamThermal' to impose member temperatures

For each scenario we:
    1. read the per-floor peak gas temperature from the fire time-series;
    2. build a 2D RC moment frame (member sizes from land-register inputs);
    3. apply gravity, then ramp the fire-floor member temperatures as thermal
       actions (restrained thermal expansion + material softening);
    4. extract peak interstorey drift, and treat loss of convergence under
       thermal load as structural failure (runaway / collapse);
    5. map drift + convergence + hot-floor temperature to a 3-class label.

The result is a structural damage label grounded in a real thermo-mechanical
FE response, directly comparable to the fire proxy labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import openseespy.opensees as ops

_G = 9.81
# Damage thresholds (interstorey drift ratio), consistent with the flood model.
_IDR_DAMAGE = 0.0033
_IDR_HIGH = 0.0150
_IDR_COLLAPSE = 0.0400      # collapse-level drift (HAZUS "Complete")
# Hot-floor gas temperature thresholds (deg C) used as a secondary driver.
_T_DAMAGE = 300.0
_T_HIGH = 600.0
_T_COLLAPSE = 1000.0        # post-flashover, steel ~0.1 capacity
# Fire-extent gate for GLOBAL (progressive) collapse. A single heated
# compartment causes LOCAL member failure, not whole-building collapse (the
# basis of compartmentation fire safety). Progressive collapse needs several
# storeys to lose capacity at once, so the "collapse" label requires
# >= _COLLAPSE_MIN_SEVERE_FLOORS storeys heated past _T_SEVERE.
_T_SEVERE = 500.0           # structural-capacity-loss onset (EC2/EC3 ~0.6 kc, ~0.78 ky)
_COLLAPSE_MIN_SEVERE_FLOORS = 2


# ---------------------------------------------------------------------------
# Read peak per-floor temperature from the fire time-series
# ---------------------------------------------------------------------------


def per_floor_peak_temperature(scenario_csv: Path) -> tuple[dict[int, float], dict]:
    rows = list(csv.DictReader(scenario_csv.open()))
    peak: dict[int, float] = {}
    for r in rows:
        f = int(r["floor_id"])
        peak[f] = max(peak.get(f, 0.0), float(r["temperature_c"]))
    geom = {
        "floors": int(rows[0]["floors"]),
        "floor_area_m2": float(rows[0]["floor_area_m2"]),
        "floor_height_m": float(rows[0]["floor_height_m"]),
        "fire_floor": int(rows[0]["fire_floor"]),
    }
    return peak, geom


# ---------------------------------------------------------------------------
# RC fiber-thermal section
# ---------------------------------------------------------------------------


def _rc_fiber_section(sec_tag: int, width: float, depth: float,
                      conc_tag: int, steel_tag: int, cover: float = 0.04,
                      n_bar_face: int = 3, bar_area: float = 4.9e-4) -> None:
    """Square/rect RC FiberThermal section: concrete patch + perimeter rebar."""
    ops.section("FiberThermal", sec_tag)
    y1, z1 = depth / 2.0, width / 2.0
    ops.patch("rect", conc_tag, 10, 10, -y1, -z1, y1, z1)
    yb = y1 - cover
    zb = z1 - cover
    # top and bottom rebar layers
    ops.layer("straight", steel_tag, n_bar_face, bar_area, -yb, -zb, -yb, zb)
    ops.layer("straight", steel_tag, n_bar_face, bar_area, yb, -zb, yb, zb)


# ---------------------------------------------------------------------------
# Build + thermomechanically analyze the frame
# ---------------------------------------------------------------------------


def analyze_fire_frame(peak_T: dict[int, float], geom: dict,
                       hot_threshold: float = 100.0) -> dict:
    floors = geom["floors"]
    area = geom["floor_area_m2"]
    story_h = geom["floor_height_m"]

    plan_side = math.sqrt(area)
    n_bays = max(2, int(round(plan_side / 6.0)))
    bay_w = plan_side / n_bays

    col_side = min(0.9, 0.35 + 0.04 * floors)
    beam_b, beam_h = 0.30, min(0.75, 0.40 + 0.03 * floors)

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)

    def nid(level, col):
        return level * 100 + col

    for level in range(floors + 1):
        for col in range(n_bays + 1):
            ops.node(nid(level, col), col * bay_w, level * story_h)
            if level == 0:
                ops.fix(nid(level, col), 1, 1, 1)

    # Materials (thermal).
    CONC, STEEL = 1, 2
    ops.uniaxialMaterial("Concrete02Thermal", CONC, -30e6, -0.002, -6e6, -0.01, 0.1, 3e6, 3e9)
    ops.uniaxialMaterial("Steel01Thermal", STEEL, 400e6, 2e11, 0.01)

    COL_SEC, BEAM_SEC = 11, 12
    _rc_fiber_section(COL_SEC, col_side, col_side, CONC, STEEL)
    _rc_fiber_section(BEAM_SEC, beam_b, beam_h, CONC, STEEL)

    ops.geomTransf("PDelta", 1)
    ops.beamIntegration("Lobatto", 101, COL_SEC, 5)
    ops.beamIntegration("Lobatto", 102, BEAM_SEC, 5)

    col_eles, beam_eles = [], []   # (eleTag, level) for thermal targeting
    etag = 1
    # Columns: element spans level-1 -> level, "belongs" to the storey = level.
    for level in range(floors):
        for col in range(n_bays + 1):
            ops.element("dispBeamColumnThermal", etag, nid(level, col), nid(level + 1, col), 1, 101)
            col_eles.append((etag, level + 1))
            etag += 1
    # Beams at each floor level.
    for level in range(1, floors + 1):
        for col in range(n_bays):
            ops.element("dispBeamColumnThermal", etag, nid(level, col), nid(level, col + 1), 1, 102)
            beam_eles.append((etag, level))
            etag += 1

    # --- Gravity loads (dead + partial live) on beams as nodal masses/loads ---
    # ~8 kPa per floor over tributary area -> point loads at floor nodes.
    trib = area / max(1, n_bays)  # per bay tributary
    floor_load_N = 8.0e3 * area / (n_bays + 1)  # per node per floor
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for level in range(1, floors + 1):
        for col in range(n_bays + 1):
            ops.load(nid(level, col), 0.0, -floor_load_N, 0.0)

    # Gravity analysis.
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0)
    ops.test("NormDispIncr", 1e-6, 30, 0)
    ops.algorithm("Newton")
    ops.analysis("Static")
    severe_hot_floors = sum(1 for T in peak_T.values() if T >= _T_SEVERE)
    if ops.analyze(1) != 0:
        ops.wipe()
        return {"max_idr": 0.0, "thermal_converged": False, "gravity_failed": True,
                "hot_floors": 0, "severe_hot_floors": severe_hot_floors, "max_hot_T": 0.0}

    ops.loadConst("-time", 0.0)

    # --- Thermal loads on hot floors (members of floors above hot_threshold) ---
    hot_levels = [f for f, T in peak_T.items() if T >= hot_threshold]
    max_hot_T = max(peak_T.values()) if peak_T else 0.0
    if not hot_levels:
        ops.wipe()
        return {"max_idr": 0.0, "thermal_converged": True, "gravity_failed": False,
                "hot_floors": 0, "severe_hot_floors": severe_hot_floors, "max_hot_T": max_hot_T}

    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    # Columns of a hot storey and beams at the hot floor get the gas temperature.
    half_c = col_side / 2.0
    half_b = beam_h / 2.0
    for etag, lvl in col_eles:
        T = peak_T.get(lvl, 0.0)
        if T >= hot_threshold:
            ops.eleLoad("-ele", etag, "-type", "-beamThermal", T, -half_c, T, half_c)
    for etag, lvl in beam_eles:
        T = peak_T.get(lvl, 0.0)
        if T >= hot_threshold:
            ops.eleLoad("-ele", etag, "-type", "-beamThermal", T, -half_b, T, half_b)

    # Ramp the thermal action in increments; non-convergence => failure/collapse.
    n_inc = 10
    ops.integrator("LoadControl", 1.0 / n_inc)
    ops.test("NormDispIncr", 1e-4, 50, 0)
    ops.algorithm("Newton")
    thermal_converged = True
    for _ in range(n_inc):
        ok = ops.analyze(1)
        if ok != 0:
            # try a couple of more robust algorithms before declaring failure
            ops.algorithm("ModifiedNewton")
            ok = ops.analyze(1)
        if ok != 0:
            ops.algorithm("NewtonLineSearch")
            ok = ops.analyze(1)
            ops.algorithm("Newton")
        if ok != 0:
            thermal_converged = False
            break

    # Peak interstorey drift along the leftmost column line.
    max_idr = 0.0
    for level in range(1, floors + 1):
        try:
            d_top = ops.nodeDisp(nid(level, 0), 1)
            d_bot = ops.nodeDisp(nid(level - 1, 0), 1)
            idr = abs(d_top - d_bot) / story_h
            max_idr = max(max_idr, idr)
        except Exception:
            break

    # Column axial demand-capacity ratio under fire (local crushing/buckling):
    # heated columns lose strength (EC2 concrete kc(T) + EC3 steel ky(T)) while
    # carrying gravity + restrained-expansion axial force.  This is the dominant
    # column failure mode in fire.
    Ac = col_side ** 2
    As = 2 * 3 * 4.9e-4            # 2 layers x 3 bars (matches _rc_fiber_section)
    Pn0 = 0.85 * 30e6 * Ac + 400e6 * As       # ambient squash load (N)
    max_col_axial_dcr = 0.0
    for etag, lvl in col_eles:
        T = peak_T.get(lvl, 20.0)
        try:
            # eleForce is in GLOBAL coords; for a vertical column axial = Fy (dof 2)
            N = abs(ops.eleForce(etag, 2))
        except Exception:
            continue
        PnT = 0.85 * _kc_concrete(T) * 30e6 * Ac + _ky_steel(T) * 400e6 * As
        max_col_axial_dcr = max(max_col_axial_dcr, N / max(PnT, 1e-6))

    ops.wipe()
    return {
        "max_idr": max_idr,
        "max_col_axial_dcr": max_col_axial_dcr,
        "thermal_converged": thermal_converged,
        "gravity_failed": False,
        "hot_floors": len(hot_levels),
        "severe_hot_floors": severe_hot_floors,
        "max_hot_T": max_hot_T,
        "n_bays": n_bays,
        "col_side_m": round(col_side, 3),
    }


def _kc_concrete(T: float) -> float:
    """EC2 concrete compressive strength reduction factor kc(T)."""
    pts = [(20, 1.0), (100, 1.0), (300, 0.85), (500, 0.60), (700, 0.30), (900, 0.08), (1100, 0.0)]
    return _interp(T, pts)


def _ky_steel(T: float) -> float:
    """EC3 steel yield strength reduction factor ky(T)."""
    pts = [(20, 1.0), (400, 1.0), (500, 0.78), (600, 0.47), (700, 0.23), (800, 0.11), (1000, 0.03)]
    return _interp(T, pts)


def _interp(x: float, pts) -> float:
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def damage_state(fe: dict) -> tuple[str, int]:
    """Map thermomechanical response to a 4-class label (incl. collapse).

    normal(0) / damage(1) / high_risk(2) / collapse(3).

    GLOBAL (progressive) collapse requires fire EXTENT: a single heated
    compartment causes LOCAL member failure (high_risk), not whole-building
    collapse -- the basis of compartmentation fire safety, and our model
    applies gas temperature directly to sections (no concrete-cover heat-
    transfer lag) so a single floor's column DCR over-predicts.  Collapse is
    therefore reserved for either (a) >= _COLLAPSE_MIN_SEVERE_FLOORS storeys
    heated past _T_SEVERE losing capacity at once (travelling / multi-floor
    fire), or (b) a fully post-flashover compartment (>= _T_COLLAPSE) that
    crushes columns (DCR >= 1.3) -- a genuine local-to-global initiator.
    """
    dcr = fe.get("max_col_axial_dcr", 0.0)
    severe_floors = fe.get("severe_hot_floors", 0)
    # FE catastrophic-failure signals (local or global).
    fe_collapse = (fe.get("gravity_failed") or not fe["thermal_converged"]
                   or fe["max_idr"] >= _IDR_COLLAPSE or dcr >= 1.3)
    post_flashover = fe["max_hot_T"] >= _T_COLLAPSE
    # --- COLLAPSE (3): needs extent OR post-flashover column crush ---
    if (fe_collapse and severe_floors >= _COLLAPSE_MIN_SEVERE_FLOORS) \
            or (post_flashover and dcr >= 1.3):
        return "collapse", 3
    # --- HIGH RISK (2): severe local failure, structure stands via redistribution ---
    if (fe_collapse or post_flashover or fe["max_idr"] >= _IDR_HIGH
            or fe["max_hot_T"] >= _T_HIGH or dcr >= 1.0):
        return "high_risk", 2
    if fe["max_idr"] >= _IDR_DAMAGE or fe["max_hot_T"] >= _T_DAMAGE or dcr >= 0.8:
        return "damage", 1
    return "normal", 0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Real OpenSees-thermal analysis of fire-loaded buildings")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("fire_structural_results"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenario_csvs = sorted((args.dataset_dir / "scenario_csv").glob("scenario_*.csv"))
    if args.limit:
        scenario_csvs = scenario_csvs[: args.limit]

    results = []
    failures = 0
    for csv_path in scenario_csvs:
        sid = csv_path.stem
        peak_T, geom = per_floor_peak_temperature(csv_path)
        try:
            fe = analyze_fire_frame(peak_T, geom)
        except Exception as exc:
            failures += 1
            results.append({"scenario_id": sid, "error": str(exc)[:160]})
            continue
        level, label = damage_state(fe)
        results.append({
            "scenario_id": sid,
            "fire_floor": geom["fire_floor"],
            "floors": geom["floors"],
            "max_hot_floor_temp_c": round(fe["max_hot_T"], 2),
            "hot_floors": fe["hot_floors"],
            "max_interstory_drift_ratio": round(fe["max_idr"], 6),
            "max_col_axial_dcr": round(fe.get("max_col_axial_dcr", 0.0), 4),
            "thermal_converged": fe["thermal_converged"],
            "structural_risk_level": level,
            "structural_risk_label": label,
        })

    ok = [r for r in results if "error" not in r]
    from collections import Counter
    dist = Counter(r["structural_risk_level"] for r in ok)
    nonconv = sum(1 for r in ok if not r["thermal_converged"])
    report = {
        "summary": {
            "n_scenarios": len(ok),
            "analysis_failures": failures,
            "thermal_nonconverged_collapse": nonconv,
            "label_distribution": dict(dist),
        },
        "scenarios": results,
    }
    (args.output_dir / "fire_structural_results.json").write_text(json.dumps(report, indent=2))
    print("=== OpenSees-thermal fire structural summary ===")
    print(f"  analyzed: {len(ok)}  failures: {failures}  thermal-collapse(nonconv): {nonconv}")
    print(f"  structural label distribution: {dict(dist)}")
    print(f"  report: {args.output_dir / 'fire_structural_results.json'}")


if __name__ == "__main__":
    main()
