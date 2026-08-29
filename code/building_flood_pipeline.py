"""Precipitation -> inundation -> building damage simulator.

This module mirrors ``building_fire_pipeline.py`` but for the rainfall/flood
hazard chain.  The design intentionally parallels the fire pipeline so that the
two hazards can feed a single building-damage dataset with a shared schema.

Hazard chain (one-way coupling, same philosophy as fire):

    [1] Rainfall design storm        (IDF curve -> alternating-block hyetograph)
            |
            v
    [2] Rainfall -> runoff           (SCS Curve Number method, as in HEC-HMS)
            |
            v
    [3] Runoff -> inundation depth   (lumped storage / ponding ODE + Manning
                                      normal-depth velocity; optional riverine
                                      stage hydrograph)
            |
            v
    [4] Inundation -> structural load (ASCE 7-22 / FEMA P-259 hydrostatic,
                                       hydrodynamic, buoyancy, debris impact)
            |
            v
    [5] Load -> damage proxy         (per-floor failure_margin / deformation /
                                      cumulative damage, same columns as fire)

Everything here is a physics-based reduced-order model in pure NumPy.  Real
SWMM / HEC-RAS input decks are emitted alongside the time-series so the reduced
model can be validated against the full external simulator, exactly like the
CFAST/FDS validation already done for fire.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Configuration / scenario data classes (parallel to fire BuildingConfig)
# ---------------------------------------------------------------------------


@dataclass
class FloodBuildingConfig:
    """Land-registry-level building description.

    These are the fields you can realistically read off a 토지대장/건축물대장
    (land/building register) without a full BIM model: floor count, footprint
    area, storey height, plus a handful of standard hydrologic defaults.
    """

    building_id: str = "bldg_demo"
    floors: int = 5
    floor_area_m2: float = 900.0
    floor_height_m: float = 3.2
    # Height of the finished first floor above the surrounding ground (FFE).
    first_floor_elevation_m: float = 0.45
    # Tributary catchment draining toward the site.
    catchment_area_m2: float = 50_000.0
    # SCS curve number (urban, mostly impervious ~ 85-92).
    curve_number: float = 88.0
    # Fraction of catchment that is impervious.
    imperviousness: float = 0.70
    # Mean ground slope of the catchment (m/m).
    ground_slope: float = 0.012
    # Storm-sewer / drainage removal capacity expressed as mm/hr it can shed.
    drainage_capacity_mmhr: float = 30.0


@dataclass
class FloodScenario:
    """One rainfall -> flood realization for one (possibly perturbed) building."""

    scenario_id: str
    building_id: str
    # --- building geometry (land-register level) ---
    floors: int
    floor_area_m2: float
    floor_height_m: float
    building_class: str      # "elevated" / "ground" / "semi_basement"
    first_floor_elevation_m: float
    # --- catchment / drainage ---
    catchment_area_m2: float
    curve_number: float
    imperviousness: float
    ground_slope: float
    drainage_capacity_mmhr: float
    # --- storm forcing ---
    flood_type: str          # "pluvial" (rain ponding) or "riverine" (river stage)
    return_period_yr: float
    storm_duration_min: float
    total_rainfall_mm: float
    rain_pattern: str        # Huff quartile: q1/q2/q3/q4 (peak early..late)
    # --- riverine component (0 for pure pluvial) ---
    river_peak_stage_m: float
    river_rise_time_min: float
    # --- damage modifiers ---
    debris_factor: float     # 0 (clean water) .. 1.5 (heavy debris load)
    flow_obstruction: float  # blockage of openings (affects velocity/force)


# Standard IDF coefficients i = a / (t_min + b)^c  (mm/hr), loosely tuned to
# Korean urban design rainfall.  Indexed by return period.
_IDF_COEFFS: dict[int, tuple[float, float, float]] = {
    2: (1800.0, 12.0, 0.78),
    5: (2300.0, 12.0, 0.76),
    10: (2750.0, 11.0, 0.74),
    30: (3400.0, 11.0, 0.72),
    50: (3850.0, 10.5, 0.71),
    100: (4400.0, 10.0, 0.70),
}

# Huff quartile peak location (fraction of storm duration where intensity peaks).
_HUFF_PEAK = {"q1": 0.17, "q2": 0.42, "q3": 0.58, "q4": 0.83}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _nearest_return_period(rp: float) -> int:
    keys = sorted(_IDF_COEFFS)
    return min(keys, key=lambda k: abs(k - rp))


# ---------------------------------------------------------------------------
# Scenario sampling
# ---------------------------------------------------------------------------


def make_scenarios(cfg: FloodBuildingConfig, count: int, seed: int) -> list[FloodScenario]:
    set_seed(seed)
    scenarios: list[FloodScenario] = []
    flood_types = ["pluvial", "pluvial", "riverine"]  # pluvial more common
    return_periods = [2, 5, 10, 30, 50, 100]
    patterns = ["q1", "q2", "q3", "q4"]
    # First-floor elevation (FFE) above grade by building class.  Semi-basement
    # (반지하) lowest floor sits BELOW grade so it floods on shallow ponding;
    # ground-level floods readily; elevated (성토/고지대) is protected.
    building_classes = ["elevated", "ground", "semi_basement"]
    ffe_range = {
        "elevated": (0.4, 1.3),
        "ground": (0.0, 0.4),
        "semi_basement": (-1.6, -0.3),
    }

    for idx in range(1, count + 1):
        rp = random.choice(return_periods)
        duration_min = random.choice([60.0, 120.0, 180.0, 360.0])
        a, b, c = _IDF_COEFFS[rp]
        # Average intensity over the duration from the IDF curve -> total depth.
        avg_intensity = a / (duration_min + b) ** c
        total_rain = avg_intensity * (duration_min / 60.0) * random.uniform(0.9, 1.15)

        flood_type = random.choice(flood_types)
        if flood_type == "riverine":
            river_peak = random.uniform(0.6, 3.5)
            river_rise = random.uniform(30.0, 180.0)
        else:
            river_peak = 0.0
            river_rise = 0.0

        floors = random.randint(max(2, cfg.floors - 2), cfg.floors + 3)
        bclass = random.choice(building_classes)
        ffe_lo, ffe_hi = ffe_range[bclass]
        scenarios.append(
            FloodScenario(
                scenario_id=f"scenario_{idx:03d}",
                building_id=f"{cfg.building_id}_{idx:03d}",
                floors=floors,
                floor_area_m2=random.uniform(cfg.floor_area_m2 * 0.65, cfg.floor_area_m2 * 1.55),
                floor_height_m=random.uniform(max(2.8, cfg.floor_height_m - 0.4), cfg.floor_height_m + 1.3),
                building_class=bclass,
                first_floor_elevation_m=random.uniform(ffe_lo, ffe_hi),
                catchment_area_m2=cfg.catchment_area_m2 * random.uniform(0.4, 2.5),
                curve_number=min(98.0, max(60.0, random.gauss(cfg.curve_number, 6.0))),
                imperviousness=min(0.95, max(0.2, random.gauss(cfg.imperviousness, 0.15))),
                ground_slope=max(0.001, random.gauss(cfg.ground_slope, 0.008)),
                drainage_capacity_mmhr=max(5.0, random.gauss(cfg.drainage_capacity_mmhr, 10.0)),
                flood_type=flood_type,
                return_period_yr=float(rp),
                storm_duration_min=duration_min,
                total_rainfall_mm=total_rain,
                rain_pattern=random.choice(patterns),
                river_peak_stage_m=river_peak,
                river_rise_time_min=river_rise,
                debris_factor=random.uniform(0.0, 1.4),
                flow_obstruction=random.uniform(0.0, 0.6),
            )
        )
    return scenarios


# ---------------------------------------------------------------------------
# [1] Design-storm hyetograph (alternating block from IDF)
# ---------------------------------------------------------------------------


def hyetograph(scenario: FloodScenario, dt_min: float) -> np.ndarray:
    """Return rainfall intensity (mm/hr) per dt_min step over the storm.

    Builds an alternating-block hyetograph from the IDF curve, then shifts the
    block so the peak lands at the Huff quartile position.
    """
    rp = _nearest_return_period(scenario.return_period_yr)
    a, b, c = _IDF_COEFFS[rp]
    n = max(1, int(round(scenario.storm_duration_min / dt_min)))

    # Cumulative depth from IDF at each duration, then incremental block depths.
    durations = np.arange(1, n + 1) * dt_min
    cum_depth = (a / (durations + b) ** c) * (durations / 60.0)  # mm
    incr = np.diff(np.concatenate([[0.0], cum_depth]))           # mm per block
    incr = np.sort(incr)[::-1]                                   # largest first

    # Alternating block: place largest in centre, alternate sides.
    order = np.zeros(n, dtype=int)
    centre = n // 2
    lo, hi = centre, centre
    order[centre] = 0
    toggle = True
    k = 1
    while k < n:
        if toggle:
            hi += 1
            if hi < n:
                order[hi] = k
                k += 1
        else:
            lo -= 1
            if lo >= 0:
                order[lo] = k
                k += 1
        toggle = not toggle
    block = np.empty(n)
    for pos, rank in enumerate(order):
        block[pos] = incr[rank]

    # Shift peak toward Huff quartile.
    peak_frac = _HUFF_PEAK[scenario.rain_pattern]
    shift = int(round((peak_frac - 0.5) * n))
    block = np.roll(block, shift)

    # Rescale so the integral matches the sampled total rainfall.
    depth_now = block.sum()
    if depth_now > 1e-9:
        block *= scenario.total_rainfall_mm / depth_now

    intensity_mmhr = block / (dt_min / 60.0)
    return intensity_mmhr


# ---------------------------------------------------------------------------
# [2]+[3] Runoff (SCS-CN) and inundation depth (storage ODE) + velocity
# ---------------------------------------------------------------------------


def simulate_scenario_ode(
    scenario: FloodScenario,
    total_time_min: float,
    step_min: float,
    runoff_calibration: float = 1.0,
) -> list[dict[str, object]]:
    """Rainfall -> runoff -> ponding depth + velocity, then per-floor loads.

    Physics included:
    - SCS Curve Number infiltration loss (S = 25400/CN - 254 mm).
    - Drainage removal capacity (storm sewer) subtracted from runoff.
    - Lumped storage (continuity) ODE for surface ponding depth over the
      flood-prone footprint, with gravity outflow (Manning) when sloped.
    - Optional riverine stage hydrograph superimposed on pluvial ponding.
    - Manning normal-depth flow velocity for hydrodynamic loading.
    - Per-floor inundation depth, ASCE 7 loads, and damage proxies.
    """
    dt_min = 1.0  # internal integration step (minutes)
    sim_minutes = total_time_min
    n_steps = int(sim_minutes / dt_min)
    sample_every = max(1, int(step_min / dt_min))

    # Storm hyetograph (mm/hr) sampled on the internal grid.
    storm_n = max(1, int(round(scenario.storm_duration_min / dt_min)))
    hyeto = hyetograph(scenario, dt_min)

    # SCS-CN potential maximum retention.
    S = 25_400.0 / scenario.curve_number - 254.0   # mm
    Ia = 0.2 * S                                    # initial abstraction (mm)

    # Geometry of the ponding area.  Use the building footprint plus a fraction
    # of the catchment as the area over which water can pond.
    footprint = scenario.floor_area_m2
    pond_area = footprint + 0.02 * scenario.catchment_area_m2  # m^2

    # State.
    cum_rain = 0.0          # cumulative rainfall (mm)
    cum_runoff_depth = 0.0  # cumulative SCS runoff over catchment (mm)
    pond_depth_m = 0.0      # surface ponding depth above ground (m)

    rows: list[dict[str, object]] = []

    for step in range(n_steps + 1):
        t_min = step * dt_min

        # --- rainfall this step (mm) ---
        if step < storm_n:
            i_mmhr = hyeto[step]
        else:
            i_mmhr = 0.0
        rain_inc = i_mmhr * (dt_min / 60.0)
        cum_rain += rain_inc

        # --- SCS-CN cumulative runoff (mm over catchment) ---
        # runoff_calibration multiplies the SCS yield to match a reference
        # simulator (k=1.08 reconciles this model with EPA-SWMM; see
        # flood_swmm_validation/flood_calibration_suggestion.json).
        if cum_rain > Ia:
            Q_cum = runoff_calibration * (cum_rain - Ia) ** 2 / (cum_rain - Ia + S)
        else:
            Q_cum = 0.0
        runoff_inc = max(0.0, Q_cum - cum_runoff_depth)  # mm this step
        cum_runoff_depth = Q_cum

        # --- volume balance into ponding area (m^3) ---
        # Runoff generated over the catchment, minus what drainage can remove.
        runoff_vol = (runoff_inc / 1000.0) * scenario.catchment_area_m2
        drain_vol = (scenario.drainage_capacity_mmhr * (dt_min / 60.0) / 1000.0) * scenario.catchment_area_m2
        net_vol = max(0.0, runoff_vol - drain_vol)

        # Gravity outflow from the ponded cell.  Urban ponding does not drain
        # over its whole perimeter; it leaves through a limited downstream
        # outlet (street/channel of modest width).  Using the full pond width
        # would drain any storm instantly, so we restrict conveyance to a small
        # outlet, which is what lets water build up when inflow > outlet capacity.
        if pond_depth_m > 1e-4:
            manning_n = 0.03
            slope = max(scenario.ground_slope, 1e-3)
            # unit-width discharge q = (1/n) h^{5/3} S^{1/2}  (m^2/s)
            q_unit = (1.0 / manning_n) * pond_depth_m ** (5.0 / 3.0) * math.sqrt(slope)
            outlet_width = max(3.0, 0.12 * math.sqrt(pond_area))  # m
            out_vol = q_unit * outlet_width * (dt_min * 60.0)      # m^3 this step
        else:
            out_vol = 0.0

        d_vol = net_vol - out_vol
        pond_depth_m = max(0.0, pond_depth_m + d_vol / pond_area)

        # --- riverine stage component (triangular hydrograph) ---
        river_stage = 0.0
        if scenario.flood_type == "riverine" and scenario.river_peak_stage_m > 0:
            tr = scenario.river_rise_time_min
            tf = tr * 2.2  # falling limb longer than rising
            if t_min <= tr:
                river_stage = scenario.river_peak_stage_m * (t_min / max(tr, 1e-6))
            elif t_min <= tr + tf:
                river_stage = scenario.river_peak_stage_m * max(0.0, 1.0 - (t_min - tr) / tf)

        # Outside water surface above ground = max of ponding & river stage.
        water_surface_m = max(pond_depth_m, river_stage)

        # Flow velocity (m/s) via a Froude-number closure: v = Fr * sqrt(g*h).
        # Flood flows are subcritical-to-critical; ponded water moves slowly
        # (Fr ~ 0.25) while riverine flood flow is faster (Fr ~ 0.7).  This is
        # physically bounded and avoids the Manning normal-depth blow-up.
        if water_surface_m > 1e-4:
            froude = 0.7 if (scenario.flood_type == "riverine" and river_stage >= pond_depth_m) else 0.25
            velocity = froude * math.sqrt(_G * water_surface_m)
            velocity = min(velocity, 6.0)  # hard cap for numerical safety
        else:
            velocity = 0.0

        # --- sample output (per floor) ---
        if step % sample_every == 0:
            for f in range(1, scenario.floors + 1):
                # Bottom elevation of floor f above ground.
                floor_bottom = scenario.first_floor_elevation_m + (f - 1) * scenario.floor_height_m
                inund_depth = max(0.0, water_surface_m - floor_bottom)
                inund_ratio = min(1.0, inund_depth / scenario.floor_height_m)

                loads = flood_loads(inund_depth, velocity, scenario)
                proxies = damage_proxies(inund_depth, velocity, loads, scenario, f)

                rows.append({
                    "scenario_id": scenario.scenario_id,
                    "building_id": scenario.building_id,
                    "time_min": round(t_min, 3),
                    "floor_id": f,
                    "floors": scenario.floors,
                    "building_class": scenario.building_class,
                    "first_floor_elevation_m": round(scenario.first_floor_elevation_m, 4),
                    "floor_area_m2": round(scenario.floor_area_m2, 3),
                    "floor_height_m": round(scenario.floor_height_m, 3),
                    "flood_type": scenario.flood_type,
                    "return_period_yr": scenario.return_period_yr,
                    "storm_duration_min": scenario.storm_duration_min,
                    "total_rainfall_mm": round(scenario.total_rainfall_mm, 3),
                    "rain_pattern": scenario.rain_pattern,
                    "rain_intensity_mmhr": round(i_mmhr, 4),
                    "cum_rainfall_mm": round(cum_rain, 4),
                    "cum_runoff_mm": round(cum_runoff_depth, 4),
                    "pond_depth_m": round(pond_depth_m, 5),
                    "river_stage_m": round(river_stage, 5),
                    "water_surface_m": round(water_surface_m, 5),
                    "flow_velocity_ms": round(velocity, 5),
                    "inundation_depth_m": round(inund_depth, 5),
                    "inundation_ratio": round(inund_ratio, 5),
                    "hydrostatic_kn": round(loads["hydrostatic_kn"], 5),
                    "hydrodynamic_kn": round(loads["hydrodynamic_kn"], 5),
                    "buoyancy_kn": round(loads["buoyancy_kn"], 5),
                    "debris_impact_kn": round(loads["debris_impact_kn"], 5),
                    "total_lateral_kn": round(loads["total_lateral_kn"], 5),
                    "deformation_index": round(proxies["deformation_index"], 8),
                    "failure_margin": round(proxies["failure_margin"], 6),
                    "cumulative_flood_damage": round(proxies["cumulative_damage"], 6),
                })

    return rows


# ---------------------------------------------------------------------------
# [4] Inundation -> structural load (ASCE 7-22 / FEMA P-259)
# ---------------------------------------------------------------------------

_RHO_W = 1000.0   # kg/m^3 water density (fresh; saltwater ~1025)
_G = 9.81         # m/s^2


def flood_loads(depth_m: float, velocity_ms: float, scenario: FloodScenario) -> dict[str, float]:
    """ASCE 7-22 / FEMA P-259 flood loads on one storey, returned in kN.

    - Hydrostatic: resultant of triangular pressure on the inundated wall.
    - Hydrodynamic: drag = 0.5 * Cd * rho * v^2 * A.
    - Buoyancy: uplift = rho * g * displaced volume (per unit footprint here).
    - Debris impact: simplified impulse load scaled by debris_factor.
    """
    if depth_m <= 0.0:
        return {
            "hydrostatic_kn": 0.0,
            "hydrodynamic_kn": 0.0,
            "buoyancy_kn": 0.0,
            "debris_impact_kn": 0.0,
            "total_lateral_kn": 0.0,
        }

    wall_width = math.sqrt(scenario.floor_area_m2)  # representative wall length (m)

    # Hydrostatic resultant force on inundated wall strip (triangular dist.)
    # F = 0.5 * rho * g * h^2 * width   [N] -> kN
    f_hydrostatic = 0.5 * _RHO_W * _G * depth_m ** 2 * wall_width / 1000.0

    # Hydrodynamic drag (Cd ~ 2.0 for rectangular building per FEMA).
    Cd = 2.0
    area = depth_m * wall_width
    f_hydrodyn = 0.5 * Cd * _RHO_W * velocity_ms ** 2 * area / 1000.0
    # Obstruction increases effective pressure (blocked openings dam the flow).
    f_hydrodyn *= (1.0 + scenario.flow_obstruction)

    # Buoyancy uplift over the footprint (only meaningful if slab is submerged).
    f_buoy = _RHO_W * _G * depth_m * scenario.floor_area_m2 / 1000.0

    # Debris impact: F = m * v / dt impulse, simplified.  Use FEMA 0.5 s impact
    # duration, 450 kg reference debris mass, scaled by debris_factor.
    if velocity_ms > 0.1 and scenario.debris_factor > 0:
        m_debris = 450.0 * scenario.debris_factor
        f_debris = m_debris * velocity_ms / 0.5 / 1000.0
    else:
        f_debris = 0.0

    total_lateral = f_hydrostatic + f_hydrodyn + f_debris
    return {
        "hydrostatic_kn": f_hydrostatic,
        "hydrodynamic_kn": f_hydrodyn,
        "buoyancy_kn": f_buoy,
        "debris_impact_kn": f_debris,
        "total_lateral_kn": total_lateral,
    }


# ---------------------------------------------------------------------------
# [5] Load -> damage proxy (parallel columns to fire pipeline)
# ---------------------------------------------------------------------------


def damage_proxies(
    depth_m: float,
    velocity_ms: float,
    loads: dict[str, float],
    scenario: FloodScenario,
    floor_id: int,
) -> dict[str, float]:
    """Reduced-order structural damage proxies for one storey-timestep.

    Mirrors the fire pipeline's failure_margin / deformation_index /
    cumulative_*_damage so the two hazards share a downstream label schema.
    Lower floors carry more tributary load and flood first, so they are weaker.
    """
    # Nominal lateral capacity of a storey (kN).  Scales with footprint and the
    # number of floors above it (more floors -> stiffer/heavier frame designed
    # for more load, but the lowest storey also carries the most).
    floors_above = max(0, scenario.floors - floor_id)
    base_capacity = 12.0 * math.sqrt(scenario.floor_area_m2) * (1.0 + 0.15 * floors_above)

    demand = loads["total_lateral_kn"]
    # Buoyancy reduces effective gravity load that stabilizes the frame, eroding
    # capacity (uplift/sliding).  Cap the reduction.
    buoy_penalty = min(0.4, loads["buoyancy_kn"] / (base_capacity * 8.0))
    capacity = base_capacity * (1.0 - buoy_penalty)

    # Failure margin: 1.0 = untouched, -> 0 at capacity, <0 = exceeded.
    failure_margin = 1.0 - demand / max(capacity, 1e-6)

    # Deformation index: drift proxy ~ demand/capacity, amplified by velocity.
    drift = max(0.0, demand / max(capacity, 1e-6))
    deformation_index = 0.001 * drift * (1.0 + 0.1 * velocity_ms)

    # Cumulative damage proxy: combine depth-hours and dynamic action.  This is
    # an instantaneous contribution; callers integrate over time by max/accum.
    cumulative_damage = (
        depth_m * 1000.0
        + velocity_ms ** 2 * 50.0
        + max(0.0, -failure_margin) * 5000.0
    )

    return {
        "failure_margin": failure_margin,
        "deformation_index": deformation_index,
        "cumulative_damage": cumulative_damage,
    }


# ---------------------------------------------------------------------------
# External-simulator input decks (SWMM + OpenSees) for validation
# ---------------------------------------------------------------------------


def write_swmm_input(scenario: FloodScenario, path: Path) -> None:
    """Emit a minimal EPA-SWMM 5 .inp deck for one scenario.

    Single subcatchment + junction + outfall, so the lumped SCS-CN/storage
    model can be validated against a real SWMM run (pyswmm or swmm5).
    """
    area_ha = scenario.catchment_area_m2 / 10_000.0
    width_m = math.sqrt(scenario.catchment_area_m2)
    slope_pct = scenario.ground_slope * 100.0
    imperv_pct = scenario.imperviousness * 100.0
    dur_h = scenario.storm_duration_min / 60.0

    # Full alternating-block hyetograph at 5-min resolution (same forcing the
    # reduced model integrates), written as a SWMM INTENSITY time series.
    gage_dt = 5.0  # minutes
    hyeto = hyetograph(scenario, gage_dt)
    ts_lines = []
    for k, intensity in enumerate(hyeto):
        tmin = k * gage_dt
        hh = int(tmin // 60)
        mm = int(tmin % 60)
        ts_lines.append(f"STORM    {hh:d}:{mm:02d}  {intensity:.3f}")
    # trailing zero so SWMM sees the storm end
    end_min = len(hyeto) * gage_dt
    ts_lines.append(f"STORM    {int(end_min//60):d}:{int(end_min%60):02d}  0.0")
    timeseries_block = "\n".join(ts_lines)

    deck = f"""[TITLE]
{scenario.scenario_id} pluvial flood validation deck

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         CURVE_NUMBER
FLOW_ROUTING         DYNWAVE
START_DATE           01/01/2024
START_TIME           00:00:00
REPORT_START_DATE    01/01/2024
REPORT_START_TIME    00:00:00
END_DATE             01/01/2024
END_TIME             {int(min(23, dur_h * 3)):02d}:00:00
REPORT_STEP          00:01:00
WET_STEP             00:01:00
DRY_STEP             00:05:00
ROUTING_STEP         0:00:30

[RAINGAGES]
;;Name  Format  Interval  SCF  Source
RG1      INTENSITY  0:05   1.0  TIMESERIES STORM

[SUBCATCHMENTS]
;;Name  RainGage  Outlet  Area  %Imperv  Width  Slope  CurbLen
S1       RG1       J1     {area_ha:.4f}  {imperv_pct:.1f}  {width_m:.1f}  {slope_pct:.3f}  0

[SUBAREAS]
;;Subcatch  N-Imperv  N-Perv  S-Imperv  S-Perv  PctZero  RouteTo
S1           0.011     0.10    1.5       5.0     25       OUTLET

[INFILTRATION]
;;Subcatch  CurveNum  -  DryTime
S1           {scenario.curve_number:.1f}   0.5   7

[JUNCTIONS]
;;Name  Elev  MaxDepth
J1       0.0   5.0

[OUTFALLS]
;;Name  Elev  Type
O1       -0.5  FREE

[CONDUITS]
;;Name  From  To  Length  Roughness  InOff  OutOff
C1       J1    O1   100   0.013      0      0

[XSECTIONS]
;;Link  Shape  Geom1  Geom2  Geom3  Geom4  Barrels
C1       CIRCULAR  1.0   0     0      0      1

[TIMESERIES]
;;Name  Time  Value (mm/hr, alternating-block design storm)
{timeseries_block}

[REPORT]
INPUT      NO
CONTROLS   NO
SUBCATCHMENTS ALL
NODES ALL
LINKS ALL
"""
    path.write_text(deck)


def write_opensees_input(scenario: FloodScenario, path: Path) -> None:
    """Emit an OpenSees thermal/hydro structural job descriptor (JSON).

    Same envelope as the fire pipeline's opensees_inputs so a single structural
    backend can consume both hazards.
    """
    payload = {
        "backend": "opensees",
        "hazard": "flood",
        "scenario": asdict(scenario),
        "note": (
            "Apply per-floor inundation depth and flow velocity as lateral "
            "hydrostatic/hydrodynamic loads (ASCE 7-22) for structural analysis."
        ),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True))


# ---------------------------------------------------------------------------
# Dataset driver
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_dataset(
    cfg: FloodBuildingConfig,
    output_dir: Path,
    count: int,
    seed: int,
    total_time_min: float,
    step_min: float,
    emit_swmm: bool = True,
    emit_opensees: bool = True,
    runoff_calibration: float = 1.0,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_dir = output_dir / "scenario_csv"
    scenario_dir.mkdir(exist_ok=True)

    scenarios = make_scenarios(cfg, count, seed)

    (output_dir / "building_config.json").write_text(
        json.dumps(asdict(cfg), indent=2, ensure_ascii=True)
    )
    (output_dir / "scenarios.json").write_text(
        json.dumps([asdict(s) for s in scenarios], indent=2, ensure_ascii=True)
    )

    if emit_swmm:
        (output_dir / "swmm_inputs").mkdir(exist_ok=True)
    if emit_opensees:
        (output_dir / "opensees_inputs").mkdir(exist_ok=True)

    all_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for s in scenarios:
        rows = simulate_scenario_ode(s, total_time_min, step_min, runoff_calibration)
        write_csv(scenario_dir / f"{s.scenario_id}.csv", rows)
        all_rows.extend(rows)

        if emit_swmm:
            write_swmm_input(s, output_dir / "swmm_inputs" / f"{s.scenario_id}.inp")
        if emit_opensees:
            write_opensees_input(s, output_dir / "opensees_inputs" / f"{s.scenario_id}.json")

        # Per-scenario summary (peak water, worst floor).
        max_depth = max((r["inundation_depth_m"] for r in rows), default=0.0)
        max_water = max((r["water_surface_m"] for r in rows), default=0.0)
        min_margin = min((r["failure_margin"] for r in rows), default=1.0)
        max_def = max((r["deformation_index"] for r in rows), default=0.0)
        max_dmg = max((r["cumulative_flood_damage"] for r in rows), default=0.0)
        summaries.append({
            "scenario_id": s.scenario_id,
            "building_id": s.building_id,
            "building_class": s.building_class,
            "flood_type": s.flood_type,
            "return_period_yr": s.return_period_yr,
            "total_rainfall_mm": round(s.total_rainfall_mm, 3),
            "peak_water_surface_m": round(max_water, 5),
            "peak_inundation_depth_m": round(max_depth, 5),
            "min_failure_margin": round(min_margin, 6),
            "max_deformation_index": round(max_def, 8),
            "max_cumulative_flood_damage": round(max_dmg, 6),
        })

    write_csv(output_dir / "building_flood_timeseries.csv", all_rows)
    (output_dir / "scenario_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=True)
    )

    print(f"Wrote flood dataset to: {output_dir}")
    print(f"Scenarios: {len(scenarios)}  Rows: {len(all_rows)}")
    print("Files: scenarios.json, building_config.json, scenario_csv/, "
          "building_flood_timeseries.csv, scenario_summary.json"
          + (", swmm_inputs/" if emit_swmm else "")
          + (", opensees_inputs/" if emit_opensees else ""))


def main() -> None:
    p = argparse.ArgumentParser(description="Rainfall -> inundation -> building damage simulator")
    p.add_argument("--output-dir", type=Path, default=Path("building_flood_demo"))
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total-time-min", type=float, default=720.0,
                   help="Total simulated time in minutes (storm + recession)")
    p.add_argument("--step-min", type=float, default=5.0, help="Output sampling step (min)")
    p.add_argument("--floors", type=int, default=5)
    p.add_argument("--floor-area-m2", type=float, default=900.0)
    p.add_argument("--no-swmm", action="store_true")
    p.add_argument("--no-opensees", action="store_true")
    p.add_argument("--runoff-calibration", type=float, default=1.0,
                   help="Multiply SCS-CN runoff to match SWMM (validated k~1.08)")
    args = p.parse_args()

    cfg = FloodBuildingConfig(floors=args.floors, floor_area_m2=args.floor_area_m2)
    build_dataset(
        cfg=cfg,
        output_dir=args.output_dir,
        count=args.count,
        seed=args.seed,
        total_time_min=args.total_time_min,
        step_min=args.step_min,
        emit_swmm=not args.no_swmm,
        emit_opensees=not args.no_opensees,
        runoff_calibration=args.runoff_calibration,
    )


if __name__ == "__main__":
    main()
