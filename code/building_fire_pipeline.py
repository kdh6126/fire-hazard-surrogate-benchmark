from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class BuildingConfig:
    building_id: str = "bldg_demo"
    floors: int = 5
    floor_area_m2: float = 900.0
    floor_height_m: float = 3.2
    compartments_per_floor: int = 4
    opening_ratio: float = 0.12
    alpha: float = 0.018
    initial_temp_c: float = 20.0
    ambient_temp_c: float = 20.0


@dataclass
class FireScenario:
    scenario_id: str
    building_id: str
    floors: int
    floor_area_m2: float
    floor_height_m: float
    compartments_per_floor: int
    opening_ratio: float
    alpha: float
    initial_temp_c: float
    ambient_temp_c: float
    fire_floor: int
    fire_compartment: int
    fire_type: str
    growth_rate: str
    hrr_peak_kw: float
    rise_time_s: float
    decay_time_s: float
    source_x_norm: float
    source_y_norm: float
    spread_factor: float
    ventilation_mode: str


FIRE_TYPES: dict[str, tuple[float, float]] = {
    "smoldering": (500.0, 300.0),
    "office": (1500.0, 200.0),
    "fast_flame": (3000.0, 120.0),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_scenarios(cfg: BuildingConfig, count: int, seed: int) -> list[FireScenario]:
    set_seed(seed)
    scenarios: list[FireScenario] = []
    fire_types = list(FIRE_TYPES.keys())
    growth_levels = ["slow", "medium", "fast"]
    ventilation_modes = ["sealed", "normal", "open"]
    for idx in range(1, count + 1):
        fire_type = random.choice(fire_types)
        base_peak, base_rise = FIRE_TYPES[fire_type]
        growth_rate = random.choice(growth_levels)
        growth_scale = {"slow": 1.35, "medium": 1.0, "fast": 0.7}[growth_rate]
        hrr_scale = {"slow": 0.9, "medium": 1.0, "fast": 1.2}[growth_rate]
        floors = random.randint(max(2, cfg.floors - 2), cfg.floors + 3)
        compartments = random.choice([4, 6, 8])
        floor_area_m2 = random.uniform(cfg.floor_area_m2 * 0.65, cfg.floor_area_m2 * 1.55)
        floor_height_m = random.uniform(max(2.8, cfg.floor_height_m - 0.4), cfg.floor_height_m + 1.3)
        opening_ratio = random.uniform(0.04, 0.28)
        alpha = random.uniform(0.010, 0.030)
        initial_temp_c = random.uniform(18.0, 27.0)
        ambient_temp_c = random.uniform(10.0, 32.0)
        ventilation_mode = random.choice(ventilation_modes)
        spread_factor = {"sealed": 0.75, "normal": 1.0, "open": 1.25}[ventilation_mode] * random.uniform(0.85, 1.2)
        scenarios.append(
            FireScenario(
                scenario_id=f"scenario_{idx:03d}",
                building_id=f"{cfg.building_id}_{idx:03d}",
                floors=floors,
                floor_area_m2=floor_area_m2,
                floor_height_m=floor_height_m,
                compartments_per_floor=compartments,
                opening_ratio=opening_ratio,
                alpha=alpha,
                initial_temp_c=initial_temp_c,
                ambient_temp_c=ambient_temp_c,
                fire_floor=random.randint(1, floors),
                fire_compartment=random.randint(1, compartments),
                fire_type=fire_type,
                growth_rate=growth_rate,
                hrr_peak_kw=base_peak * hrr_scale * random.uniform(0.8, 1.35),
                rise_time_s=base_rise * growth_scale,
                decay_time_s=max(150.0, base_rise * random.uniform(1.5, 2.6)),
                source_x_norm=random.uniform(0.2, 0.8),
                source_y_norm=random.uniform(0.2, 0.8),
                spread_factor=spread_factor,
                ventilation_mode=ventilation_mode,
            )
        )
    return scenarios


def compartment_xy(scenario: FireScenario, compartment_id: int) -> tuple[float, float]:
    cols = int(math.ceil(math.sqrt(scenario.compartments_per_floor)))
    rows = int(math.ceil(scenario.compartments_per_floor / cols))
    total_width = math.sqrt(scenario.floor_area_m2 * cols / rows)
    total_depth = scenario.floor_area_m2 / total_width
    comp_width = total_width / cols
    comp_depth = total_depth / rows
    idx = compartment_id - 1
    row = idx // cols
    col = idx % cols
    return comp_width, comp_depth


def fire_strength_at_time(t: float, scenario: FireScenario, plateau_s: float = 0.0) -> float:
    """HRR(t): t^2-style growth -> fully-developed plateau -> fuel-burnout decay.

    plateau_s = duration of the sustained fully-developed phase (the compartment
    keeps burning at peak HRR until its fuel is consumed).  plateau_s=0 reduces
    to the legacy growth->decay curve (no sustained burning).
    """
    rise = scenario.rise_time_s
    if t <= rise:
        return scenario.hrr_peak_kw * (t / max(rise, 1e-6))
    if t <= rise + plateau_s:
        return scenario.hrr_peak_kw                      # fully developed (sustained)
    decay_end = rise + plateau_s + scenario.decay_time_s
    if t <= decay_end:
        return scenario.hrr_peak_kw * max(0.0, 1.0 - (t - rise - plateau_s) / max(scenario.decay_time_s, 1e-6))
    return 0.0


def thermal_response(
    t: float,
    distance_factor: float,
    floor_gap: int,
    scenario: FireScenario,
) -> float:
    """Legacy single-point formula (kept for backward compatibility)."""
    q = fire_strength_at_time(t, scenario)
    ventilation = 1.0 - min(scenario.opening_ratio, 0.35) * 0.55
    vertical_penalty = math.exp(-(0.45 + 0.08 * scenario.spread_factor) * floor_gap)
    horizontal_penalty = math.exp(-(1.45 + 0.65 * scenario.spread_factor) * distance_factor)
    inertia = 1.0 - math.exp(-t / max(120.0 + scenario.rise_time_s * 0.55, 1.0))
    decay = math.exp(-max(t - scenario.rise_time_s, 0.0) / max(scenario.decay_time_s * 1.3, 1.0))
    ambient_offset = max(scenario.ambient_temp_c - scenario.initial_temp_c, -8.0)
    compartment_area = scenario.floor_area_m2 / scenario.compartments_per_floor
    area_factor = (120.0 / max(compartment_area, 40.0)) ** 0.5
    delta_t = 0.35 * q * area_factor * ventilation * vertical_penalty * horizontal_penalty * inertia * decay
    delta_t = min(delta_t, 750.0)
    return scenario.initial_temp_c + ambient_offset * 0.2 + delta_t


# ---------------------------------------------------------------
# Physics-enhanced ODE solver (energy-balance two-zone model)
# ---------------------------------------------------------------

# Material constants
_RHO_AIR = 1.2        # kg/m^3
_CP_AIR = 1.005        # kJ/(kg*K)
_RHO_CONC = 2300.0     # kg/m^3  concrete
_CP_CONC = 0.88        # kJ/(kg*K)
_K_CONC = 1.6          # kW/(m*K)
_WALL_THICK = 0.15     # m
_H_CONV = 0.025        # kW/(m^2*K) convective HTC
_SIGMA = 5.67e-11      # kW/(m^2*K^4) Stefan-Boltzmann
_EMISSIVITY = 0.9
_FLASHOVER_TEMP = 600.0 # degC upper layer flashover threshold


def _compartment_geometry(scenario: FireScenario):
    """Derived geometry for one compartment."""
    A_floor = scenario.floor_area_m2 / scenario.compartments_per_floor
    w = math.sqrt(A_floor)
    d = A_floor / w
    h = scenario.floor_height_m
    V = A_floor * h
    # Wall surface area (4 walls + ceiling)
    A_wall = 2 * (w + d) * h + A_floor  # walls + ceiling
    # Opening area
    A_open = A_floor * scenario.opening_ratio * 0.12
    A_open = max(0.1, min(A_open, w * h * 0.55))
    H_open = min(h * 0.8, 2.1)
    return A_floor, w, d, h, V, A_wall, A_open, H_open


def simulate_scenario_ode(
    scenario: FireScenario,
    total_time_s: int,
    step_s: int,
    enable_spread: bool = False,
    spread_delay_s: float = 120.0,
    spread_trigger_c: float = 400.0,
    burn_plateau_factor: float = 0.0,
) -> list[dict[str, object]]:
    """Energy-balance ODE solver with two-zone (upper/lower) model.

    Physics included:
    - Energy conservation ODE for upper gas layer
    - Wall conduction heat loss (lumped thermal mass)
    - Ventilation heat loss through openings
    - Radiative heat loss (Stefan-Boltzmann)
    - Smoke layer height (plume entrainment)
    - Flashover transition at upper layer > 600 degC
    - Inter-compartment / inter-floor heat transfer

    Fire spread (optional, enable_spread=True): once a compartment flashes over
    (>600 degC) it ignites its neighbours after a spread delay; each ignited
    compartment then runs its own HRR (rise->decay) from its ignition time, so
    the fire propagates compartment-to-compartment / floor-to-floor (travelling
    fire) and the building-wide temperature grows over time before burnout.
    With enable_spread=False the legacy single-compartment fire is reproduced.
    """
    n_floors = scenario.floors
    n_comps = scenario.compartments_per_floor
    T_amb = scenario.ambient_temp_c
    T_init = scenario.initial_temp_c

    A_floor, w, d, h, V_comp, A_wall, A_open, H_open = _compartment_geometry(scenario)

    dt = 2.0  # internal ODE timestep (seconds)
    n_steps = int(total_time_s / dt)
    sample_every = max(1, int(step_s / dt))

    # State arrays: upper layer temperature per compartment
    T_upper = np.full((n_floors, n_comps), T_init, dtype=np.float64)
    T_lower = np.full((n_floors, n_comps), T_init, dtype=np.float64)
    T_wall = np.full((n_floors, n_comps), T_init, dtype=np.float64)
    # Smoke layer height (fraction of room height; 1.0 = no smoke)
    z_smoke = np.ones((n_floors, n_comps), dtype=np.float64)

    # Fire-spread state: which compartments are ignited, and when.
    ff0 = scenario.fire_floor - 1
    fc0 = scenario.fire_compartment - 1
    ignited = np.zeros((n_floors, n_comps), dtype=bool)
    ignited[ff0, fc0] = True
    ignition_time = np.full((n_floors, n_comps), np.inf)
    ignition_time[ff0, fc0] = 0.0
    flashover_time = np.full((n_floors, n_comps), np.inf)

    # Thermal mass of upper gas layer per compartment
    m_gas = _RHO_AIR * V_comp * _CP_AIR  # kJ/K
    # Thermal mass of wall (lumped)
    m_wall = _RHO_CONC * A_wall * _WALL_THICK * _CP_CONC  # kJ/K

    rows: list[dict[str, object]] = []

    for step in range(n_steps + 1):
        t = step * dt

        # --- Sample output ---
        if step % sample_every == 0:
            for f in range(n_floors):
                for c in range(n_comps):
                    dist = distance_factor(c + 1, scenario.fire_compartment, scenario)
                    fg = abs(f + 1 - scenario.fire_floor)
                    # Representative temperature: volume-weighted average
                    z = z_smoke[f, c]
                    T_rep = T_upper[f, c] * (1.0 - z) + T_lower[f, c] * z
                    rows.append({
                        "scenario_id": scenario.scenario_id,
                        "building_id": scenario.building_id,
                        "time_s": int(t),
                        "floor_id": f + 1,
                        "compartment_id": c + 1,
                        "floors": scenario.floors,
                        "floor_area_m2": round(scenario.floor_area_m2, 3),
                        "floor_height_m": round(scenario.floor_height_m, 3),
                        "compartments_per_floor": scenario.compartments_per_floor,
                        "compartment_area_m2": round(A_floor, 3),
                        "compartment_width_m": round(w, 3),
                        "compartment_depth_m": round(d, 3),
                        "opening_ratio": round(scenario.opening_ratio, 4),
                        "alpha": round(scenario.alpha, 5),
                        "initial_temp_c": round(scenario.initial_temp_c, 3),
                        "ambient_temp_c": round(scenario.ambient_temp_c, 3),
                        "fire_floor": scenario.fire_floor,
                        "fire_compartment": scenario.fire_compartment,
                        "fire_type": scenario.fire_type,
                        "growth_rate": scenario.growth_rate,
                        "ventilation_mode": scenario.ventilation_mode,
                        "hrr_peak_kw": round(scenario.hrr_peak_kw, 3),
                        "rise_time_s": round(scenario.rise_time_s, 3),
                        "decay_time_s": round(scenario.decay_time_s, 3),
                        "source_x_norm": round(scenario.source_x_norm, 4),
                        "source_y_norm": round(scenario.source_y_norm, 4),
                        "spread_factor": round(scenario.spread_factor, 4),
                        "distance_factor": round(dist, 4),
                        "floor_gap": fg,
                        "temperature_c": round(float(T_rep), 4),
                        "upper_layer_c": round(float(T_upper[f, c]), 4),
                        "lower_layer_c": round(float(T_lower[f, c]), 4),
                        "smoke_layer_height": round(float(z_smoke[f, c]), 4),
                    })

        # --- ODE integration step ---
        plateau_s = scenario.decay_time_s * burn_plateau_factor   # sustained burn duration
        q_fire = fire_strength_at_time(t, scenario, plateau_s)
        ff = scenario.fire_floor - 1
        fc = scenario.fire_compartment - 1

        for f in range(n_floors):
            for c in range(n_comps):
                T_u = T_upper[f, c]
                T_l = T_lower[f, c]
                T_w = T_wall[f, c]
                z = z_smoke[f, c]

                # === Fire source term ===
                Q_fire = 0.0
                if enable_spread:
                    if ignited[f, c]:
                        # each ignited compartment runs its own HRR from ignition
                        Q_fire = fire_strength_at_time(t - ignition_time[f, c], scenario, plateau_s)
                else:
                    if f == ff and c == fc:
                        Q_fire = q_fire  # kW (legacy single-compartment fire)

                # Spread from adjacent compartments (conduction through walls)
                Q_spread = 0.0
                # Horizontal neighbors
                for dc in [-1, 1]:
                    nc = c + dc
                    if 0 <= nc < n_comps:
                        Q_spread += _K_CONC * (h * _WALL_THICK) / w * (T_upper[f, nc] - T_u) * 0.3
                # Vertical neighbors (floor/ceiling)
                for df in [-1, 1]:
                    nf = f + df
                    if 0 <= nf < n_floors:
                        Q_spread += _K_CONC * (A_floor * _WALL_THICK) / h * (T_upper[nf, c] - T_u) * 0.15

                # === Plume entrainment (Heskestad) ===
                if Q_fire > 0:
                    # Plume mass flow: m_dot_p ≈ 0.071 * Q^(1/3) * z^(5/3) + 0.0018*Q
                    z_plume = max(z * h, 0.5)
                    Q_conv = Q_fire * 0.7  # convective fraction
                    m_dot_p = 0.071 * max(Q_conv, 1.0) ** (1.0/3.0) * z_plume ** (5.0/3.0) + 0.0018 * Q_conv
                    # Smoke layer descends
                    dz = -m_dot_p / (_RHO_AIR * A_floor * h) * dt
                    z_smoke[f, c] = max(0.15, z + dz)
                else:
                    # Slow recovery toward 1.0
                    z_smoke[f, c] = min(1.0, z + 0.0005 * dt)

                # === Wall conduction loss ===
                Q_wall = _H_CONV * A_wall * (1.0 - z) * (T_u - T_w)

                # === Ventilation loss ===
                vent_factor = {"sealed": 0.3, "normal": 1.0, "open": 1.8}.get(scenario.ventilation_mode, 1.0)
                # Simplified vent flow: m_dot_vent ≈ 0.5 * A * sqrt(H) * sqrt(delta_T / T_amb)
                delta_T_vent = max(T_u - T_amb, 0.0)
                m_dot_vent = 0.5 * A_open * math.sqrt(max(H_open, 0.1)) * math.sqrt(max(delta_T_vent, 0.0) / max(T_amb + 273.15, 250.0))
                Q_vent = m_dot_vent * _CP_AIR * delta_T_vent * vent_factor

                # === Radiative loss ===
                T_u_K = T_u + 273.15
                T_amb_K = T_amb + 273.15
                Q_rad = _EMISSIVITY * _SIGMA * A_open * (T_u_K**4 - T_amb_K**4)

                # === Flashover boost ===
                Q_flashover = 0.0
                if T_u > _FLASHOVER_TEMP and Q_fire > 0:
                    # Post-flashover: burning rate increases dramatically
                    Q_flashover = 0.15 * Q_fire * min((T_u - _FLASHOVER_TEMP) / 100.0, 2.0)

                # === Upper layer energy balance ===
                V_upper = V_comp * (1.0 - z)
                m_upper = max(_RHO_AIR * V_upper * _CP_AIR, 1.0)  # kJ/K
                dT_upper = (Q_fire + Q_flashover + Q_spread - Q_wall - Q_vent - Q_rad) / m_upper * dt
                T_upper[f, c] = max(T_amb - 2.0, T_u + dT_upper)
                T_upper[f, c] = min(T_upper[f, c], 1200.0)  # physical cap

                # === Lower layer (slow heating from radiation/mixing) ===
                Q_lower_gain = 0.05 * Q_wall + 0.02 * Q_fire  # small fraction
                m_lower = max(_RHO_AIR * V_comp * z * _CP_AIR, 1.0)
                dT_lower = (Q_lower_gain - _H_CONV * A_floor * (T_l - T_amb) * 0.3) / m_lower * dt
                T_lower[f, c] = max(T_amb - 2.0, T_l + dT_lower)

                # === Wall temperature (lumped capacitance) ===
                dT_wall = (Q_wall - _K_CONC * A_wall * _WALL_THICK / _WALL_THICK * (T_w - T_amb) * 0.01) / max(m_wall, 1.0) * dt
                T_wall[f, c] = max(T_amb - 2.0, T_w + dT_wall)

        # === Fire spread: flashed-over compartments ignite their neighbours ===
        if enable_spread:
            # a well-developed compartment (>= spread_trigger_c) can ignite
            # neighbours by radiation through openings / flame extension
            newly_flash = (T_upper >= spread_trigger_c) & ignited & np.isinf(flashover_time)
            flashover_time[newly_flash] = t
            for f in range(n_floors):
                for c in range(n_comps):
                    if ignited[f, c]:
                        continue
                    cand = np.inf
                    # neighbours with directional spread delay (up faster than down)
                    for nf, nc, mult in ((f, c - 1, 1.0), (f, c + 1, 1.0),
                                         (f - 1, c, 1.6), (f + 1, c, 0.8)):
                        if (0 <= nf < n_floors and 0 <= nc < n_comps
                                and ignited[nf, nc] and np.isfinite(flashover_time[nf, nc])):
                            delay = spread_delay_s / max(scenario.spread_factor, 0.4) * mult
                            cand = min(cand, flashover_time[nf, nc] + delay)
                    if t >= cand:
                        ignited[f, c] = True
                        ignition_time[f, c] = cand

    return rows


def distance_factor(compartment_id: int, fire_compartment: int, scenario: FireScenario) -> float:
    cols = int(math.ceil(math.sqrt(scenario.compartments_per_floor)))
    a = compartment_id - 1
    b = fire_compartment - 1
    ra, ca = divmod(a, cols)
    rb, cb = divmod(b, cols)
    return math.sqrt((ra - rb) ** 2 + (ca - cb) ** 2)


def generate_timeseries(
    scenario: FireScenario,
    total_time_s: int,
    step_s: int,
    enable_spread: bool = False,
    burn_plateau_factor: float = 0.0,
) -> list[dict[str, object]]:
    """Generate time-series using physics-enhanced ODE solver."""
    return simulate_scenario_ode(scenario, total_time_s, step_s, enable_spread=enable_spread,
                                 burn_plateau_factor=burn_plateau_factor)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True))


def write_scenario_csvs(out_dir: Path, rows: list[dict[str, object]]) -> None:
    scenario_dir = out_dir / "scenario_csv"
    scenario_dir.mkdir(exist_ok=True)
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["scenario_id"]), []).append(row)
    for scenario_id, scenario_rows in grouped.items():
        write_csv(scenario_dir / f"{scenario_id}.csv", scenario_rows)


def write_reference_report(out_dir: Path) -> None:
    report = {
        "generator_type": "surrogate compartment-scale fire temperature generator",
        "inspiration": [
            {
                "name": "CFAST",
                "role": "multi-compartment, zone-model style compartment temperature evolution",
                "url": "https://www.nist.gov/services-resources/software/cfast",
            },
            {
                "name": "CFAST website",
                "role": "time-evolving smoke/gas/temperature in multi-compartment structures",
                "url": "https://pages.nist.gov/cfast/index.html",
            },
            {
                "name": "FDS and Smokeview",
                "role": "higher-fidelity CFD reference for fire-driven flow and heat transport",
                "url": "https://www.nist.gov/services-resources/software/fds-and-smokeview",
            },
            {
                "name": "FDS website",
                "role": "LES / CFD reference and validation ecosystem for fire simulations",
                "url": "https://pages.nist.gov/fds",
            },
            {
                "name": "OpenSees thermal examples",
                "role": "later structural response coupling after temperature histories are generated",
                "url": "https://opensees.github.io/OpenSeesDocumentation/user/examples/thermalExamples.html",
            },
            {
                "name": "IfcOpenShell docs",
                "role": "future BIM/IFC geometry and quantity extraction",
                "url": "https://docs.ifcopenshell.org/ifcopenshell.html",
            },
        ],
        "assumptions": [
            "Each scenario uses building-level quantities such as floor count, floor area, height, compartment count, opening ratio, and thermal diffusivity.",
            "Temperature is generated at the compartment level over time, not with CFD-grade voxel resolution.",
            "Fire growth is represented by simplified rise and decay curves using peak HRR, rise time, and decay time.",
            "Spatial spread is approximated through floor gap and compartment distance penalties.",
            "Ventilation and opening effects are approximated with a reduced-order factor, not solved via full fluid mechanics.",
        ],
        "realism_assessment": {
            "strengths": [
                "Produces scenario-specific time series with physically sensible monotonic heating and decay.",
                "Varies building geometry and fire conditions together, avoiding identical repeated trajectories.",
                "Keeps outputs aligned with quantities that real fire tools and later PINN/OpenSees pipelines use.",
            ],
            "limitations": [
                "Not a validated CFAST or FDS run.",
                "Not suitable for regulatory or safety-critical prediction without calibration.",
                "Does not yet model smoke layers, oxygen depletion, suppression, flashover, or detailed radiation/convection exchange.",
                "Should be treated as clean synthetic data for ML/PINN prototyping before calibration against higher-fidelity tools or experiments.",
            ],
        },
        "recommended_next_step": [
            "Add noisy observation synthesis on top of the clean per-scenario CSVs.",
            "Compute PINN-ready physics checks, such as time derivative consistency and reduced-order residual terms.",
            "Calibrate or compare selected scenarios against CFAST/FDS once those tools are available.",
        ],
    }
    write_json(out_dir / "reference_report.json", report)


def export_tool_stubs(out_dir: Path, cfg: BuildingConfig, scenarios: list[FireScenario]) -> None:
    cfast_dir = out_dir / "cfast_inputs"
    fds_dir = out_dir / "fds_inputs"
    opensees_dir = out_dir / "opensees_inputs"
    cfast_dir.mkdir(exist_ok=True)
    fds_dir.mkdir(exist_ok=True)
    opensees_dir.mkdir(exist_ok=True)

    for scenario in scenarios:
        cfast_stub = {
            "backend": "cfast",
            "scenario": asdict(scenario),
            "note": "Populate this with actual CFAST input syntax when CFAST is installed.",
        }
        fds_stub = {
            "backend": "fds",
            "scenario": asdict(scenario),
            "note": "Populate this with actual FDS deck syntax when FDS is installed.",
        }
        opensees_stub = {
            "backend": "opensees",
            "scenario": asdict(scenario),
            "note": "Use scenario temperature histories as thermal loads for structural analysis.",
        }
        write_json(cfast_dir / f"{scenario.scenario_id}.json", cfast_stub)
        write_json(fds_dir / f"{scenario.scenario_id}.json", fds_stub)
        write_json(opensees_dir / f"{scenario.scenario_id}.json", opensees_stub)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Building-scale fire scenario time-series generator")
    parser.add_argument("--out-dir", type=Path, default=Path("building_fire_output"))
    parser.add_argument("--floors", type=int, default=5)
    parser.add_argument("--floor-area-m2", type=float, default=900.0)
    parser.add_argument("--floor-height-m", type=float, default=3.2)
    parser.add_argument("--compartments-per-floor", type=int, default=4)
    parser.add_argument("--opening-ratio", type=float, default=0.12)
    parser.add_argument("--alpha", type=float, default=0.018)
    parser.add_argument("--initial-temp-c", type=float, default=20.0)
    parser.add_argument("--ambient-temp-c", type=float, default=20.0)
    parser.add_argument("--scenario-count", type=int, default=12)
    parser.add_argument("--total-time-s", type=int, default=1200)
    parser.add_argument("--step-s", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spread", action="store_true",
                        help="enable compartment-to-compartment fire spread (travelling fire)")
    parser.add_argument("--burn-plateau-factor", type=float, default=None,
                        help="sustained fully-developed burn duration as a multiple of decay_time "
                             "(default: 0 normally, 2.0 when --spread for realistic conflagration)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BuildingConfig(
        floors=args.floors,
        floor_area_m2=args.floor_area_m2,
        floor_height_m=args.floor_height_m,
        compartments_per_floor=args.compartments_per_floor,
        opening_ratio=args.opening_ratio,
        alpha=args.alpha,
        initial_temp_c=args.initial_temp_c,
        ambient_temp_c=args.ambient_temp_c,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = make_scenarios(cfg, args.scenario_count, args.seed)
    all_rows: list[dict[str, object]] = []
    scenario_summary: list[dict[str, object]] = []

    for scenario in scenarios:
        plateau_factor = args.burn_plateau_factor
        if plateau_factor is None:
            plateau_factor = 2.0 if args.spread else 0.0   # sustained burn by default with spread
        rows = generate_timeseries(scenario, args.total_time_s, args.step_s,
                                   enable_spread=args.spread, burn_plateau_factor=plateau_factor)
        all_rows.extend(rows)
        peak_temp = max(float(r["temperature_c"]) for r in rows)
        scenario_summary.append(
            {
                **asdict(scenario),
                "peak_temperature_c": round(peak_temp, 4),
            }
        )

    write_csv(out_dir / "building_fire_timeseries.csv", all_rows)
    write_scenario_csvs(out_dir, all_rows)
    write_json(out_dir / "building_config.json", asdict(cfg))
    write_json(out_dir / "scenarios.json", [asdict(s) for s in scenarios])
    write_json(out_dir / "scenario_summary.json", scenario_summary)
    write_reference_report(out_dir)
    export_tool_stubs(out_dir, cfg, scenarios)

    print(f"Generated {len(scenarios)} scenarios")
    print(f"Rows: {len(all_rows)}")
    print(f"Output directory: {out_dir}")
    print("Files: building_fire_timeseries.csv, scenario_csv/, scenarios.json, scenario_summary.json, reference_report.json, cfast_inputs/, fds_inputs/, opensees_inputs/")


if __name__ == "__main__":
    main()
