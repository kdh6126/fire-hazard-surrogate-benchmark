from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


STEEL_THERMAL_EXPANSION = 12e-6
REF_TEMPERATURE_C = 20.0


def fire_strength_at_time(t: float, hrr_peak_kw: float, rise_time_s: float, decay_time_s: float) -> float:
    if t <= rise_time_s:
        return hrr_peak_kw * (t / max(rise_time_s, 1e-6))
    decay_end = rise_time_s + decay_time_s
    if t <= decay_end:
        return hrr_peak_kw * max(0.0, 1.0 - (t - rise_time_s) / max(decay_time_s, 1e-6))
    return 0.0


def steel_modulus_ratio(temp_c: float) -> float:
    if temp_c <= 100.0:
        return 1.0
    if temp_c <= 400.0:
        return 1.0 - 0.1 * (temp_c - 100.0) / 300.0
    if temp_c <= 600.0:
        return 0.9 - 0.5 * (temp_c - 400.0) / 200.0
    if temp_c <= 800.0:
        return 0.4 - 0.3 * (temp_c - 600.0) / 200.0
    return 0.1


def steel_strength_ratio(temp_c: float) -> float:
    if temp_c <= 100.0:
        return 1.0
    if temp_c <= 400.0:
        return 1.0 - 0.08 * (temp_c - 100.0) / 300.0
    if temp_c <= 600.0:
        return 0.92 - 0.47 * (temp_c - 400.0) / 200.0
    if temp_c <= 800.0:
        return 0.45 - 0.30 * (temp_c - 600.0) / 200.0
    return 0.15


def load_ratio_assumed(row: dict[str, str]) -> float:
    floors = float(row["floors"])
    area = float(row["compartment_area_m2"])
    opening = float(row["opening_ratio"])
    value = 0.28 + 0.02 * min(floors, 10.0) + 0.00015 * area - 0.10 * opening
    return max(0.25, min(0.80, value))


def heat_source_density(row: dict[str, str]) -> float:
    t = float(row["time_s"])
    q = fire_strength_at_time(t, float(row["hrr_peak_kw"]), float(row["rise_time_s"]), float(row["decay_time_s"]))
    spread = float(row["spread_factor"])
    distance = float(row["distance_factor"])
    floor_gap = float(row["floor_gap"])
    area = float(row["compartment_area_m2"])
    source_attenuation = math.exp(-(1.35 + 0.55 * spread) * distance) * math.exp(-(0.40 + 0.07 * spread) * floor_gap)
    return q * source_attenuation / max(area, 1e-6)


def cooling_flux(row: dict[str, str], temp_c: float) -> float:
    ambient = float(row["ambient_temp_c"])
    opening = float(row["opening_ratio"])
    h_eff = 0.22 + 0.90 * opening
    return h_eff * max(temp_c - ambient, 0.0)


def make_enriched_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["scenario_id"], row["floor_id"], row["compartment_id"])
        groups.setdefault(key, []).append(row)

    enriched: list[dict[str, object]] = []
    for group_rows in groups.values():
        group_rows.sort(key=lambda r: float(r["time_s"]))
        cumulative_damage = 0.0
        for idx, row in enumerate(group_rows):
            temp_c = float(row["temperature_c"])
            time_s = float(row["time_s"])
            if idx == 0:
                dt = 0.0
                dT_dt = 0.0
            else:
                prev = group_rows[idx - 1]
                prev_t = float(prev["time_s"])
                prev_temp = float(prev["temperature_c"])
                dt = time_s - prev_t
                dT_dt = (temp_c - prev_temp) / max(dt, 1e-6)

            q_source_density = heat_source_density(row)
            q_cooling = cooling_flux(row, temp_c)
            reduced_heat_rhs = 0.0024 * q_source_density - 0.0065 * q_cooling
            heat_balance_residual = dT_dt - reduced_heat_rhs

            thermal_strain = STEEL_THERMAL_EXPANSION * max(temp_c - REF_TEMPERATURE_C, 0.0)
            modulus_ratio = steel_modulus_ratio(temp_c)
            strength_ratio = steel_strength_ratio(temp_c)
            generic_load_ratio = load_ratio_assumed(row)
            deformation_index = generic_load_ratio * thermal_strain / max(modulus_ratio, 0.1)
            stiffness_loss = 1.0 - modulus_ratio
            strength_loss = 1.0 - strength_ratio
            critical_temp_excess = max(temp_c - 550.0, 0.0)
            cumulative_damage += critical_temp_excess * dt
            failure_margin = strength_ratio - min(deformation_index * 45.0, 1.5)

            enriched.append(
                {
                    **row,
                    "dT_dt_c_per_s": round(dT_dt, 6),
                    "heat_source_density_kw_per_m2": round(q_source_density, 6),
                    "cooling_flux_proxy": round(q_cooling, 6),
                    "reduced_heat_rhs": round(reduced_heat_rhs, 6),
                    "heat_balance_residual": round(heat_balance_residual, 6),
                    "thermal_strain": round(thermal_strain, 8),
                    "steel_modulus_ratio": round(modulus_ratio, 6),
                    "steel_strength_ratio": round(strength_ratio, 6),
                    "generic_load_ratio": round(generic_load_ratio, 6),
                    "deformation_index": round(deformation_index, 8),
                    "stiffness_loss_ratio": round(stiffness_loss, 6),
                    "strength_loss_ratio": round(strength_loss, 6),
                    "critical_temp_excess_c": round(critical_temp_excess, 6),
                    "cumulative_thermal_damage": round(cumulative_damage, 6),
                    "failure_margin": round(failure_margin, 6),
                }
            )
    return enriched


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(path: Path) -> None:
    metadata = {
        "dataset_type": "clean enriched fire-thermal-structural surrogate time series",
        "design_principle": "Preserve raw clean temperature data and add physically-derived state variables.",
        "equations": {
            "temperature_rate": "dT/dt from finite difference over scenario time series",
            "heat_source_density": "q_source = HRR(t) * exp(-a*distance) * exp(-b*floor_gap) / compartment_area",
            "cooling_flux_proxy": "q_cool = h_eff(opening_ratio) * max(T - T_amb, 0)",
            "reduced_heat_balance": "rhs = c1*q_source - c2*q_cool",
            "thermal_strain": "epsilon_th = alpha_steel * max(T - T_ref, 0)",
            "steel_modulus_ratio": "piecewise temperature-reduction surrogate",
            "steel_strength_ratio": "piecewise temperature-reduction surrogate",
            "deformation_index": "load_ratio_assumed * thermal_strain / max(modulus_ratio, 0.1)",
            "cumulative_thermal_damage": "integral over time of max(T - 550C, 0)",
        },
        "note": "This is still a clean surrogate dataset, but it includes physically-coupled variables beyond temperature for later PINN or classification tasks.",
    }
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich clean fire dataset with physically-derived variables")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenario_dir = args.output_dir / "scenario_csv"
    scenario_dir.mkdir(exist_ok=True)

    all_rows: list[dict[str, object]] = []
    for path in sorted((args.input_dir / "scenario_csv").glob("scenario_*.csv")):
        rows = read_csv_rows(path)
        enriched_rows = make_enriched_rows(rows)
        write_csv(scenario_dir / path.name, enriched_rows)
        all_rows.extend(enriched_rows)

    write_csv(args.output_dir / "building_fire_enriched_timeseries.csv", all_rows)
    write_metadata(args.output_dir / "enrichment_metadata.json")
    print(f"Wrote enriched clean dataset to: {args.output_dir}")
    print(f"Rows: {len(all_rows)}")
    print("Files: building_fire_enriched_timeseries.csv, scenario_csv/, enrichment_metadata.json")


if __name__ == "__main__":
    main()
