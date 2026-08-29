from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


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


def label_scenario(rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows_sorted = sorted(rows, key=lambda r: (int(r["floor_id"]), int(r["compartment_id"]), float(r["time_s"])))

    max_temp = max(float(r["temperature_c"]) for r in rows_sorted)
    max_damage = max(float(r["cumulative_thermal_damage"]) for r in rows_sorted)
    min_failure_margin = min(float(r["failure_margin"]) for r in rows_sorted)
    max_deformation_index = max(float(r["deformation_index"]) for r in rows_sorted)

    over_critical = [r for r in rows_sorted if float(r["temperature_c"]) >= 550.0]
    duration_over_critical = 0.0
    if len(over_critical) >= 2:
        times = sorted(float(r["time_s"]) for r in over_critical)
        duration_over_critical = times[-1] - times[0]

    temp_score = min(max(max_temp - 40.0, 0.0) / 25.0, 2.0)
    duration_score = min(duration_over_critical / 180.0, 2.0)
    damage_score = min(max_damage / 4000.0, 2.0)
    deformation_score = min(max_deformation_index / 0.0015, 2.0)
    margin_score = min(max(0.95 - min_failure_margin, 0.0) / 0.25, 2.0)
    collapse_score = temp_score + duration_score + damage_score + deformation_score + margin_score

    if (
        max_temp >= 70.0
        or max_damage >= 7000.0
        or max_deformation_index >= 0.0012
        or min_failure_margin <= 0.55
        or collapse_score >= 4.2
    ):
        risk_level = "high_risk"
        risk_label = 2
    elif (
        max_temp >= 50.0
        or max_damage >= 1200.0
        or max_deformation_index >= 0.00025
        or min_failure_margin <= 0.85
        or collapse_score >= 2.0
    ):
        risk_level = "damage"
        risk_label = 1
    else:
        risk_level = "normal"
        risk_label = 0

    collapse_label = int(risk_level == "high_risk")

    enriched_rows: list[dict[str, object]] = []
    for row in rows_sorted:
        enriched_rows.append(
            {
                **row,
                "scenario_max_temp_c": round(max_temp, 6),
                "scenario_duration_over_critical_s": round(duration_over_critical, 6),
                "scenario_max_cumulative_damage": round(max_damage, 6),
                "scenario_min_failure_margin": round(min_failure_margin, 6),
                "scenario_max_deformation_index": round(max_deformation_index, 8),
                "collapse_score": round(collapse_score, 6),
                "risk_level": risk_level,
                "risk_label": risk_label,
                "collapse_label": collapse_label,
                "collapse_rule_version": "v2_normal_damage_highrisk",
            }
        )

    summary = {
        "scenario_id": rows_sorted[0]["scenario_id"],
        "collapse_label": collapse_label,
        "collapse_score": round(collapse_score, 6),
        "scenario_max_temp_c": round(max_temp, 6),
        "scenario_duration_over_critical_s": round(duration_over_critical, 6),
        "scenario_max_cumulative_damage": round(max_damage, 6),
        "scenario_min_failure_margin": round(min_failure_margin, 6),
        "scenario_max_deformation_index": round(max_deformation_index, 8),
        "risk_level": risk_level,
        "risk_label": risk_label,
    }
    return enriched_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Add collapse proxy labels to enriched clean fire dataset")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenario_dir = args.output_dir / "scenario_csv"
    scenario_dir.mkdir(exist_ok=True)

    all_rows: list[dict[str, object]] = []
    scenario_summary: list[dict[str, object]] = []

    for path in sorted((args.input_dir / "scenario_csv").glob("scenario_*.csv")):
        rows = read_csv_rows(path)
        labeled_rows, summary = label_scenario(rows)
        write_csv(scenario_dir / path.name, labeled_rows)
        all_rows.extend(labeled_rows)
        scenario_summary.append(summary)

    write_csv(args.output_dir / "building_fire_labeled_timeseries.csv", all_rows)
    (args.output_dir / "collapse_summary.json").write_text(json.dumps(scenario_summary, indent=2, ensure_ascii=True))
    print(f"Wrote labeled dataset to: {args.output_dir}")
    print(f"Rows: {len(all_rows)}")
    print("Files: building_fire_labeled_timeseries.csv, scenario_csv/, collapse_summary.json")


if __name__ == "__main__":
    main()
