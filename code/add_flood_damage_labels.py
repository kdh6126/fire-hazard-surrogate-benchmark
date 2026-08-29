"""Add flood damage proxy labels to a flood dataset.

Parallel to ``add_collapse_labels.py`` (fire), so both hazards end up with the
same three-class label schema (normal / damage / high_risk) and a binary
collapse label.  Consumes the per-scenario CSVs written by
``building_flood_pipeline.py``.

Label drivers (flood analogue of the fire temperature/duration/damage stack):
    - peak inundation depth at the structure
    - duration the structure stays inundated (depth-hours of exposure)
    - minimum failure margin (capacity demand/supply)
    - maximum deformation index (drift proxy)
    - maximum cumulative flood damage proxy
"""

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
    rows_sorted = sorted(rows, key=lambda r: (int(r["floor_id"]), float(r["time_min"])))

    peak_inund = max(float(r["inundation_depth_m"]) for r in rows_sorted)
    max_velocity = max(float(r["flow_velocity_ms"]) for r in rows_sorted)
    min_failure_margin = min(float(r["failure_margin"]) for r in rows_sorted)
    max_deformation_index = max(float(r["deformation_index"]) for r in rows_sorted)
    max_damage = max(float(r["cumulative_flood_damage"]) for r in rows_sorted)

    # Inundation duration: span of time (min) where any floor is inundated.
    inundated_times = sorted(
        float(r["time_min"]) for r in rows_sorted if float(r["inundation_depth_m"]) > 0.02
    )
    duration_inundated = (inundated_times[-1] - inundated_times[0]) if len(inundated_times) >= 2 else 0.0

    # Component scores (each saturates at 2.0), mirroring the fire collapse_score.
    depth_score = min(peak_inund / 0.75, 2.0)
    duration_score = min(duration_inundated / 180.0, 2.0)
    velocity_score = min(max_velocity / 2.5, 2.0)
    deformation_score = min(max_deformation_index / 0.0015, 2.0)
    margin_score = min(max(0.85 - min_failure_margin, 0.0) / 0.85, 2.0)
    damage_score = min(max_damage / 4000.0, 2.0)
    collapse_score = (
        depth_score + duration_score + velocity_score
        + deformation_score + margin_score + damage_score
    )

    if (
        min_failure_margin <= 0.0
        or peak_inund >= 1.5
        or max_deformation_index >= 0.0015
        or max_damage >= 7000.0
        or collapse_score >= 5.0
    ):
        risk_level = "high_risk"
        risk_label = 2
    elif (
        min_failure_margin <= 0.85
        or peak_inund >= 0.30
        or max_deformation_index >= 0.0004
        or max_damage >= 800.0
        or collapse_score >= 1.8
    ):
        risk_level = "damage"
        risk_label = 1
    else:
        risk_level = "normal"
        risk_label = 0

    collapse_label = int(risk_level == "high_risk")

    enriched_rows: list[dict[str, object]] = []
    for row in rows_sorted:
        enriched_rows.append({
            **row,
            "scenario_peak_inundation_m": round(peak_inund, 6),
            "scenario_max_velocity_ms": round(max_velocity, 6),
            "scenario_duration_inundated_min": round(duration_inundated, 6),
            "scenario_min_failure_margin": round(min_failure_margin, 6),
            "scenario_max_deformation_index": round(max_deformation_index, 8),
            "scenario_max_cumulative_damage": round(max_damage, 6),
            "collapse_score": round(collapse_score, 6),
            "risk_level": risk_level,
            "risk_label": risk_label,
            "collapse_label": collapse_label,
            "collapse_rule_version": "flood_v1_normal_damage_highrisk",
        })

    summary = {
        "scenario_id": rows_sorted[0]["scenario_id"],
        "building_class": rows_sorted[0].get("building_class", ""),
        "flood_type": rows_sorted[0].get("flood_type", ""),
        "collapse_label": collapse_label,
        "collapse_score": round(collapse_score, 6),
        "scenario_peak_inundation_m": round(peak_inund, 6),
        "scenario_max_velocity_ms": round(max_velocity, 6),
        "scenario_duration_inundated_min": round(duration_inundated, 6),
        "scenario_min_failure_margin": round(min_failure_margin, 6),
        "scenario_max_deformation_index": round(max_deformation_index, 8),
        "scenario_max_cumulative_damage": round(max_damage, 6),
        "risk_level": risk_level,
        "risk_label": risk_label,
    }
    return enriched_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Add flood damage proxy labels to a flood dataset")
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

    write_csv(args.output_dir / "building_flood_labeled_timeseries.csv", all_rows)
    (args.output_dir / "flood_collapse_summary.json").write_text(
        json.dumps(scenario_summary, indent=2, ensure_ascii=True)
    )

    # Quick label distribution report.
    from collections import Counter
    dist = Counter(s["risk_level"] for s in scenario_summary)
    print(f"Wrote labeled flood dataset to: {args.output_dir}")
    print(f"Scenarios: {len(scenario_summary)}  Rows: {len(all_rows)}")
    print(f"Label distribution: {dict(dist)}")
    print("Files: building_flood_labeled_timeseries.csv, scenario_csv/, flood_collapse_summary.json")


if __name__ == "__main__":
    main()
