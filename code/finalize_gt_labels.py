"""Finalize Ground-Truth (GT) damage labels from the OpenSees FE results.

The closed-form proxy labels were shown to be unreliable for both hazards
(fire proxy saturates to all high_risk on realistic temperatures; flood proxy
overestimates damage).  This script promotes the **real OpenSees FE structural
labels** to the authoritative GT label, writing them back into each dataset
with full provenance, and emits a combined cross-hazard label table.

    python finalize_gt_labels.py \
        --fire-structural fire_structural_results/fire_structural_results.json \
        --fire-dataset building_fire_200_v4 \
        --flood-structural flood_structural_results/flood_structural_results.json \
        --flood-dataset building_flood_200 \
        --out-dir gt_labels
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    # union of keys across heterogeneous rows (fire vs flood), preserving order
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)


def finalize_one(hazard: str, structural_json: Path, dataset_dir: Path,
                 label_source: str) -> list[dict]:
    fe = json.load(structural_json.open())["scenarios"]
    rows: list[dict] = []
    for s in fe:
        if "error" in s:
            rows.append({"hazard": hazard, "scenario_id": s["scenario_id"],
                         "gt_risk_level": "error", "gt_risk_label": -1,
                         "label_source": label_source, "fe_error": s["error"]})
            continue
        row = {
            "hazard": hazard,
            "scenario_id": s["scenario_id"],
            "gt_risk_level": s["structural_risk_level"],
            "gt_risk_label": s["structural_risk_label"],
            "label_source": label_source,
            "supersedes": "closed_form_proxy",
        }
        # carry the governing FE metrics for traceability
        for k in ("max_interstory_drift_ratio", "max_col_axial_dcr",
                  "max_col_shear_dcr", "flotation_ratio", "max_hot_floor_temp_c",
                  "thermal_converged", "converged", "applied_lateral_kn",
                  "fire_floor", "building_class", "flood_type"):
            if k in s:
                row[k] = s[k]
        rows.append(row)

    # write back into the dataset
    gt_json = dataset_dir / "gt_labels.json"
    gt_csv = dataset_dir / "gt_labels.csv"
    gt_json.write_text(json.dumps(rows, indent=2, ensure_ascii=True))
    write_csv(gt_csv, rows)

    dist = Counter(r["gt_risk_level"] for r in rows)
    print(f"[{hazard}] {len(rows)} scenarios -> {dataset_dir}/gt_labels.(json|csv)")
    print(f"   GT label distribution: {dict(dist)}  (source: {label_source})")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Promote OpenSees FE labels to GT")
    ap.add_argument("--fire-structural", type=Path, default=Path("fire_structural_results/fire_structural_results.json"))
    ap.add_argument("--fire-dataset", type=Path, default=Path("building_fire_200_v4"))
    ap.add_argument("--flood-structural", type=Path, default=Path("flood_structural_results/flood_structural_results.json"))
    ap.add_argument("--flood-dataset", type=Path, default=Path("building_flood_200"))
    ap.add_argument("--out-dir", type=Path, default=Path("gt_labels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    if args.fire_structural.exists():
        all_rows += finalize_one("fire", args.fire_structural, args.fire_dataset,
                                 "opensees_thermal_fe")
    if args.flood_structural.exists():
        all_rows += finalize_one("flood", args.flood_structural, args.flood_dataset,
                                 "opensees_fe")

    # combined cross-hazard table + manifest
    write_csv(args.out_dir / "gt_labels_all.csv", all_rows)
    (args.out_dir / "gt_labels_all.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=True))

    by_hazard = {}
    for hz in ("fire", "flood"):
        sub = [r for r in all_rows if r["hazard"] == hz]
        by_hazard[hz] = dict(Counter(r["gt_risk_level"] for r in sub))
    manifest = {
        "description": "Ground-truth building damage labels from real OpenSees FE analysis.",
        "label_schema": {"normal": 0, "damage": 1, "high_risk": 2},
        "fire_label_source": "opensees_thermal_fe (Concrete02Thermal+Steel01Thermal, dispBeamColumnThermal, -beamThermal; drift+axial DCR+thermal runaway)",
        "flood_label_source": "opensees_fe (RC frame static; flotation+drift+shear DCR)",
        "supersedes": "closed-form proxy labels (shown unreliable: fire saturates, flood overestimates)",
        "n_total": len(all_rows),
        "distribution_by_hazard": by_hazard,
    }
    (args.out_dir / "gt_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=True))
    print(f"\nCombined: {args.out_dir}/gt_labels_all.(csv|json) + gt_manifest.json")
    print(f"Total: {len(all_rows)}  by hazard: {by_hazard}")


if __name__ == "__main__":
    main()
