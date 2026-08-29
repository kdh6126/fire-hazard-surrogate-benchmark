"""Downstream task: predict the REAL-simulator GT damage label from scenario
inputs (land-register-level features).  Trains a RandomForest per hazard and
reports accuracy / macro-F1 / confusion / feature importance — confirming the
real GT is learnable and providing the baseline downstream benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

FIRE_FEATS = ["floors", "comps_per_floor", "floor_area_m2", "floor_height_m",
              "opening_ratio", "fire_floor", "hrr_peak_kw", "rise_time_s",
              "decay_time_s", "burn_plateau_s", "sim_time_s"]
FLOOD_FEATS = ["floors", "floor_area_m2", "floor_height_m", "first_floor_elevation_m",
               "catchment_area_m2", "curve_number", "imperviousness", "ground_slope",
               "drainage_capacity_mmhr", "return_period_yr", "storm_duration_min",
               "total_rainfall_mm", "river_peak_stage_m", "debris_factor"]
BCLASS = {"elevated": 0, "ground": 1, "semi_basement": 2}


def load(hazard, dataset_dir):
    scen = {s["scenario_id"]: s for s in json.load((dataset_dir / "scenarios.json").open())}
    lab_path = dataset_dir / "structural" / (f"{hazard}_gt_labels.json")
    labels = json.load(lab_path.open())["scenarios"]
    feats = FIRE_FEATS if hazard == "fire" else FLOOD_FEATS
    X, y = [], []
    for r in labels:
        if "error" in r:
            continue
        s = scen[r["scenario_id"]]
        row = [float(s[f]) for f in feats]
        if hazard == "flood":
            row.append(BCLASS.get(s.get("building_class", "ground"), 1))
        X.append(row)
        y.append(r["gt_risk_label"])
    cols = feats + (["building_class"] if hazard == "flood" else [])
    return np.array(X), np.array(y), cols


def run(hazard, dataset_dir):
    X, y, cols = load(hazard, dataset_dir)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=0, class_weight="balanced")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    f1 = f1_score(yte, pred, average="macro")
    cm = confusion_matrix(yte, pred, labels=[0, 1, 2])
    imp = sorted(zip(cols, clf.feature_importances_), key=lambda x: -x[1])
    print(f"\n=== {hazard.upper()} GT classifier (RandomForest, n={len(y)}) ===")
    print(f"  test accuracy = {acc:.3f}   macro-F1 = {f1:.3f}")
    print(f"  confusion (rows=true 0/1/2, cols=pred): \n{cm}")
    print(f"  top features: " + ", ".join(f"{k}({v:.2f})" for k, v in imp[:6]))
    return {"hazard": hazard, "n": len(y), "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
            "confusion": cm.tolist(), "top_features": [(k, round(v, 4)) for k, v in imp[:8]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fire-dir", type=Path, default=Path("datasets/real_fire_1000"))
    ap.add_argument("--flood-dir", type=Path, default=Path("datasets/real_flood_1000"))
    ap.add_argument("--out", type=Path, default=Path("validation/real_gt_benchmark.json"))
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res = {"fire": run("fire", a.fire_dir), "flood": run("flood", a.flood_dir)}
    a.out.write_text(json.dumps(res, indent=2))
    print(f"\nsaved -> {a.out}")


if __name__ == "__main__":
    main()
