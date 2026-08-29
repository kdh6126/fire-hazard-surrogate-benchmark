"""Re-label existing bulk fire datasets with the EXTENT-AWARE damage_state
(single compartment -> local damage cap; global collapse needs >=2 severely
heated storeys OR a post-flashover column crush).

No OpenSees re-run: we reuse each record's stored FE metrics (max_idr, column
axial DCR, thermal convergence, max hot-floor temp) and only recompute
`severe_hot_floors` from the per-floor temperature time series (with the same
fire-floor ×2.23 calibration the labels were generated with), then re-apply
`fire_structural_opensees.damage_state`.

  python code/relabel_fire_extent.py            # writes *_extent.json + prints dist
  python code/relabel_fire_extent.py --inplace  # overwrite (keeps *_orig backup)
"""

from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fire_structural_opensees as fs

ROOT = Path(__file__).resolve().parent.parent
CAL = 2.23
TARGETS = [
    ("real_fire_1000", "structural"),
    ("real_fire_1000", "structural_calibrated"),
    ("collapse_fire", "structural"),
]


def severe_floors_from_ts(base: Path, sid: str, fire_floor: int) -> int:
    """Count floors heated past _T_SEVERE, fire floor ×CAL (matches label basis)."""
    ts = base / "compartment_timeseries" / f"{sid}.json"
    if not ts.exists():
        return 0
    td = json.load(ts.open())
    pf = {}
    for k, v in td["compartments"].items():
        fl = int(k[1:].split("_")[0])
        pf[fl] = max(pf.get(fl, 0.0), max(v["ult"]))
    sev = 0
    for fl, T in pf.items():
        Tc = min(1200.0, 20 + (T - 20) * (CAL if fl == fire_floor else 1.0))
        if Tc >= fs._T_SEVERE:
            sev += 1
    return sev


def relabel(ds: str, sub: str, inplace: bool):
    base = ROOT / "datasets" / ds
    lf = base / sub / "fire_gt_labels.json"
    if not lf.exists():
        print(f"  [skip] {ds}/{sub} (no labels)"); return
    doc = json.load(lf.open())
    recs = doc["scenarios"] if isinstance(doc, dict) and "scenarios" in doc else doc
    old = Counter(r.get("gt_risk_level") for r in recs if "error" not in r)
    changed = 0
    for r in recs:
        if "error" in r:
            continue
        sid = r["scenario_id"]; ff = int(r.get("fire_floor", 0))
        sev = severe_floors_from_ts(base, sid, ff)
        fe = {
            "gravity_failed": False,
            "thermal_converged": r.get("thermal_converged", True),
            "max_idr": r.get("max_interstory_drift_ratio", 0.0),
            "max_col_axial_dcr": r.get("max_col_axial_dcr", 0.0),
            "max_hot_T": r.get("max_hot_floor_temp_c", 0.0),
            "severe_hot_floors": sev,
        }
        level, label = fs.damage_state(fe)
        if level != r.get("gt_risk_level"):
            changed += 1
        r["gt_risk_level"] = level
        r["gt_risk_label"] = label
        r["severe_hot_floors"] = sev
        r["label_source"] = "cfast_to_opensees_thermal_extent_gated"
    new = Counter(r.get("gt_risk_level") for r in recs if "error" not in r)
    if isinstance(doc, dict) and "summary" in doc:
        doc["summary"]["label_distribution"] = dict(new)
        doc["summary"]["damage_state"] = "extent-aware (v2): single-compartment capped at high_risk"
    print(f"  {ds}/{sub}:  {dict(old)}")
    print(f"        ->     {dict(new)}   ({changed} changed)")
    if inplace:
        backup = lf.with_name("fire_gt_labels_orig.json")
        if not backup.exists():
            backup.write_text(json.dumps(doc if False else json.load(lf.open())))
        lf.write_text(json.dumps(doc, indent=2))
    else:
        out = lf.with_name("fire_gt_labels_extent.json")
        out.write_text(json.dumps(doc, indent=2))
        print(f"        wrote {out.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inplace", action="store_true")
    a = ap.parse_args()
    print("=== Re-label fire datasets with extent-aware damage_state ===")
    for ds, sub in TARGETS:
        relabel(ds, sub, a.inplace)


if __name__ == "__main__":
    main()
