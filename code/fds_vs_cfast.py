"""Validate the CFAST bulk fire model against high-fidelity FDS (CFD).

For each FDS scenario it builds a CFAST deck of the SAME single-floor multi-
compartment geometry + fire, runs CFAST, and compares peak compartment gas
temperatures FDS vs CFAST.  This is the fire analogue of the SWMM validation:
the cheap engine (CFAST) is checked against the high-fidelity reference (FDS).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import real_fire_cfast as rfc            # FireScenario, render_building_deck, run pool, parse
import real_fire_fds as rff              # FDSScenario, parse_devc


def fds_to_cfast_scenario(fs: dict) -> rfc.FireScenario:
    """Map an FDS scenario (single floor, n_comp) to a matching CFAST deck."""
    n = fs["n_comp"]
    comp_area = fs["comp_size_m"] ** 2
    return rfc.FireScenario(
        scenario_id=fs["scenario_id"], floors=1, comps_per_floor=n,
        floor_area_m2=comp_area * n, floor_height_m=fs["height_m"],
        opening_ratio=0.12, fire_floor=1, fire_comp=fs["fire_comp"],
        hrr_peak_kw=fs["hrr_kw"], rise_time_s=fs["rise_s"],
        decay_time_s=fs["decay_s"], burn_plateau_s=fs["plateau_s"],
        soot_yield=0.02, sim_time_s=fs["t_end_s"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fds-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or (args.fds_dir / "validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfast_dir = out_dir / "cfast_match"
    cfast_dir.mkdir(exist_ok=True)

    fds_scen = json.load((args.fds_dir / "scenarios.json").open())
    # build + run matching CFAST decks
    names = []
    for fs in fds_scen:
        cs = fds_to_cfast_scenario(fs)
        (cfast_dir / f"{cs.scenario_id}.in").write_text(rfc.render_building_deck(cs))
        names.append(f"{cs.scenario_id}.in")
    rfc.run_cfast_pool(cfast_dir, names, workers=4)

    rows = []
    for fs in fds_scen:
        sid = fs["scenario_id"]
        devc_csv = args.fds_dir / "fds_decks" / f"{sid}_devc.csv"
        cfast_csv = cfast_dir / f"{sid}_compartments.csv"
        if not devc_csv.exists() or not cfast_csv.exists():
            continue
        fds_t, _ = rff.parse_devc(devc_csv)
        cf_comps, _ = rfc.parse_compartments(cfast_csv)
        n = fs["n_comp"]
        per_comp = []
        for c in range(1, n + 1):
            f_point = max(fds_t.get(f"T_{c}", [0.0]))            # plume point (reference)
            layer_vals = [v for v in fds_t.get(f"Tu_{c}", []) if math.isfinite(v)]
            f_layer = max(layer_vals) if layer_vals else f_point  # upper-layer avg (fair vs CFAST)
            ckey = f"R1_{c}"
            cpk = max(cf_comps.get(ckey, {}).get("ult", [0.0]))
            per_comp.append({"comp": c, "fds_layer_c": round(f_layer, 1),
                             "fds_point_c": round(f_point, 1), "cfast_ult_c": round(cpk, 1),
                             "abs_err_c": round(abs(f_layer - cpk), 1)})
        rows.append({"scenario_id": sid, "n_comp": n, "compartments": per_comp})

    # aggregate (fair: FDS upper-layer vs CFAST upper-layer)
    errs = [pc["abs_err_c"] for r in rows for pc in r["compartments"]]
    fds_all = [pc["fds_layer_c"] for r in rows for pc in r["compartments"]]
    cf_all = [pc["cfast_ult_c"] for r in rows for pc in r["compartments"]]
    import statistics
    summary = {"n_scenarios": len(rows), "n_compartments": len(errs),
               "mae_c": round(statistics.mean(errs), 2) if errs else None,
               "max_err_c": round(max(errs), 2) if errs else None}
    # fire-compartment calibration factor = FDS_layer / CFAST_ult at the fire room
    fire_comp = {fs["scenario_id"]: fs["fire_comp"] for fs in fds_scen}
    ratios = []
    for r in rows:
        fc = fire_comp.get(r["scenario_id"])
        for pc in r["compartments"]:
            if pc["comp"] == fc and pc["cfast_ult_c"] > 50:
                ratios.append(pc["fds_layer_c"] / pc["cfast_ult_c"])
    if ratios:
        summary["fire_room_calibration_factor"] = round(statistics.mean(ratios), 3)
        summary["fire_room_ratios"] = [round(x, 2) for x in ratios]
    if len(errs) > 2 and statistics.pstdev(fds_all) > 0 and statistics.pstdev(cf_all) > 0:
        mf, mc = statistics.mean(fds_all), statistics.mean(cf_all)
        cov = sum((a - mf) * (b - mc) for a, b in zip(fds_all, cf_all))
        sf = math.sqrt(sum((a - mf) ** 2 for a in fds_all))
        sc = math.sqrt(sum((b - mc) ** 2 for b in cf_all))
        summary["pearson_r"] = round(cov / (sf * sc), 4) if sf and sc else None
    (out_dir / "fds_vs_cfast.json").write_text(json.dumps({"summary": summary, "scenarios": rows}, indent=2))
    print("=== FDS vs CFAST validation ===")
    print(" ", summary)
    for r in rows:
        print(f"  {r['scenario_id']}: " + " ".join(
            f"c{pc['comp']}[FDSlayer {pc['fds_layer_c']:.0f}/CFAST {pc['cfast_ult_c']:.0f}/FDSpt {pc['fds_point_c']:.0f}]"
            for pc in r["compartments"]))


if __name__ == "__main__":
    main()
