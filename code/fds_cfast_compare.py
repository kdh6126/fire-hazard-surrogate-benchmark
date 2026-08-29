"""확보된 FDS 결과(구획)에 대해 매칭 CFAST 실행 + FDS↔CFAST 보정·비교 (논문 6.6절).
  python code/fds_cfast_compare.py
"""
from __future__ import annotations
import json, math, statistics
from pathlib import Path
import real_fire_fds as rff
import real_fire_cfast as rfc
from fire_fds_paper import fds_to_cfast
from dataclasses import asdict

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "fire_fds_paper"
DECKS = D / "fds_decks"; CFD = D / "cfast_match"; CFD.mkdir(parents=True, exist_ok=True)


def main():
    scen = rff.make_scenarios(500, 2026)
    # FDS devc 있는 것만
    done = [s for s in scen if (DECKS / f"{s.scenario_id}_devc.csv").exists()]
    print(f"FDS 확보 {len(done)}건 — 매칭 CFAST 실행")
    names = []
    for s in done:
        cs = fds_to_cfast(asdict(s))
        (CFD / f"{cs.scenario_id}.in").write_text(rfc.render_building_deck(cs))
        names.append(f"{cs.scenario_id}.in")
    rfc.run_cfast_pool(CFD, names, workers=4)

    rows = []; fire_comp = {s.scenario_id: s.fire_comp for s in done}
    for s in done:
        dev = DECKS / f"{s.scenario_id}_devc.csv"; cfc = CFD / f"{s.scenario_id}_compartments.csv"
        if not cfc.exists(): continue
        fds_t, _ = rff.parse_devc(dev); cf_comps, _ = rfc.parse_compartments(cfc)
        per = []
        for c in range(1, s.n_comp + 1):
            fpt = max(fds_t.get(f"T_{c}", [0.0]))
            lay = [v for v in fds_t.get(f"Tu_{c}", []) if math.isfinite(v)]
            flay = max(lay) if lay else fpt
            cpk = max(cf_comps.get(f"R1_{c}", {}).get("ult", [0.0]))
            per.append({"comp": c, "fds_layer_c": round(flay, 1), "cfast_ult_c": round(cpk, 1),
                        "abs_err_c": round(abs(flay - cpk), 1)})
        rows.append({"scenario_id": s.scenario_id, "n_comp": s.n_comp, "compartments": per})

    fds_all = [pc["fds_layer_c"] for r in rows for pc in r["compartments"]]
    cf_all = [pc["cfast_ult_c"] for r in rows for pc in r["compartments"]]
    errs = [pc["abs_err_c"] for r in rows for pc in r["compartments"]]
    fr = [(r["scenario_id"], pc) for r in rows for pc in r["compartments"] if pc["comp"] == fire_comp.get(r["scenario_id"])]
    ratios = [pc["fds_layer_c"] / pc["cfast_ult_c"] for _, pc in fr if pc["cfast_ult_c"] > 50]
    summary = {"n_scenarios": len(rows), "n_compartments": len(errs),
               "mae_raw_c": round(statistics.mean(errs), 1) if errs else None}
    if ratios:
        k = statistics.mean(ratios)
        summary["fire_room_calibration_factor"] = round(k, 3)
        summary["fire_room_ratio_range"] = [round(min(ratios), 2), round(max(ratios), 2)]
        raw = [abs(pc["fds_layer_c"] - pc["cfast_ult_c"]) for _, pc in fr]
        cal = [abs(pc["fds_layer_c"] - k * pc["cfast_ult_c"]) for _, pc in fr]
        summary["fire_room_mae_raw_c"] = round(statistics.mean(raw), 1)
        summary["fire_room_mae_calibrated_c"] = round(statistics.mean(cal), 1)
        summary["fire_room_error_reduction_pct"] = round(100 * (1 - statistics.mean(cal) / statistics.mean(raw)), 1)
    if len(errs) > 2 and statistics.pstdev(fds_all) and statistics.pstdev(cf_all):
        mf, mc = statistics.mean(fds_all), statistics.mean(cf_all)
        cov = sum((x - mf) * (y - mc) for x, y in zip(fds_all, cf_all))
        sf = math.sqrt(sum((x - mf) ** 2 for x in fds_all)); sc = math.sqrt(sum((y - mc) ** 2 for y in cf_all))
        summary["pearson_r"] = round(cov / (sf * sc), 4)
    (D / "fds_vs_cfast.json").write_text(json.dumps({"summary": summary, "scenarios": rows}, indent=2))
    print("=== FDS vs CFAST 보정·비교 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
