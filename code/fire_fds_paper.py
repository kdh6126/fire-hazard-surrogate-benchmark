"""논문용 FDS 고정밀 화재 데이터셋 + 페어 CFAST(FDS-보정 고속 시뮬레이터).
- FDS(CFD) 구획화재 N건 병렬 실행 = 고정밀 GT
- 동일 시나리오의 CFAST(존모델) 실행 = 고속 후보
- FDS↔CFAST 페어로 보정함수 적합 + 정확도/속도 비교
  python code/fire_fds_paper.py --count 30 --run --workers 4
  -> datasets/fire_fds_paper/{scenarios.json, devc_timeseries/, cfast_match/, fds_vs_cfast.json}
"""
from __future__ import annotations
import argparse, json, math, statistics, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import real_fire_fds as rff
import real_fire_cfast as rfc

ROOT = Path(__file__).resolve().parent.parent


def fds_to_cfast(fs: dict) -> rfc.FireScenario:
    n = fs["n_comp"]; comp_area = fs["comp_size_m"] ** 2
    return rfc.FireScenario(
        scenario_id=fs["scenario_id"], floors=1, comps_per_floor=n,
        floor_area_m2=comp_area * n, floor_height_m=fs["height_m"],
        opening_ratio=0.12, fire_floor=1, fire_comp=fs["fire_comp"],
        hrr_peak_kw=fs["hrr_kw"], rise_time_s=fs["rise_s"], decay_time_s=fs["decay_s"],
        burn_plateau_s=fs["plateau_s"], soot_yield=0.02, sim_time_s=fs["t_end_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    out = ROOT / "datasets" / "fire_fds_paper"
    decks = out / "fds_decks"; ts = out / "devc_timeseries"; cfast_dir = out / "cfast_match"
    for d in (decks, ts, cfast_dir): d.mkdir(parents=True, exist_ok=True)

    scen = rff.make_scenarios(a.count, a.seed)
    (out / "scenarios.json").write_text(json.dumps([asdict(s) for s in scen], indent=2))
    for s in scen:
        (decks / f"{s.scenario_id}.fds").write_text(rff.render_fds_deck(s))
    print(f"wrote {len(scen)} FDS decks", flush=True)
    if not a.run:
        return

    # 1) FDS 병렬 실행 (완료분 skip)
    todo = [s for s in scen if not (decks / f"{s.scenario_id}_devc.csv").exists()]
    print(f"[FDS] 실행 {len(todo)} (skip {len(scen)-len(todo)}), 동시 {a.workers}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(rff.run_fds, decks, s.scenario_id, 600): s.scenario_id for s in todo}  # 10분 타임아웃=행 자동복구
        for fu in as_completed(futs):
            sid = futs[fu]; ok = (decks / f"{sid}_devc.csv").exists()
            print(f"  [FDS {'OK' if ok else 'MISS'}] {sid}", flush=True)
    fds_wall = time.time() - t0
    for s in scen:
        dev = decks / f"{s.scenario_id}_devc.csv"
        if dev.exists():
            temps, times = rff.parse_devc(dev)
            json.dump({"scenario_id": s.scenario_id, "times_s": times, "devc": temps},
                      (ts / f"{s.scenario_id}.json").open("w"))

    # 2) 매칭 CFAST 실행 (고속)
    names = []
    for s in scen:
        cs = fds_to_cfast(asdict(s))
        (cfast_dir / f"{cs.scenario_id}.in").write_text(rfc.render_building_deck(cs))
        names.append(f"{cs.scenario_id}.in")
    t1 = time.time(); rfc.run_cfast_pool(cfast_dir, names, workers=a.workers); cfast_wall = time.time() - t1

    # 3) FDS↔CFAST 비교 + 보정
    rows = []; fire_comp = {s.scenario_id: s.fire_comp for s in scen}
    for s in scen:
        dev = decks / f"{s.scenario_id}_devc.csv"; cfc = cfast_dir / f"{s.scenario_id}_compartments.csv"
        if not dev.exists() or not cfc.exists(): continue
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
    ratios = [pc["fds_layer_c"] / pc["cfast_ult_c"] for r in rows for pc in r["compartments"]
              if pc["comp"] == fire_comp.get(r["scenario_id"]) and pc["cfast_ult_c"] > 50]
    summary = {"n_scenarios": len(rows), "n_compartments": len(errs),
               "mae_raw_c": round(statistics.mean(errs), 2) if errs else None,
               "fds_wall_s_total": round(fds_wall, 1), "cfast_wall_s_total": round(cfast_wall, 2),
               "speedup_fds_over_cfast": round(fds_wall / max(cfast_wall, 1e-6), 1)}
    if ratios:
        k = statistics.mean(ratios)
        summary["fire_room_calibration_factor"] = round(k, 3)
        # 보정 후 화재실 오차
        cal_err = [abs(pc["fds_layer_c"] - k * pc["cfast_ult_c"]) for r in rows for pc in r["compartments"]
                   if pc["comp"] == fire_comp.get(r["scenario_id"])]
        summary["fire_room_mae_raw_c"] = round(statistics.mean(
            [abs(pc["fds_layer_c"] - pc["cfast_ult_c"]) for r in rows for pc in r["compartments"]
             if pc["comp"] == fire_comp.get(r["scenario_id"])]), 1)
        summary["fire_room_mae_calibrated_c"] = round(statistics.mean(cal_err), 1)
    if len(errs) > 2 and statistics.pstdev(fds_all) and statistics.pstdev(cf_all):
        mf, mc = statistics.mean(fds_all), statistics.mean(cf_all)
        cov = sum((x - mf) * (y - mc) for x, y in zip(fds_all, cf_all))
        sf = math.sqrt(sum((x - mf) ** 2 for x in fds_all)); sc = math.sqrt(sum((y - mc) ** 2 for y in cf_all))
        summary["pearson_r"] = round(cov / (sf * sc), 4) if sf and sc else None
    (out / "fds_vs_cfast.json").write_text(json.dumps({"summary": summary, "scenarios": rows}, indent=2))
    print("=== FDS vs CFAST (paper) ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
