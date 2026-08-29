# -*- coding: utf-8 -*-
"""화재 전체 2000셋에 '시점별(행별) 손상등급'을 일괄 생성해 새 GT 파일로 저장.
(B) 과도해석: 화재실 온도레벨별 OpenSees로 IDR/DCR-온도 응답곡선 → 시간이력 온도 매핑.
(B+) 잔류 정밀화: 가열로 생긴 손상은 냉각돼도 남음 → 등급을 시간상 단조 비감소(ratchet)로.
멀티프로세스(scenario 단위). torch 비의존.

  python code/build_timewise_grades_fire.py --workers 6 --levels 10 --grid 60
  -> datasets/real_fire_1000/structural_calibrated/fire_timewise_grades.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIRE = ROOT / "datasets" / "real_fire_1000"
TS = FIRE / "compartment_timeseries"
OUT = FIRE / "structural_calibrated" / "fire_timewise_grades.json"
AMB = 20.0
CAL = 2.23
T_DAMAGE, T_HIGH = 300.0, 600.0
IDR_DAMAGE, IDR_HIGH, IDR_COLLAPSE = 0.0033, 0.0150, 0.0400
CLS = ["normal", "damage", "high_risk", "collapse"]
N_LEVELS = 10
GRID = 60


def _fire_room_curve(d, s):
    """발화실 보정 상층온도 곡선 + 시간(s)."""
    key = f"R{s['fire_floor']}_{s['fire_comp']}"
    if key not in d["compartments"]:
        return None, None
    ult = np.array(d["compartments"][key]["ult"], float)
    t = np.array(d["times_s"], float)
    yc = np.clip(AMB + (ult - AMB) * CAL, AMB, 1300.0)
    return yc, t


def _grade_temp(temp):
    g = np.zeros(len(temp), int); g[temp >= T_DAMAGE] = 1; g[temp >= T_HIGH] = 2; return g


def _grade_struct(temp, idr, dcr, conv):
    g = np.zeros(len(temp), int)
    dmg = (idr >= IDR_DAMAGE) | (temp >= T_DAMAGE) | (dcr >= 0.8)
    high = (~conv) | (idr >= IDR_HIGH) | (temp >= T_HIGH) | (dcr >= 1.0) | (idr >= IDR_COLLAPSE) | (dcr >= 1.3)
    g[dmg] = 1; g[high] = 2; return g


def _onset_s(grade, level, ts):
    idx = np.where(grade >= level)[0]
    return float(ts[idx[0]]) if len(idx) else -1.0


def process_one(args):
    sid, scen, off_label = args
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    import fire_structural_opensees as fs
    p = TS / f"{sid}.json"
    if not p.exists():
        return None
    d = json.load(p.open())
    y, t = _fire_room_curve(d, scen)
    if y is None or len(t) < 5:
        return None
    # 공통 격자(GRID)로 리샘플
    g = np.linspace(0, 1, GRID)
    tg = t[0] + g * (t[-1] - t[0])
    yg = np.interp(tg, t, y)
    peak = float(yg.max())
    floors = int(scen["floors"]); ff = int(scen["fire_floor"])
    geom = {"floors": floors, "floor_area_m2": float(scen["floor_area_m2"]), "floor_height_m": float(scen["floor_height_m"])}

    if peak < 120.0:
        gA = np.zeros(GRID, int); gB = np.zeros(GRID, int)
    else:
        # 응답곡선
        Ts, IDR, DCR, CONV = [], [], [], []
        for frac in np.linspace(0.05, 1.0, N_LEVELS):
            Tlv = AMB + (peak - AMB) * frac
            pk = {f: AMB for f in range(1, floors + 1)}; pk[ff] = Tlv
            try:
                fe = fs.analyze_fire_frame(pk, geom)
                vi = float(fe.get("max_idr", 0.0)); vd = float(fe.get("max_col_axial_dcr", 0.0)); vc = bool(fe.get("thermal_converged", False))
            except Exception:
                vi = IDR[-1] if IDR else 0.0; vd = DCR[-1] if DCR else 0.0; vc = False
            Ts.append(Tlv); IDR.append(vi); DCR.append(vd); CONV.append(vc)
        Ts = np.array(Ts); IDR = np.array(IDR); DCR = np.array(DCR); CONV = np.array(CONV, bool)
        idr = np.interp(yg, Ts, IDR, left=0.0, right=IDR[-1])
        dcr = np.interp(yg, Ts, DCR, left=0.0, right=DCR[-1])
        Tnc = Ts[~CONV].min() if (~CONV).any() else np.inf
        conv = yg < Tnc
        gA = _grade_temp(yg); gB = _grade_struct(yg, idr, dcr, conv)
    # (B+) 잔류 비가역: 단조 비감소
    gBres = np.maximum.accumulate(gB)
    return {
        "scenario_id": sid, "t_grid_s": [round(float(x), 1) for x in tg],
        "grade_A_temp": gA.tolist(), "grade_B_struct": gB.tolist(), "grade_B_residual": gBres.tolist(),
        "final_A": int(gA.max()), "final_B": int(gB.max()), "final_B_residual": int(gBres.max()),
        "onset_damage_s": _onset_s(gBres, 1, tg), "onset_high_s": _onset_s(gBres, 2, tg),
        "official_final": int(off_label),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--levels", type=int, default=10)
    ap.add_argument("--grid", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    global N_LEVELS, GRID; N_LEVELS = a.levels; GRID = a.grid

    scen = {s["scenario_id"]: s for s in json.load((FIRE / "scenarios.json").open())}
    lab = {r["scenario_id"]: r for r in json.load((FIRE / "structural_calibrated" / "fire_gt_labels.json").open())["scenarios"] if "error" not in r}
    items = []
    for sid, s in scen.items():
        if sid not in lab:
            continue
        off = min(int(CLS.index(lab[sid].get("gt_risk_level", "normal"))), 2)
        items.append((sid, s, off))
    if a.limit:
        items = items[:a.limit]
    print(f"화재 시점별 등급 생성 | 시나리오 {len(items)}개 | levels {N_LEVELS} grid {GRID} workers {a.workers}", flush=True)

    out = []
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(process_one, it): it[0] for it in items}
        for fu in as_completed(futs):
            r = fu.result()
            if r:
                out.append(r)
            done += 1
            if done % 200 == 0:
                print(f"  ...{done}/{len(items)}", flush=True)
    out.sort(key=lambda r: r["scenario_id"])
    # 일치율 (B residual vs 공식)
    agB = np.mean([r["final_B_residual"] == r["official_final"] for r in out]) if out else 0.0
    agA = np.mean([r["final_A"] == r["official_final"] for r in out]) if out else 0.0
    from collections import Counter
    dist = Counter(r["final_B_residual"] for r in out)
    summary = {"n": len(out), "levels": N_LEVELS, "grid": GRID,
               "final_match_official": {"A_temp": round(float(agA), 3), "B_residual": round(float(agB), 3)},
               "final_B_residual_dist": {CLS[k]: int(v) for k, v in sorted(dist.items())},
               "note": "grade 0 normal/1 damage/2 high_risk; B_residual=단조 비가역; t_grid_s=시간격자"}
    OUT.write_text(json.dumps({"summary": summary, "scenarios": out}, ensure_ascii=False))
    print("일치율(최종등급 vs 공식): A_temp %.3f / B_residual %.3f" % (agA, agB), flush=True)
    print("분포(B_residual):", summary["final_B_residual_dist"], flush=True)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
