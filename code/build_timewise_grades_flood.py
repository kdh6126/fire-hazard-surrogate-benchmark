# -*- coding: utf-8 -*-
"""홍수 전체셋에 '시점별(행별) 손상등급'을 생성해 새 GT 파일로 저장.
홍수 손상은 거의 전적으로 부력비(flotation = 부력/자중)가 좌우한다(데이터 확인: 비정상
전부 flotation>=0.5, IDR/전단 기여 거의 0). 부력은 침수깊이에 비례하므로, 공식 flotation_ratio를
깊이 시계열 형상으로 스케일하면 시점별 등급을 '정확·일관'되게 얻는다(OpenSees 불필요).

  flotation(t) = flotation_peak * depth(t)/peak_depth
  등급: collapse>=1.0 / high_risk>=0.9 / damage>=0.5 / 그 외 normal (홍수 damage_state)
  (B+) 잔류: 시간상 단조 비감소(기초 손상 비가역)

  python code/build_timewise_grades_flood.py --grid 60
  -> datasets/real_flood_1000/structural/flood_timewise_grades.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FLOOD = ROOT / "datasets" / "real_flood_1000"
TS = FLOOD / "depth_timeseries"
OUT = FLOOD / "structural" / "flood_timewise_grades.json"
CLS = ["normal", "damage", "high_risk", "collapse"]
F_DAMAGE, F_HIGH, F_COLLAPSE = 0.5, 0.9, 1.0


def grade_flot(flot):
    g = np.zeros(len(flot), int)
    g[flot >= F_DAMAGE] = 1; g[flot >= F_HIGH] = 2; g[flot >= F_COLLAPSE] = 3
    return g


def onset_min(grade, level, tg):
    idx = np.where(grade >= level)[0]
    return float(tg[idx[0]]) if len(idx) else -1.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--grid", type=int, default=60); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); GRID = a.grid
    lab = {r["scenario_id"]: r for r in json.load((FLOOD / "structural" / "flood_gt_labels.json").open())["scenarios"] if "error" not in r}
    # depth_timeseries 파일명: scenario_001.json  ↔ 라벨 scenario_id 가 동일하다고 가정, 아니면 인덱스 매칭
    ts_files = {p.stem: p for p in TS.glob("scenario_*.json")}
    out = []
    ids = sorted(lab.keys())
    if a.limit: ids = ids[:a.limit]
    miss = 0
    for sid in ids:
        r = lab[sid]
        p = ts_files.get(sid)
        if p is None:
            miss += 1; continue
        d = json.load(p.open())
        dep = np.array(d["depth_m"], float); tm = np.array(d["times_min"], float)
        flot_peak = float(r.get("flotation_ratio", 0.0))
        # 전체 해상도에서 부력·등급 계산(첨두 보존). max(flot_full)=flot_peak 가 되도록 정규화.
        denom = max(dep.max(), 1e-6)
        flot_full = flot_peak * (dep / denom)
        gF_full = grade_flot(flot_full)
        # GRID 빈으로 max-pooling 다운샘플(빈 내 최악 상태 보존)
        edges = np.linspace(0, len(dep), GRID + 1).astype(int)
        tg = np.array([tm[min(edges[k], len(tm) - 1)] for k in range(GRID)])
        depg = np.array([dep[edges[k]:max(edges[k + 1], edges[k] + 1)].max() for k in range(GRID)])
        flot_t = np.array([flot_full[edges[k]:max(edges[k + 1], edges[k] + 1)].max() for k in range(GRID)])
        gF = np.array([gF_full[edges[k]:max(edges[k + 1], edges[k] + 1)].max() for k in range(GRID)], int)
        gRes = np.maximum.accumulate(gF)
        off = int(CLS.index(r.get("gt_risk_level", "normal")))
        out.append({
            "scenario_id": sid, "t_grid_min": [round(float(x), 1) for x in tg],
            "depth_grid_m": [round(float(x), 4) for x in depg],
            "flotation_t": [round(float(x), 4) for x in flot_t],
            "grade_flotation": gF.tolist(), "grade_residual": gRes.tolist(),
            "final_flotation": int(gF.max()), "final_residual": int(gRes.max()),
            "onset_damage_min": onset_min(gRes, 1, tg), "onset_collapse_min": onset_min(gRes, 3, tg),
            "official_final": off,
        })
    from collections import Counter
    agree = np.mean([min(r2["final_residual"], 3) == r2["official_final"] for r2 in out]) if out else 0.0
    dist = Counter(r2["final_residual"] for r2 in out)
    summary = {"n": len(out), "grid": GRID, "missing_ts": miss,
               "final_match_official": round(float(agree), 3),
               "final_residual_dist": {CLS[k]: int(v) for k, v in sorted(dist.items())},
               "note": "grade 0 normal/1 damage/2 high_risk/3 collapse; flotation 임계 0.5/0.9/1.0; residual=단조 비가역"}
    OUT.write_text(json.dumps({"summary": summary, "scenarios": out}, ensure_ascii=False))
    print("홍수 시점별 등급:", summary["n"], "개 | 최종등급 일치율 vs 공식:", summary["final_match_official"])
    print("분포(residual):", summary["final_residual_dist"], "| 누락 시계열:", miss)
    print("saved", OUT)


if __name__ == "__main__":
    main()
