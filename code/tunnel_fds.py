"""터널 화재 FDS(CFD) GT 생성 — 20개, 종방향 환기 터널, 천장 온도 종단 프로파일.
실제 FDS6 엔진으로 직접 GT를 만든다(FDS-only). 동시 4개 병렬, 완료분 건너뜀.
출력: T(x,t) 종단 온도장 + 라이닝 손상등급(peak온도·가열길이).

  python code/tunnel_fds.py --out-dir datasets/tunnel_fds_demo --run --workers 4
  python code/tunnel_fds.py --out-dir datasets/tunnel_fds_demo --label   (라벨/시각화만)
"""
from __future__ import annotations
import argparse, csv, json, math, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np

FDS_LOCAL_BAT = r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"
CLS = ["normal", "damage", "high_risk", "collapse"]
T_DMG, T_HIGH, T_COL = 300.0, 600.0, 1000.0


@dataclass
class TunnelFDS:
    scenario_id: str; length_m: float; width_m: float; height_m: float
    hrr_mw: float; vent_ms: float; fire_pos_m: float; cell_m: float
    rise_s: float; t_end_s: float


def make_scenarios(seed=20):
    rng = np.random.default_rng(seed); out = []
    # 앞 3개: 기준 케이스(연속성), 이후 17개: 무작위
    fixed = [(10.0, 1.0), (30.0, 2.0), (50.0, 3.0)]
    for i in range(1, 21):
        if i <= 3:
            hrr, u = fixed[i - 1]; L = 80.0; H = 6.0; fp = 40.0
        else:
            hrr = float(rng.choice([5, 10, 20, 30, 50, 80, 100]) * rng.uniform(0.85, 1.15))
            u = float(rng.uniform(0.5, 4.0)); L = float(rng.choice([70.0, 80.0, 100.0]))
            H = float(rng.uniform(5.0, 7.0)); fp = float(rng.uniform(0.35, 0.55) * L)
        out.append(TunnelFDS(scenario_id=f"tfds_{i:03d}", length_m=L, width_m=8.0, height_m=round(H, 1),
                             hrr_mw=round(hrr, 1), vent_ms=round(u, 2), fire_pos_m=round(fp, 1),
                             cell_m=0.5, rise_s=60.0, t_end_s=180.0))
    return out


def render_deck(s: TunnelFDS) -> str:
    Lx, Ly, Lz, dx = s.length_m, s.width_m, s.height_m, s.cell_m
    nx, ny, nz = int(round(Lx / dx)), int(round(Ly / dx)), int(round(Lz / dx))
    hrr_kw = s.hrr_mw * 1000.0
    bside = min(0.7 * Ly, max(2.0, math.sqrt(hrr_kw / 1000.0)))
    hrrpua = hrr_kw / (bside ** 2); fx0 = s.fire_pos_m - bside / 2
    L = [f"&HEAD CHID='{s.scenario_id}', TITLE='FDS tunnel fire' /",
         f"&MESH IJK={nx},{ny},{nz}, XB=0.0,{Lx:.1f},0.0,{Ly:.1f},0.0,{Lz:.1f} /",
         f"&TIME T_END={s.t_end_s:.0f} /", "&MISC TMPA=20. /",
         "&REAC FUEL='PROPANE', SOOT_YIELD=0.02 /",
         "&MATL ID='CONCRETE', CONDUCTIVITY=1.6, SPECIFIC_HEAT=0.88, DENSITY=2300., EMISSIVITY=0.9 /",
         "&SURF ID='LINING', MATL_ID='CONCRETE', THICKNESS=0.30, COLOR='GRAY' /",
         f"&SURF ID='SUPPLY', VEL={-abs(s.vent_ms):.2f}, TMP_FRONT=20. /",
         "&VENT MB='XMIN', SURF_ID='SUPPLY' /", "&VENT MB='XMAX', SURF_ID='OPEN' /"]
    for mb in ["YMIN", "YMAX", "ZMIN", "ZMAX"]:
        L.append(f"&VENT MB='{mb}', SURF_ID='LINING' /")
    L += [f"&SURF ID='BURNER', HRRPUA={hrrpua:.1f}, RAMP_Q='fr', COLOR='RED' /",
          "&RAMP ID='fr', T=0.0, F=0.0 /", f"&RAMP ID='fr', T={s.rise_s:.0f}, F=1.0 /",
          f"&RAMP ID='fr', T={s.t_end_s:.0f}, F=1.0 /",
          f"&OBST XB={fx0:.2f},{fx0+bside:.2f},{Ly/2-bside/2:.2f},{Ly/2+bside/2:.2f},0.0,0.4, "
          f"SURF_IDS='BURNER','INERT','INERT' /"]
    zc = Lz * 0.95
    for x in range(5, int(Lx), 5):
        L.append(f"&DEVC ID='Tc_{x:03d}', QUANTITY='TEMPERATURE', XYZ={float(x):.1f},{Ly/2:.1f},{zc:.2f} /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n"


def win_path(p: Path) -> str:
    sp = str(p.resolve())
    return (sp[5].upper() + ":" + sp[6:].replace("/", "\\")) if sp.startswith("/mnt/") else sp


def run_fds(deck_dir: Path, casename: str, timeout_s=3000):
    bat = deck_dir / f"_run_{casename}.bat"
    bat.write_text(f'@echo off\r\ncd /d {win_path(deck_dir)}\r\n'
                   f'call "{FDS_LOCAL_BAT}" -p 1 -o 4 {casename}.fds\r\nexit\r\n')
    try:
        subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=timeout_s,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try: bat.unlink()
        except OSError: pass


def parse_devc(csv_path: Path):
    rows = list(csv.reader(csv_path.open())); names = rows[1]; data = rows[2:]
    times = [float(r[0]) for r in data]; out = {}
    for i, nm in enumerate(names):
        clean = nm.strip().strip('"')
        if clean.startswith("Tc_"):
            out[clean] = [float(r[i]) for r in data]
    return out, times


def grade(peak_T, hot_len, sev_len):
    if peak_T >= T_COL and sev_len >= 10.0:
        return 3
    if peak_T >= T_HIGH:
        return 2
    if peak_T >= T_DMG:
        return 1
    return 0


def label_all(scen, out_dir):
    ts_dir = out_dir / "devc_timeseries"; decks = out_dir / "fds_decks"
    recs = []
    for s in scen:
        dev = decks / f"{s.scenario_id}_devc.csv"
        if not dev.exists():
            continue
        temps, times = parse_devc(dev)
        xs = np.array(sorted(int(k.split("_")[1]) for k in temps))
        T = np.array([temps[f"Tc_{x:03d}"] for x in xs])           # (nx, nt)
        peak_x = T.max(1)                                          # 위치별 시간최대
        peak_T = float(peak_x.max())
        hot_len = float((peak_x >= T_HIGH).sum() * 5.0); sev_len = float((peak_x >= T_COL).sum() * 5.0)
        g = grade(peak_T, hot_len, sev_len)
        json.dump({"scenario_id": s.scenario_id, "times_s": times, "x_m": xs.tolist(),
                   "T_xt": T.T.tolist(), "hrr_mw": s.hrr_mw, "vent_ms": s.vent_ms, "fire_pos_m": s.fire_pos_m},
                  (ts_dir / f"{s.scenario_id}.json").open("w"))
        recs.append({"scenario_id": s.scenario_id, "hrr_mw": s.hrr_mw, "vent_ms": s.vent_ms,
                     "peak_ceiling_temp_c": round(peak_T, 1), "hot_length_m_ge600": round(hot_len, 1),
                     "severe_length_m_ge1000": round(sev_len, 1), "gt_risk_level": CLS[g], "gt_risk_label": g})
    from collections import Counter
    dist = Counter(r["gt_risk_label"] for r in recs)
    (out_dir / "tunnel_fds_gt_labels.json").write_text(json.dumps(
        {"summary": {"n": len(recs), "distribution": {CLS[k]: int(v) for k, v in sorted(dist.items())},
                     "engine": "FDS6 CFD (LES) tunnel, longitudinal vent", "cell_m": 0.5,
                     "note": "FDS-only GT; grade by ceiling peak temp + hot length"},
         "scenarios": recs}, ensure_ascii=False, indent=1))
    for r in recs:
        print(f"  {r['scenario_id']}: HRR{r['hrr_mw']:.0f}MW vent{r['vent_ms']:.1f} -> "
              f"peak {r['peak_ceiling_temp_c']:.0f}C, {r['gt_risk_level']}", flush=True)
    print("분포:", {CLS[k]: int(v) for k, v in sorted(dist.items())}, "| n=", len(recs), flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run", action="store_true"); ap.add_argument("--label", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    decks = args.out_dir / "fds_decks"; ts = args.out_dir / "devc_timeseries"
    decks.mkdir(parents=True, exist_ok=True); ts.mkdir(parents=True, exist_ok=True)
    scen = make_scenarios()
    (args.out_dir / "scenarios.json").write_text(json.dumps([asdict(s) for s in scen], indent=2))
    for s in scen:
        (decks / f"{s.scenario_id}.fds").write_text(render_deck(s))
    print(f"wrote {len(scen)} tunnel FDS decks", flush=True)

    if args.run:
        todo = [s for s in scen if not (decks / f"{s.scenario_id}_devc.csv").exists()]
        print(f"실행 대상 {len(todo)}개 (완료 {len(scen)-len(todo)}개 건너뜀), 동시 {args.workers}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_fds, decks, s.scenario_id): s.scenario_id for s in todo}
            for fu in as_completed(futs):
                sid = futs[fu]; ok = (decks / f"{sid}_devc.csv").exists()
                print(f"  [{'OK' if ok else 'MISS'}] {sid}", flush=True)
    if args.run or args.label:
        label_all(scen, args.out_dir)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
