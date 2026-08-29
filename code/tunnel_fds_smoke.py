"""아치(마제형) 터널 FDS + 연기(soot)·온도 2D 종단면 장 — 대표 데모 + 시각화.
- 단면: 사각 하부 + 반원 아치(직교격자 계단식 OBST로 근사)
- 출력: (x,z) 격자 디바이스로 온도 T(x,z,t) + 연기농도 S(x,z,t)
  python code/tunnel_fds_smoke.py --run
  python code/tunnel_fds_smoke.py --viz   (시각화만)
"""
from __future__ import annotations
import argparse, csv, json, math, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

FDS_LOCAL_BAT = r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "tunnel_fds_arch"
DECKS = D / "fds_decks"; TS = D / "field_timeseries"
ZLEV = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]      # 디바이스 높이(m)


def make_demo(n=20):
    # 앞 4개: 기준(연속성), 이후 무작위
    fixed = [(99.0, 1.0, 80.0, 40.0), (50.0, 2.0, 80.0, 40.0), (30.0, 1.5, 80.0, 40.0), (15.0, 3.0, 80.0, 40.0)]
    rng = np.random.default_rng(30); out = []
    for i in range(1, n + 1):
        if i <= len(fixed):
            hrr, u, Lx, fp = fixed[i - 1]
        else:
            hrr = float(rng.choice([5, 10, 20, 30, 50, 80, 100]) * rng.uniform(0.85, 1.15))
            u = float(rng.uniform(0.5, 4.0)); Lx = float(rng.choice([70.0, 80.0, 100.0]))
            fp = float(rng.uniform(0.35, 0.55) * Lx)
        out.append({"scenario_id": f"arch_{i:03d}", "length_m": Lx, "width_m": 8.0,
                    "wall_h_m": 2.5, "hrr_mw": round(hrr, 1), "vent_ms": round(u, 2),
                    "fire_pos_m": round(fp, 1), "cell_m": 0.5, "rise_s": 60.0, "t_end_s": 180.0})
    return out


CLS = ["normal", "damage", "high_risk", "collapse"]


def grade_from_field(T):
    """천장부(z=45,55) 디바이스 시간최대 → 등급."""
    ceil = [v for (x, z), v in T.items() if z >= 45]
    peak = max((max(s) for s in ceil), default=20.0)
    hot = sum(1 for (x, z), v in T.items() if z >= 45 and max(v) >= 600.0) * 5.0
    sev = sum(1 for (x, z), v in T.items() if z >= 45 and max(v) >= 1000.0) * 5.0
    if peak >= 1000.0 and sev >= 10.0: g = 3
    elif peak >= 600.0: g = 2
    elif peak >= 300.0: g = 1
    else: g = 0
    return peak, hot, sev, g


def render_deck(s):
    Lx, Ly, dx = s["length_m"], s["width_m"], s["cell_m"]
    R = Ly / 2.0; zs = s["wall_h_m"]; Lz = zs + R          # 크라운=천장
    yc = Ly / 2.0
    nx, ny, nz = int(round(Lx / dx)), int(round(Ly / dx)), int(round(Lz / dx))
    hrr_kw = s["hrr_mw"] * 1000.0
    bside = min(0.7 * Ly, max(2.0, math.sqrt(hrr_kw / 1000.0)))
    hrrpua = hrr_kw / (bside ** 2); fx0 = s["fire_pos_m"] - bside / 2
    L = [f"&HEAD CHID='{s['scenario_id']}', TITLE='FDS arched tunnel + smoke' /",
         f"&MESH IJK={nx},{ny},{nz}, XB=0.0,{Lx:.1f},0.0,{Ly:.1f},0.0,{Lz:.2f} /",
         f"&TIME T_END={s['t_end_s']:.0f} /", "&MISC TMPA=20. /",
         "&REAC FUEL='PROPANE', SOOT_YIELD=0.05 /",
         "&MATL ID='CONCRETE', CONDUCTIVITY=1.6, SPECIFIC_HEAT=0.88, DENSITY=2300., EMISSIVITY=0.9 /",
         "&SURF ID='LINING', MATL_ID='CONCRETE', THICKNESS=0.30, COLOR='GRAY' /",
         f"&SURF ID='SUPPLY', VEL={-abs(s['vent_ms']):.2f}, TMP_FRONT=20. /",
         "&VENT MB='XMIN', SURF_ID='SUPPLY' /", "&VENT MB='XMAX', SURF_ID='OPEN' /",
         "&VENT MB='ZMIN', SURF_ID='LINING' /"]
    # 아치 단면: 스프링라인(zs) 위쪽 모서리를 라이닝으로 채워 반원 아치 근사(계단식)
    nb = int(round((Lz - zs) / dx))
    for b in range(nb):
        zlo = zs + b * dx; zhi = min(zlo + dx, Lz); zc = (zlo + zhi) / 2
        hw = math.sqrt(max(R ** 2 - (zc - zs) ** 2, 0.0))
        le = yc - hw; re = yc + hw
        if le > dx / 2:
            L.append(f"&OBST XB=0.0,{Lx:.1f},0.0,{le:.2f},{zlo:.2f},{zhi:.2f}, SURF_ID='LINING' /")
        if re < Ly - dx / 2:
            L.append(f"&OBST XB=0.0,{Lx:.1f},{re:.2f},{Ly:.1f},{zlo:.2f},{zhi:.2f}, SURF_ID='LINING' /")
    # 화원
    L += [f"&SURF ID='BURNER', HRRPUA={hrrpua:.1f}, RAMP_Q='fr', COLOR='RED' /",
          "&RAMP ID='fr', T=0.0, F=0.0 /", f"&RAMP ID='fr', T={s['rise_s']:.0f}, F=1.0 /",
          f"&RAMP ID='fr', T={s['t_end_s']:.0f}, F=1.0 /",
          f"&OBST XB={fx0:.2f},{fx0+bside:.2f},{yc-bside/2:.2f},{yc+bside/2:.2f},0.0,0.4, "
          f"SURF_IDS='BURNER','INERT','INERT' /"]
    # 스모크뷰용 슬라이스: 중앙 수직면(x-z) + 천장부 수평면(x-y). 연기=SOOT 질량분율
    L += [f"&SLCF PBY={yc:.1f}, QUANTITY='TEMPERATURE' /",
          f"&SLCF PBY={yc:.1f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /",
          f"&SLCF PBZ={zs + R*0.6:.2f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /"]
    # (x,z) 격자 디바이스: 온도 + 연기농도(SOOT 질량분율) (중앙면 y=yc)
    for x in range(5, int(Lx), 5):
        for z in ZLEV:
            if z > Lz: continue
            L.append(f"&DEVC ID='T_{x:03d}_{int(z*10):02d}', QUANTITY='TEMPERATURE', XYZ={float(x):.1f},{yc:.1f},{z:.1f} /")
            L.append(f"&DEVC ID='S_{x:03d}_{int(z*10):02d}', QUANTITY='MASS FRACTION', SPEC_ID='SOOT', XYZ={float(x):.1f},{yc:.1f},{z:.1f} /")
    L.append("&TAIL /")
    return "\n".join(L) + "\n", Lz


def win_path(p: Path) -> str:
    sp = str(p.resolve())
    return (sp[5].upper() + ":" + sp[6:].replace("/", "\\")) if sp.startswith("/mnt/") else sp


def run_fds(casename, timeout_s=3000):
    bat = DECKS / f"_run_{casename}.bat"
    bat.write_text(f'@echo off\r\ncd /d {win_path(DECKS)}\r\n'
                   f'call "{FDS_LOCAL_BAT}" -p 1 -o 4 {casename}.fds\r\nexit\r\n')
    try:
        subprocess.run(["cmd.exe", "/c", win_path(bat)], timeout=timeout_s,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try: bat.unlink()
        except OSError: pass


def parse_grid(csv_path):
    rows = list(csv.reader(csv_path.open())); names = rows[1]; data = rows[2:]
    times = [float(r[0]) for r in data]
    T, S = {}, {}
    for i, nm in enumerate(names):
        c = nm.strip().strip('"')
        if c.startswith("T_"):
            _, x, z = c.split("_"); T[(int(x), int(z))] = [float(r[i]) for r in data]
        elif c.startswith("S_"):
            _, x, z = c.split("_"); S[(int(x), int(z))] = [float(r[i]) for r in data]
    return times, T, S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true")
    ap.add_argument("--viz", action="store_true"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    DECKS.mkdir(parents=True, exist_ok=True); TS.mkdir(parents=True, exist_ok=True)
    scen = make_demo(); meta = {}
    for s in scen:
        deck, Lz = render_deck(s); meta[s["scenario_id"]] = Lz
        (DECKS / f"{s['scenario_id']}.fds").write_text(deck)
    (D / "scenarios.json").write_text(json.dumps(scen, indent=2))
    print(f"wrote {len(scen)} arched-tunnel decks (Lz={meta})", flush=True)
    if a.run:
        todo = [s for s in scen if not (DECKS / f"{s['scenario_id']}_devc.csv").exists()]
        print(f"실행 {len(todo)}개 동시 {a.workers}", flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(run_fds, s["scenario_id"]): s["scenario_id"] for s in todo}
            for fu in as_completed(futs):
                sid = futs[fu]; print(f"  [{'OK' if (DECKS/f'{sid}_devc.csv').exists() else 'MISS'}] {sid}", flush=True)
    if a.run or a.viz:
        recs = []
        for s in scen:
            dev = DECKS / f"{s['scenario_id']}_devc.csv"
            if not dev.exists(): continue
            times, T, S = parse_grid(dev)
            xs = sorted(set(k[0] for k in T)); zs = sorted(set(k[1] for k in T))
            json.dump({"scenario_id": s["scenario_id"], "times_s": times, "x_m": xs, "z_dm": zs,
                       "Lz": meta[s["scenario_id"]], "hrr_mw": s["hrr_mw"], "vent_ms": s["vent_ms"],
                       "fire_pos_m": s["fire_pos_m"], "wall_h_m": s["wall_h_m"],
                       "T": {f"{x}_{z}": T[(x, z)] for (x, z) in T}, "S": {f"{x}_{z}": S[(x, z)] for (x, z) in S}},
                      (TS / f"{s['scenario_id']}.json").open("w"))
            peak, hot, sev, g = grade_from_field(T)
            recs.append({"scenario_id": s["scenario_id"], "hrr_mw": s["hrr_mw"], "vent_ms": s["vent_ms"],
                         "peak_ceiling_temp_c": round(peak, 1), "hot_length_m_ge600": round(hot, 1),
                         "gt_risk_level": CLS[g], "gt_risk_label": g})
            print(f"  {s['scenario_id']}: HRR{s['hrr_mw']:.0f}MW vent{s['vent_ms']:.1f} -> peak{peak:.0f}C {CLS[g]}", flush=True)
        from collections import Counter
        dist = Counter(r["gt_risk_label"] for r in recs)
        (D / "tunnel_fds_arch_gt_labels.json").write_text(json.dumps(
            {"summary": {"n": len(recs), "distribution": {CLS[k]: int(v) for k, v in sorted(dist.items())},
                         "engine": "FDS6 CFD arched tunnel (horseshoe), longitudinal vent + smoke field", "cell_m": 0.5},
             "scenarios": recs}, ensure_ascii=False, indent=1))
        print("분포:", {CLS[k]: int(v) for k, v in sorted(dist.items())}, "n=", len(recs), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
