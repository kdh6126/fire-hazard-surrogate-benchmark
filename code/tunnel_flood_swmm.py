# -*- coding: utf-8 -*-
"""지하차도(터널) 침수 — 진짜 시뮬레이터 EPA-SWMM(pyswmm)로.
지하차도 새그(저지대)를 STORAGE 노드(V형 저류곡선)로, 강우→유출 소집수구역에서 유입,
제한된 배수관(펌프 대체)으로 배수. DYNWAVE 라우팅으로 수위 depth(t) 계산 → 공간 침수심 h(x,t).
  python code/tunnel_flood_swmm.py   -> datasets/tunnel_flood_swmm/ + figures/tunnel_flood_swmm/*.gif
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from pyswmm import Simulation, Nodes
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import font_manager as fm
for c in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(c).exists():
        fm.fontManager.addfont(c); plt.rcParams["font.family"] = fm.FontProperties(fname=c).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "tunnel_flood_swmm"; (OUT / "swmm_inputs").mkdir(parents=True, exist_ok=True)
(OUT / "fields").mkdir(parents=True, exist_ok=True)
GIF = ROOT / "figures" / "tunnel_flood_swmm"; GIF.mkdir(parents=True, exist_ok=True)
DANGER = {0.5: ("차량 부유", "#EF6C00"), 1.0: ("문 개방 불가", "#C62828"), 2.0: ("완전 침수", "#6A1B9A")}


def make_scenarios(seed=3):
    rng = np.random.default_rng(seed); out = []
    base = [(45, 90000, 0.22), (55, 120000, 0.26), (65, 110000, 0.20), (50, 150000, 0.28), (60, 130000, 0.24)]
    for i, (rain, A, outd) in enumerate(base, 1):
        out.append({"scenario_id": f"uswmm_{i:03d}", "length_m": 150.0, "width_m": 8.0,
                    "clearance_m": 4.5, "sag_depth_m": round(float(rng.uniform(3.5, 4.5)), 1),
                    "rain_peak_mmhr": rain, "rain_duration_min": 60, "catchment_m2": A,
                    "imperv_pct": 75.0, "curve_number": 85.0, "outlet_diam_m": outd, "sim_time_min": 120})
    return out


def bed_profile(s, xs):
    u = np.abs(2 * xs / s["length_m"] - 1.0)
    return -s["sag_depth_m"] * (1 - u)             # V형: 중앙 -sag_depth, 양끝 0


def hyetograph(s, dt=5.0):
    """삼각형 강우(mm/hr), dt분 간격."""
    d = s["rain_duration_min"]; pk = s["rain_peak_mmhr"]; out = []
    t = 0.0
    while t <= d:
        i = pk * (t / (d / 2)) if t <= d / 2 else pk * (1 - (t - d / 2) / (d / 2))
        out.append(max(i, 0.0)); t += dt
    return out


def swmm_storage_curve(W, L, sag):
    """V형 새그 저류곡선: 깊이 d에서 수면적 A=W*L*min(d,sag)/sag (sag 이상 평평)."""
    rows = []
    for d in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]:
        A = max(2.0, W * L * min(d, sag) / sag)
        rows.append(f"SAGCURVE  Storage  {d:.2f}  {A:.1f}" if d == 0.0 else f"SAGCURVE  {d:.2f}  {A:.1f}")
    return rows


def write_deck(s, path):
    L, W, sag = s["length_m"], s["width_m"], s["sag_depth_m"]
    area_ha = s["catchment_m2"] / 10000.0; width_m = np.sqrt(s["catchment_m2"])
    hy = hyetograph(s); ts = []
    for k, inten in enumerate(hy):
        tmin = k * 5
        ts.append(f"STORM  {tmin//60}:{tmin%60:02d}  {inten:.3f}")
    ts.append(f"STORM  {len(hy)*5//60}:{len(hy)*5%60:02d}  0.0")
    deck = f"""[TITLE]
{s['scenario_id']} underpass flood (SWMM)

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         CURVE_NUMBER
FLOW_ROUTING         DYNWAVE
START_DATE           01/01/2024
START_TIME           00:00:00
END_DATE             01/01/2024
END_TIME             04:00:00
REPORT_STEP          00:01:00
WET_STEP             00:01:00
DRY_STEP             00:05:00
ROUTING_STEP         0:00:10
ALLOW_PONDING        YES

[RAINGAGES]
RG1  INTENSITY  0:05  1.0  TIMESERIES STORM

[SUBCATCHMENTS]
S1  RG1  SAG  {area_ha:.4f}  {s['imperv_pct']:.1f}  {width_m:.1f}  1.0  0

[SUBAREAS]
S1  0.011  0.10  1.5  5.0  25  OUTLET

[INFILTRATION]
S1  {s['curve_number']:.1f}  0.5  7

[CURVES]
;;Name Type  Depth(m) Area(m2)  ... (V형 새그: A(d)=W*L*d/sag, sag 이상은 W*L)
{chr(10).join(swmm_storage_curve(W, L, sag))}

[STORAGE]
;;Name Elev MaxDepth Init Shape Curve
SAG  0  {sag+1.5:.1f}  0  TABULAR  SAGCURVE

[OUTFALLS]
OUT  -1.0  FREE

[CONDUITS]
C1  SAG  OUT  30  0.013  0  0

[XSECTIONS]
C1  CIRCULAR  {s['outlet_diam_m']:.3f}  0  0  0  1

[TIMESERIES]
{chr(10).join(ts)}

[REPORT]
INPUT      NO
NODES SAG
"""
    path.write_text(deck)


def run_swmm(inp):
    times, depth = [], []
    with Simulation(str(inp)) as sim:
        sag = Nodes(sim)["SAG"]; t0 = None
        for _ in sim:
            now = sim.current_time
            if t0 is None: t0 = now
            times.append((now - t0).total_seconds() / 60.0)
            depth.append(sag.depth)                 # m, 새그 수심 = 침수심(새그 바닥 기준)
    return np.array(times), np.array(depth)


def render_gif(s, xs, zb, tg, Hs, depth):
    L = s["length_m"]; clr = s["clearance_m"]; zmin = zb.min() - 0.5; zmax = clr + 0.5
    fig, ax = plt.subplots(figsize=(11, 4.4))

    def draw(fi):
        ax.clear(); H = Hs[fi]; d_sag = depth[fi, len(xs) // 2]
        ax.fill_between(xs, zmin, zb, color="#8D6E63"); ax.fill_between(xs, zb + clr, zmax, color="#BDBDBD")
        ax.plot(xs, zb, "k-", lw=1.5); ax.plot(xs, zb + clr, "k-", lw=1.2)
        wtop = np.minimum(np.full_like(xs, H), zb + clr)
        ax.fill_between(xs, zb, wtop, where=(wtop > zb), color="#1E88E5", alpha=0.78)
        if H > zb.min(): ax.axhline(H, color="#0D47A1", lw=1, ls="--")
        sagz = zb.min()
        for thr, (lab, cc) in DANGER.items():
            if sagz + thr <= H + 0.3:
                ax.axhline(sagz + thr, color=cc, lw=0.8, ls=":"); ax.text(L * 0.01, sagz + thr + 0.05, f"{thr:.1f}m {lab}", color=cc, fontsize=7)
        ax.set_xlim(0, L); ax.set_ylim(zmin, zmax); ax.set_xlabel("지하차도 위치 x (m)"); ax.set_ylabel("표고 z (m)")
        ax.set_title(f"[EPA-SWMM] {s['scenario_id']} 지하차도 침수  강우첨두{s['rain_peak_mmhr']}mm/hr\n"
                     f"t={tg[fi]:.0f}분  새그침수심 {d_sag:.2f}m  수위 {H:.2f}m", fontsize=10, fontweight="bold")
        return []
    FuncAnimation(fig, draw, frames=len(tg), blit=False).save(GIF / f"{s['scenario_id']}.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


def main():
    scen = make_scenarios()
    (OUT / "scenarios.json").write_text(json.dumps(scen, ensure_ascii=False, indent=1))
    recs = []
    for s in scen:
        inp = OUT / "swmm_inputs" / f"{s['scenario_id']}.inp"
        write_deck(s, inp)
        t_sw, d_sw = run_swmm(inp)
        # 균일 격자(2분)로 리샘플
        tg = np.arange(0, s["sim_time_min"] + 1, 2.0)
        dsag = np.interp(tg, t_sw, d_sw)             # 새그 수심(바닥 기준)
        xs = np.linspace(0, s["length_m"], 200); zb = bed_profile(s, xs)
        Hs = zb.min() + dsag                         # 절대 수위 = 새그바닥 + 수심
        depth = np.maximum(Hs[:, None] - zb[None, :], 0.0)
        msag = float(dsag.max())
        def treach(thr):
            idx = np.where(dsag >= thr)[0]; return float(tg[idx[0]]) if len(idx) else -1.0
        rec = {"scenario_id": s["scenario_id"], "rain_peak_mmhr": s["rain_peak_mmhr"], "catchment_m2": s["catchment_m2"],
               "max_sag_depth_m": round(msag, 2), "t_to_0.5m_min": treach(0.5), "t_to_1m_min": treach(1.0),
               "flooded": bool(msag >= 0.5), "engine": "EPA-SWMM (pyswmm) DYNWAVE"}
        recs.append(rec)
        json.dump({"scenario_id": s["scenario_id"], "x_m": xs.round(1).tolist(), "bed_z": zb.round(3).tolist(),
                   "times_min": tg.round(1).tolist(), "level_m": Hs.round(3).tolist(),
                   "sag_depth_m": dsag.round(3).tolist()}, (OUT / "fields" / f"{s['scenario_id']}.json").open("w"))
        render_gif(s, xs, zb, tg, Hs, depth)
        print(f"  {s['scenario_id']}: 강우{s['rain_peak_mmhr']}mm/hr 유역{s['catchment_m2']}㎡ -> "
              f"새그침수 {msag:.2f}m (0.5m {treach(0.5)}분, 1m {treach(1.0)}분) [SWMM]", flush=True)
    (OUT / "tunnel_flood_swmm_labels.json").write_text(json.dumps(
        {"summary": {"n": len(recs), "engine": "EPA-SWMM (pyswmm) DYNWAVE — 새그 STORAGE 노드 + 유출 유입 + 제한배수",
                     "note": "지하차도 침수상황(수위/침수심). 진짜 SWMM 엔진."}, "scenarios": recs}, ensure_ascii=False, indent=1))
    print("saved ->", OUT, "/", GIF)


if __name__ == "__main__":
    main()
