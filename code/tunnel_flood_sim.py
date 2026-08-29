# -*- coding: utf-8 -*-
"""지하차도(터널) 침수 시뮬레이션 — 침수상황(수위/침수심)을 보여줌 (구조해석 아님).
원리: 적당한 강우 → 지표유출이 새그(저지대)로 유입 → 배수펌프 용량 초과 → 물이 차오름.
      질량수지 dV/dt = Q_in(t) - Q_pump,  수평 수면 H(t),  침수심 h(x,t)=max(0, H - 하상z_b(x)).
  python code/tunnel_flood_sim.py   -> datasets/tunnel_flood_demo/ + figures/tunnel_flood/*.gif
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import font_manager as fm
for c in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(c).exists():
        fm.fontManager.addfont(c); plt.rcParams["font.family"] = fm.FontProperties(fname=c).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "tunnel_flood_demo"; (OUT / "fields").mkdir(parents=True, exist_ok=True)
GIF = ROOT / "figures" / "tunnel_flood"; GIF.mkdir(parents=True, exist_ok=True)
DANGER = {0.5: ("차량 부유", "#EF6C00"), 1.0: ("문 개방 불가", "#C62828"), 2.0: ("완전 침수", "#6A1B9A")}


def make_scenarios(seed=3):
    rng = np.random.default_rng(seed); out = []
    # 침수가 '일어날만한' 조건: 강우 적당(40~70), 유역 크고(도심 집수), 펌프 제한
    base = [(45, 90000, 0.30), (55, 120000, 0.35), (65, 110000, 0.25), (50, 150000, 0.40), (60, 130000, 0.30)]
    for i, (rain, A, pump) in enumerate(base, 1):
        out.append({"scenario_id": f"uflood_{i:03d}", "length_m": 150.0, "width_m": 8.0,
                    "clearance_m": 4.5, "sag_depth_m": round(float(rng.uniform(3.5, 4.5)), 1),
                    "rain_peak_mmhr": rain, "rain_duration_min": 60, "catchment_m2": A,
                    "runoff_coeff": 0.75, "pump_capacity_m3s": pump, "sim_time_min": 120})
    return out


def bed_profile(s, xs):
    """지하차도 새그(V자형): 포털(양끝)=0, 중앙 바닥=-sag_depth. 저류가 적어 빨리 차오름."""
    u = np.abs(2 * xs / s["length_m"] - 1.0)
    return -s["sag_depth_m"] * (1 - u)             # 중앙 -sag_depth, 양끝 0 (선형 V)


def rain_inflow(s, t_min):
    """삼각형 강우 → 유출 유입량 Q_in(m^3/s). 적당한 강우."""
    d = s["rain_duration_min"]; pk = s["rain_peak_mmhr"]
    if t_min <= d / 2:
        i = pk * (t_min / (d / 2))
    elif t_min <= d:
        i = pk * (1 - (t_min - d / 2) / (d / 2))
    else:
        i = 0.0
    i_ms = i / 1000.0 / 3600.0                     # mm/hr -> m/s
    return s["runoff_coeff"] * i_ms * s["catchment_m2"]


def simulate(s):
    L, W = s["length_m"], s["width_m"]
    xs = np.linspace(0, L, 200); zb = bed_profile(s, xs); dx = xs[1] - xs[0]
    # 저류곡선 V(H)
    Hgrid = np.linspace(zb.min(), s["clearance_m"], 400)
    Vgrid = np.array([W * np.sum(np.maximum(Hh - zb, 0.0)) * dx for Hh in Hgrid])
    nt = 121; ts = np.linspace(0, s["sim_time_min"], nt) * 60.0  # s
    dt = ts[1] - ts[0]
    V = 0.0; Hs, depth = [], []
    for t in ts:
        qin = rain_inflow(s, t / 60.0)
        qpump = s["pump_capacity_m3s"] if V > 1.0 else 0.0
        V = max(0.0, V + (qin - qpump) * dt)
        H = float(np.interp(V, Vgrid, Hgrid))
        Hs.append(H); depth.append(np.maximum(H - zb, 0.0))
    Hs = np.array(Hs); depth = np.array(depth)
    max_sag_depth = float(depth[:, len(xs) // 2].max())
    def t_reach(thr):
        d = depth[:, len(xs) // 2]; idx = np.where(d >= thr)[0]
        return float(ts[idx[0]] / 60.0) if len(idx) else -1.0
    rec = {"scenario_id": s["scenario_id"], "rain_peak_mmhr": s["rain_peak_mmhr"],
           "catchment_m2": s["catchment_m2"], "pump_m3s": s["pump_capacity_m3s"],
           "max_sag_depth_m": round(max_sag_depth, 2), "max_water_level_m": round(float(Hs.max()), 2),
           "t_to_0.5m_min": round(t_reach(0.5), 1), "t_to_1m_min": round(t_reach(1.0), 1),
           "flooded": bool(max_sag_depth >= 0.5)}
    fld = {"scenario_id": s["scenario_id"], "x_m": xs.round(1).tolist(), "bed_z": zb.round(3).tolist(),
           "times_s": ts.round(1).tolist(), "level_m": Hs.round(3).tolist(),
           "depth_xt": depth.round(3).tolist()}
    return rec, fld, (xs, zb, ts, Hs, depth)


def render_gif(s, sim):
    xs, zb, ts, Hs, depth = sim; L = s["length_m"]; clr = s["clearance_m"]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    zmin = zb.min() - 0.5; zmax = clr + 0.5

    def draw(fi):
        ax.clear()
        H = Hs[fi]; d_sag = depth[fi, len(xs) // 2]
        # 지반(하상 아래) / 천장
        ax.fill_between(xs, zmin, zb, color="#8D6E63", zorder=1)            # 지반
        ax.fill_between(xs, zb + clr, zmax, color="#BDBDBD", zorder=1)      # 상부 구조(천장)
        ax.plot(xs, zb, "k-", lw=1.5, zorder=3); ax.plot(xs, zb + clr, "k-", lw=1.2, zorder=3)
        # 물 (하상~수위, 천장 이하)
        wtop = np.minimum(np.full_like(xs, H), zb + clr)
        ax.fill_between(xs, zb, wtop, where=(wtop > zb), color="#1E88E5", alpha=0.75, zorder=2)
        ax.axhline(H, color="#0D47A1", lw=1, ls="--", zorder=4) if H > zb.min() else None
        # 위험 수심선(새그 기준)
        sagz = zb.min()
        for thr, (lab, cc) in DANGER.items():
            if sagz + thr <= H + 0.3:
                ax.axhline(sagz + thr, color=cc, lw=0.8, ls=":", zorder=4)
                ax.text(L * 0.01, sagz + thr + 0.05, f"{thr:.1f}m {lab}", color=cc, fontsize=7)
        qin = rain_inflow(s, ts[fi] / 60.0)
        ax.set_xlim(0, L); ax.set_ylim(zmin, zmax)
        ax.set_xlabel("지하차도 위치 x (m)"); ax.set_ylabel("표고 z (m)")
        ax.set_title(f"{s['scenario_id']} 지하차도 침수  강우첨두{s['rain_peak_mmhr']}mm/hr·펌프{s['pump_capacity_m3s']}㎥/s\n"
                     f"t={ts[fi]/60:.0f}분  유입{qin:.2f}㎥/s  새그침수심 {d_sag:.2f}m  수위 {H:.2f}m",
                     fontsize=10, fontweight="bold")
        return []
    FuncAnimation(fig, draw, frames=len(ts), blit=False).save(GIF / f"{s['scenario_id']}.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


def main():
    scen = make_scenarios()
    (OUT / "scenarios.json").write_text(json.dumps(scen, ensure_ascii=False, indent=1))
    recs = []
    for s in scen:
        rec, fld, sim = simulate(s)
        (OUT / "fields" / f"{s['scenario_id']}.json").write_text(json.dumps(fld, ensure_ascii=False))
        recs.append(rec)
        render_gif(s, sim)
        print(f"  {s['scenario_id']}: 강우{s['rain_peak_mmhr']}mm/hr 유역{s['catchment_m2']}㎡ 펌프{s['pump_capacity_m3s']} "
              f"-> 새그침수 {rec['max_sag_depth_m']:.1f}m (0.5m도달 {rec['t_to_0.5m_min']}분, 1m {rec['t_to_1m_min']}분)", flush=True)
    (OUT / "tunnel_flood_labels.json").write_text(json.dumps(
        {"summary": {"n": len(recs), "engine": "rainfall->runoff->sag ponding (mass balance, level-pool)",
                     "note": "지하차도 새그 침수; 침수심=수위-하상. 구조해석 아님(침수상황 전용)"},
         "scenarios": recs}, ensure_ascii=False, indent=1))
    print("saved ->", OUT, "/", GIF)


if __name__ == "__main__":
    main()
