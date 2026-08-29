# -*- coding: utf-8 -*-
"""터널 화재 축약 시뮬레이션 (10개 예시) + 종단면 시각화.
원리: Li & Ingason 터널 최고천장온도 상관식 + Ingason 종방향 지수감쇠 → T(x,t) 종단 온도장.
구조: 콘크리트 라이닝 첨두온도·가열길이 → EC2 기반 손상등급(박리·용량손실).
  python code/tunnel_fire_sim.py            (생성 + GIF)
  -> datasets/tunnel_fire_demo/{scenarios.json, fields/*.json, tunnel_gt_labels.json}
  -> figures/tunnel/*.gif
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import font_manager as fm
for c in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(c).exists():
        fm.fontManager.addfont(c); plt.rcParams["font.family"] = fm.FontProperties(fname=c).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "tunnel_fire_demo"; (OUT / "fields").mkdir(parents=True, exist_ok=True)
GIF = ROOT / "figures" / "tunnel"; GIF.mkdir(parents=True, exist_ok=True)
T0 = 20.0
CLS = ["normal", "damage", "high_risk", "collapse"]
# 손상 임계(라이닝): 박리/균열 300, 용량손실 600, 붕괴위험 1000 (+ 가열길이 게이트)
T_DMG, T_HIGH, T_COL = 300.0, 600.0, 1000.0


def make_scenarios(n=10, seed=7):
    rng = np.random.default_rng(seed); out = []
    for i in range(1, n + 1):
        L = rng.uniform(200, 800)              # 터널 길이(m)
        H = rng.uniform(5.0, 8.0)              # 터널 높이(m)
        W = rng.uniform(8.0, 14.0)             # 폭(m)
        hrr = rng.choice([5, 20, 30, 50, 100]) * rng.uniform(0.8, 1.2)  # 최대 HRR(MW): 승용5~버스30~트럭100
        u = rng.uniform(0.5, 4.0)              # 종방향 환기풍속(m/s)
        x_f = rng.uniform(0.3, 0.7) * L        # 발화 위치(m)
        rise = rng.uniform(120, 360); plateau = rng.uniform(600, 1500); decay = rng.uniform(300, 900)
        out.append({"scenario_id": f"tunnel_{i:03d}", "length_m": round(L, 1), "height_m": round(H, 2),
                    "width_m": round(W, 2), "hrr_peak_mw": round(float(hrr), 1), "vent_velocity_ms": round(u, 2),
                    "fire_pos_m": round(x_f, 1), "rise_s": round(rise), "plateau_s": round(plateau),
                    "decay_s": round(decay), "sim_time_s": 2400})
    return out


def hrr_curve(s, t):
    """시간별 HRR(kW). 성장(t^2)→최성기→감쇠."""
    pk = s["hrr_peak_mw"] * 1000.0; r, p, d = s["rise_s"], s["plateau_s"], s["decay_s"]
    if t <= r: return pk * (t / r) ** 2
    if t <= r + p: return pk
    if t <= r + p + d: return pk * max(0.0, 1 - (t - r - p) / d)
    return 0.0


def max_ceiling_excess(Q_kw, H, u):
    """Li & Ingason 기반 최고 천장 초과온도(°C). 저환기=환기무관, 고환기=냉각."""
    dT_low = 17.5 * Q_kw ** (2 / 3) / H ** (5 / 3)         # region I (Li-Ingason)
    uc = 1.0                                               # region 경계(근사)
    if u > uc:
        dT = dT_low * (uc / u) ** 0.35                     # region II: 환기로 냉각
    else:
        dT = dT_low
    return min(dT, 1350.0)


def temp_field(s, xs, t):
    """종방향 온도분포 T(x) (°C) at time t. 비대칭(하류 길게, 상류 backlayering 짧게)."""
    Q = hrr_curve(s, t)
    if Q < 1.0: return np.full_like(xs, T0)
    dTmax = max_ceiling_excess(Q, s["height_m"], s["vent_velocity_ms"])
    u = s["vent_velocity_ms"]; H = s["height_m"]
    x_peak = s["fire_pos_m"] + min(s["length_m"] * 0.1, 4.0 * u)     # 환기로 첨두 하류 이동
    Ld = H * (15.0 + 3.0 * u)                                        # 하류 감쇠길이(환기로 길어짐)
    Lu = H * 8.0 * np.exp(-0.5 * u)                                  # 상류 backlayering(환기로 짧아짐)
    dT = np.where(xs >= x_peak, dTmax * np.exp(-(xs - x_peak) / Ld),
                  dTmax * np.exp(-(x_peak - xs) / max(Lu, 1.0)))
    return T0 + dT


def grade(peak_T, hot_len, sim_len):
    """라이닝 손상등급. 붕괴는 1000°C 이상이 상당 길이(>15% or >40m)일 때."""
    frac = hot_len / max(sim_len, 1e-6)
    if peak_T >= T_COL and (hot_len >= 40 or frac >= 0.15):
        return 3
    if peak_T >= T_HIGH:
        return 2
    if peak_T >= T_DMG:
        return 1
    return 0


def simulate(s):
    L = s["length_m"]; nx = 120; xs = np.linspace(0, L, nx)
    nt = 60; ts = np.linspace(0, s["sim_time_s"], nt)
    field = np.array([temp_field(s, xs, t) for t in ts])   # (nt, nx)
    peak_x = field.max(0)                                   # 위치별 시간최대
    peak_T = float(peak_x.max())
    hot_len = float((peak_x >= T_HIGH).sum() / nx * L)      # ≥600°C 길이(m)
    sev_len = float((peak_x >= T_COL).sum() / nx * L)
    g = grade(peak_T, hot_len, L)
    rec = {"scenario_id": s["scenario_id"], "peak_lining_temp_c": round(peak_T, 1),
           "hot_length_m_ge600": round(hot_len, 1), "severe_length_m_ge1000": round(sev_len, 1),
           "gt_risk_level": CLS[g], "gt_risk_label": g}
    fld = {"scenario_id": s["scenario_id"], "x_m": [round(float(x), 1) for x in xs],
           "times_s": [round(float(t), 1) for t in ts], "T_xt": [[round(float(v), 1) for v in row] for row in field]}
    return rec, fld, (xs, ts, field)


def render_gif(s, sim):
    xs, ts, field = sim; L = s["length_m"]
    fig, (axt, axl) = plt.subplots(2, 1, figsize=(10, 4.6), gridspec_kw={"height_ratios": [1, 1.1]})
    cmap = cm.get_cmap("inferno"); norm = colors.Normalize(T0, max(400, field.max()))
    xf = s["fire_pos_m"]

    def draw(fi):
        axt.clear(); axl.clear()
        Tx = field[fi]
        # 위: 터널 종단면(높이 한 줄을 온도색으로)
        for k in range(len(xs) - 1):
            axt.add_patch(plt.Rectangle((xs[k], 0), xs[k + 1] - xs[k], 1, color=cmap(norm(Tx[k])), lw=0))
        axt.plot([xf, xf], [0, 1], "c-", lw=2)                       # 발화 위치
        axt.annotate("발화", (xf, 1.05), ha="center", color="c", fontsize=8)
        u = s["vent_velocity_ms"]
        axt.annotate("", xy=(L * 0.12, 1.25), xytext=(0, 1.25), arrowprops=dict(arrowstyle="->", color="#1565C0", lw=2))
        axt.text(L * 0.14, 1.22, f"환기 {u:.1f} m/s", color="#1565C0", fontsize=8)
        axt.set_xlim(0, L); axt.set_ylim(0, 1.5); axt.axis("off")
        axt.set_title(f"{s['scenario_id']}  길이{L:.0f}m·높이{s['height_m']:.1f}m·HRR{s['hrr_peak_mw']:.0f}MW  "
                      f"t={ts[fi]:.0f}s", fontsize=10, fontweight="bold")
        # 아래: T(x) 라인
        axl.plot(xs, Tx, "k-", lw=2)
        axl.axhline(T_DMG, color="#EF6C00", ls=":", lw=0.8); axl.axhline(T_HIGH, color="#C62828", ls=":", lw=0.8)
        axl.axhline(T_COL, color="#6A1B9A", ls=":", lw=0.8)
        axl.set_xlim(0, L); axl.set_ylim(0, max(400, field.max()) * 1.05)
        axl.set_xlabel("터널 위치 x (m)"); axl.set_ylabel("라이닝 온도(°C)")
        return []
    anim = FuncAnimation(fig, draw, frames=len(ts), blit=False)
    anim.save(GIF / f"{s['scenario_id']}.gif", writer=PillowWriter(fps=6)); plt.close(fig)


def main():
    scen = make_scenarios(10)
    (OUT / "scenarios.json").write_text(json.dumps(scen, ensure_ascii=False, indent=1))
    recs = []
    from collections import Counter
    for s in scen:
        rec, fld, sim = simulate(s)
        (OUT / "fields" / f"{s['scenario_id']}.json").write_text(json.dumps(fld, ensure_ascii=False))
        recs.append(rec)
        print(f"  {s['scenario_id']}: HRR{s['hrr_peak_mw']:.0f}MW vent{s['vent_velocity_ms']:.1f} "
              f"-> peak{rec['peak_lining_temp_c']:.0f}°C, {rec['gt_risk_level']}")
    dist = Counter(r["gt_risk_label"] for r in recs)
    (OUT / "tunnel_gt_labels.json").write_text(json.dumps(
        {"summary": {"n": len(recs), "distribution": {CLS[k]: int(v) for k, v in sorted(dist.items())},
                     "engine": "Li-Ingason tunnel correlation -> lining damage",
                     "validation": "Li & Ingason (2011) max ceiling temp; Ingason longitudinal decay"},
         "scenarios": recs}, ensure_ascii=False, indent=1))
    print("분포:", {CLS[k]: int(v) for k, v in sorted(dist.items())})
    # 대표 GIF 3개(등급 다양)
    by_g = {}
    for s, r in zip(scen, recs): by_g.setdefault(r["gt_risk_label"], s)
    for g in sorted(by_g, reverse=True):
        _, _, sim = simulate(by_g[g]); render_gif(by_g[g], sim); print("GIF:", by_g[g]["scenario_id"], CLS[g])
    print("saved ->", OUT, "/", GIF)


if __name__ == "__main__":
    main()
