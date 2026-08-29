# -*- coding: utf-8 -*-
"""교량 강수(하천 범람) 축약 시뮬레이션 (10개 예시).
원리: 강우→하천 유량 수문곡선 → Manning으로 수심·유속 → HEC-18 교각 세굴 + 항력/바닥판 침수
      → 교각 기초 세굴비·전단 → 손상등급. (홍수=부력지배와 대비: 교량=세굴지배)
  python code/bridge_flood_sim.py
  -> datasets/bridge_flood_demo/{scenarios.json, series/*.json, bridge_gt_labels.json}
  -> figures/bridge/bridge_summary.png
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for c in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(c).exists():
        fm.fontManager.addfont(c); plt.rcParams["font.family"] = fm.FontProperties(fname=c).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "bridge_flood_demo"; (OUT / "series").mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figures" / "bridge"; FIG.mkdir(parents=True, exist_ok=True)
G = 9.81; RHO = 1000.0
CLS = ["normal", "damage", "high_risk", "collapse"]


def make_scenarios(n=10, seed=11):
    rng = np.random.default_rng(seed); out = []
    for i in range(1, n + 1):
        B = rng.uniform(30, 120)               # 하천 폭(m)
        S = rng.uniform(0.0008, 0.006)         # 하상 경사
        n_man = rng.uniform(0.025, 0.045)      # Manning 조도
        a = rng.uniform(1.0, 2.5)              # 교각 폭(m)
        shape = rng.choice(["round", "square"])
        D_emb = rng.uniform(2.5, 6.0)          # 기초 근입깊이(m)
        deck_clear = rng.uniform(2.0, 7.0)     # 하상~바닥판 높이(m)
        Qpeak = rng.uniform(150, 2500)         # 첨두 유량(m^3/s)
        rise = rng.uniform(60, 240); fall = rng.uniform(180, 600)  # 수문곡선(분)
        out.append({"scenario_id": f"bridge_{i:03d}", "channel_width_m": round(B, 1), "bed_slope": round(S, 4),
                    "manning_n": round(n_man, 3), "pier_width_m": round(a, 2), "pier_shape": shape,
                    "embedment_m": round(D_emb, 2), "deck_clearance_m": round(deck_clear, 2),
                    "peak_discharge_m3s": round(Qpeak), "rise_min": round(rise), "fall_min": round(fall),
                    "sim_time_min": 720})
    return out


def normal_depth(Q, B, S, n):
    """직사각 수로 Manning으로 수심 y(m) (이분법)."""
    if Q <= 0: return 0.0
    lo, hi = 1e-3, 30.0
    for _ in range(60):
        y = 0.5 * (lo + hi); A = B * y; R = A / (B + 2 * y)
        Qc = (1.0 / n) * A * R ** (2 / 3) * S ** 0.5
        if Qc < Q: lo = y
        else: hi = y
    return 0.5 * (lo + hi)


def hydrograph(s, t_min):
    """첨두 유량 기준 상승-하강 수문곡선(m^3/s)."""
    r, f = s["rise_min"], s["fall_min"]; pk = s["peak_discharge_m3s"]
    if t_min <= r: return pk * (t_min / r)
    if t_min <= r + f: return pk * max(0.05, 1 - (t_min - r) / f)
    return pk * 0.05


def hec18_scour(y, v, a, shape):
    """HEC-18 국부세굴 깊이(m). y_s/y = 2.0 K1 K2 (a/y)^0.65 Fr^0.43."""
    if y <= 1e-3: return 0.0
    Fr = v / np.sqrt(G * y); K1 = 1.1 if shape == "square" else 1.0
    return 2.0 * y * K1 * (a / y) ** 0.65 * Fr ** 0.43


def simulate(s):
    nt = 73; ts = np.linspace(0, s["sim_time_min"], nt)
    B, S, n = s["channel_width_m"], s["bed_slope"], s["manning_n"]
    a, shape, D = s["pier_width_m"], s["pier_shape"], s["embedment_m"]
    Cd = 1.4 if shape == "square" else 0.7
    Vc = 0.17 * np.sqrt(24.0) * (a * 1000) * (0.9 * a * 1000)        # 전단용량(N), ACI 318 MPa·mm
    depth, vel, scour, force, dsub = [], [], [], [], []
    ys_max = 0.0
    for t in ts:
        Q = hydrograph(s, t); y = normal_depth(Q, B, S, n)
        Aflow = B * y; v = Q / max(Aflow, 1e-6)
        ys = hec18_scour(y, v, a, shape); ys_max = max(ys_max, ys)       # 세굴 누적(비가역)
        F = 0.5 * Cd * RHO * v ** 2 * a * y
        depth.append(y); vel.append(v); scour.append(ys_max); force.append(F)
        dsub.append(1 if y >= s["deck_clearance_m"] else 0)
    depth, vel, scour, force, dsub = map(np.array, (depth, vel, scour, force, dsub))
    scour_ratio = float(scour.max() / D)
    shear_dcr = float(force.max() / Vc)
    submerged = bool(dsub.max())
    Fr_pk = float(vel.max() / np.sqrt(G * max(depth.max(), 1e-3)))
    # 등급(세굴 지배 + 바닥판 침수)
    if scour_ratio >= 1.0 or shear_dcr >= 1.5 or (submerged and Fr_pk > 0.8):
        g = 3
    elif scour_ratio >= 0.7 or submerged or shear_dcr >= 1.0:
        g = 2
    elif scour_ratio >= 0.4 or shear_dcr >= 0.7:
        g = 1
    else:
        g = 0
    rec = {"scenario_id": s["scenario_id"], "peak_depth_m": round(float(depth.max()), 2),
           "peak_velocity_ms": round(float(vel.max()), 2), "max_scour_depth_m": round(float(scour.max()), 2),
           "scour_ratio": round(scour_ratio, 3), "max_shear_dcr": round(shear_dcr, 3),
           "deck_submerged": submerged, "peak_froude": round(Fr_pk, 2), "gt_risk_level": CLS[g], "gt_risk_label": g}
    ser = {"scenario_id": s["scenario_id"], "times_min": [round(float(t), 1) for t in ts],
           "depth_m": [round(float(x), 3) for x in depth], "velocity_ms": [round(float(x), 3) for x in vel],
           "scour_m": [round(float(x), 3) for x in scour]}
    return rec, ser


def main():
    scen = make_scenarios(10)
    (OUT / "scenarios.json").write_text(json.dumps(scen, ensure_ascii=False, indent=1))
    recs = []
    from collections import Counter
    for s in scen:
        rec, ser = simulate(s)
        (OUT / "series" / f"{s['scenario_id']}.json").write_text(json.dumps(ser, ensure_ascii=False))
        recs.append(rec)
        print(f"  {s['scenario_id']}: Q{s['peak_discharge_m3s']}m3/s 교각{s['pier_width_m']}m "
              f"-> 수심{rec['peak_depth_m']:.1f}m 유속{rec['peak_velocity_ms']:.1f} 세굴{rec['max_scour_depth_m']:.1f}m "
              f"(비{rec['scour_ratio']:.2f}) {rec['gt_risk_level']}")
    dist = Counter(r["gt_risk_label"] for r in recs)
    (OUT / "bridge_gt_labels.json").write_text(json.dumps(
        {"summary": {"n": len(recs), "distribution": {CLS[k]: int(v) for k, v in sorted(dist.items())},
                     "engine": "rainfall->Manning->HEC-18 scour + drag -> pier damage",
                     "validation": "HEC-18 (FHWA) pier scour; Manning open-channel; ACI 318 shear"},
         "scenarios": recs}, ensure_ascii=False, indent=1))
    print("분포:", {CLS[k]: int(v) for k, v in sorted(dist.items())})
    # 요약 그림: 세굴비/전단DCR vs 등급 + 한 시나리오 시계열
    GC = {0: "#2E7D32", 1: "#EF6C00", 2: "#C62828", 3: "#6A1B9A"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for r in recs:
        ax1.scatter(r["scour_ratio"], r["max_shear_dcr"], s=90, color=GC[r["gt_risk_label"]],
                    edgecolors="#333", zorder=3)
        ax1.annotate(r["scenario_id"].split("_")[1], (r["scour_ratio"], r["max_shear_dcr"]),
                     fontsize=7, ha="center", va="center")
    ax1.axvline(1.0, color="#6A1B9A", ls=":", lw=1); ax1.axvline(0.7, color="#C62828", ls=":", lw=1)
    ax1.axvline(0.4, color="#EF6C00", ls=":", lw=1)
    ax1.set_xlabel("세굴비 (세굴깊이/근입깊이)"); ax1.set_ylabel("교각 전단 DCR")
    ax1.set_title("교량 손상: 세굴 지배 (색=등급)", fontsize=11, fontweight="bold"); ax1.grid(alpha=0.3)
    # 대표 시계열(가장 심한 것)
    worst = max(scen, key=lambda s: simulate(s)[0]["scour_ratio"]); _, ser = simulate(worst)
    tm = np.array(ser["times_min"])
    ax2.plot(tm, ser["depth_m"], "b-", lw=2, label="수심(m)")
    ax2.plot(tm, ser["scour_m"], color="#6A1B9A", lw=2, label="누적 세굴(m)")
    ax2.plot(tm, ser["velocity_ms"], "g--", lw=1.5, label="유속(m/s)")
    ax2.set_xlabel("시간(분)"); ax2.set_title(f"{worst['scenario_id']} 시계열", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "bridge_summary.png", dpi=120); plt.close(fig)
    print("saved ->", OUT, "/", FIG / "bridge_summary.png")


if __name__ == "__main__":
    main()
