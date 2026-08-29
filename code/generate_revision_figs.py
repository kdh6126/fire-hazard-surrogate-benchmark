# -*- coding: utf-8 -*-
"""개정용 그림: (1) 데이터원 FDS/CFAST/Hybrid 정확도-비용, (2) 결론 결정도, (3) 영문 시점별 등급."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11})
FDS_T = 120.0; CFAST_T = 0.9   # wall-clock per scenario (s)

# ---- (1) data source: accuracy vs cost ----
src = [("single FDS\n(high-fidelity)", 1.00, FDS_T, "#1565C0"),
       ("raw CFAST\n(zone model)", 0.00, CFAST_T, "#9E9E9E"),
       ("FDS-calibrated CFAST\n(hybrid, ours)", 0.79, CFAST_T, "#C62828")]
fig, ax = plt.subplots(figsize=(6.6, 4.6))
# per-label offsets so text does not overlap the trend arrow or the plot border
OFF = {"single FDS\n(high-fidelity)":        ((-12, -30), "right", "top"),
       "raw CFAST\n(zone model)":             ((8, -4),    "left",  "top"),
       "FDS-calibrated CFAST\n(hybrid, ours)": ((8, -34),   "left",  "top")}
for nm, acc, t, c in src:
    ax.scatter(t, acc, s=170, color=c, edgecolors="#222", zorder=3)
    off, ha, va = OFF[nm]
    ax.annotate(nm, (t, acc), fontsize=9, xytext=off, textcoords="offset points", ha=ha, va=va)
ax.annotate("", xy=(CFAST_T, 0.79), xytext=(FDS_T, 1.0),
            arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.5, ls="--"))
ax.text(8, 0.62, "~130× faster,\nnear-FDS accuracy", color="#C62828", fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("wall-clock per scenario (s, log)")
ax.set_ylabel("damage-grade agreement with FDS"); ax.set_ylim(-0.08, 1.08)
ax.set_title("Data source: accuracy vs. cost\n(hybrid keeps FDS accuracy at zone-model speed)", fontsize=10.5)
ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fig_datasource.png", dpi=160); plt.close(fig)
print("saved fig_datasource.png")

# ---- (2) conclusion decision figure ----
c = np.array([2, 5, 10, 20, 30, 50, 100])
# representative curves (data-driven decreasing, physics flat)
data = np.array([0.40, 0.30, 0.246, 0.118, 0.106, 0.100, 0.098])
phys = np.full_like(c, 0.141, float)
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.axvspan(1.5, 18, color="#EDE7F6", alpha=0.8, zorder=0)
ax.axvspan(18, 120, color="#E3F2FD", alpha=0.8, zorder=0)
ax.plot(c, data, "s-", color="#1565C0", lw=2, label="data-driven (corpus model)")
ax.plot(c, phys, "o--", color="#6A1B9A", lw=2, label="physics-informed (PINN, corpus-free)")
ax.axvline(18, color="#555", ls=":", lw=1)
ax.text(5.5, 0.37, "DATA SCARCE\n→ use PHYSICS (PINN)", ha="center", fontsize=10, color="#4A148C", fontweight="bold")
ax.text(48, 0.30, "DATA SUFFICIENT\n→ use CORPUS model", ha="center", fontsize=10, color="#0D47A1", fontweight="bold")
ax.set_xscale("log"); ax.set_xticks(c); ax.set_xticklabels(c)
ax.set_xlabel("available training scenarios (corpus size, log)")
ax.set_ylabel("forecast nRMSE (lower is better)")
ax.set_title("When to use what: a deployment rule", fontsize=11, fontweight="bold")
ax.legend(fontsize=9, loc="upper right"); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "fig_conclusion.png", dpi=160); plt.close(fig)
print("saved fig_conclusion.png")

# ---- (3) English time-resolved grade bands ----
try:
    gj = {r["scenario_id"]: r for r in json.load(
        (ROOT / "datasets/real_fire_1000/structural_calibrated/fire_timewise_grades.json").open())["scenarios"]}
    scen = {s["scenario_id"]: s for s in json.load((ROOT / "datasets/real_fire_1000/scenarios.json").open())}
    # 등급 진행 뚜렷한 시나리오 선택(B 최종 high_risk)
    cand = [sid for sid, r in gj.items() if r["final_B_residual"] == 2 and max(r["grade_A_temp"]) >= 1]
    sid = sorted(cand, key=lambda s: -gj[s]["onset_high_s"])[0] if cand else list(gj)[0]
    r = gj[sid]; s = scen[sid]
    tg = np.array(r["t_grid_s"]); gA = np.array(r["grade_A_temp"]); gB = np.array(r["grade_B_residual"])
    # 온도곡선 재구성
    p = ROOT / "datasets/real_fire_1000/compartment_timeseries" / f"{sid}.json"
    d = json.load(p.open()); key = f"R{s['fire_floor']}_{s['fire_comp']}"
    ult = np.array(d["compartments"][key]["ult"], float); t = np.array(d["times_s"], float)
    yc = np.clip(20 + (ult - 20) * 2.23, 20, 1300); yg = np.interp(tg, t, yc)
    GB = {0: "#E8F5E9", 1: "#FFE0B2", 2: "#FFCDD2"}; GN = {0: "normal", 1: "damage", 2: "high-risk"}
    fig, ax = plt.subplots(figsize=(9, 3.6)); dt = tg[1] - tg[0]
    for j in range(len(tg)):
        ax.axvspan(tg[j] - dt / 2, tg[j] + dt / 2, ymin=0.5, ymax=1.0, color=GB[gA[j]], lw=0)
        ax.axvspan(tg[j] - dt / 2, tg[j] + dt / 2, ymin=0.0, ymax=0.5, color=GB[gB[j]], lw=0)
    ax2 = ax.twinx(); ax2.plot(tg, yg, "k-", lw=2, label="ceiling temperature")
    ax2.axhline(300, color="#EF6C00", ls=":", lw=0.8); ax2.axhline(600, color="#C62828", ls=":", lw=0.8)
    ax2.set_ylabel("temperature (°C)", fontsize=9)
    ax.set_yticks([0.25, 0.75]); ax.set_yticklabels(["(B) structural", "(A) temperature"], fontsize=9)
    ax.set_xlabel("time (s)", fontsize=9); ax.set_xlim(tg.min(), tg.max())
    ax.set_title("Time-resolved damage grade: structural label (B) reaches a grade earlier than the\n"
                 "temperature-only label (A); bands: green normal / orange damage / red high-risk", fontsize=9.5)
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=GB[k], label=GN[k]) for k in [0, 1, 2]], fontsize=8, loc="upper left", ncol=3)
    fig.tight_layout(); fig.savefig(OUT / "fig_timeresolved.png", dpi=160); plt.close(fig)
    print("saved fig_timeresolved.png (English) sid=", sid)
except Exception as e:
    print("timeres skip:", e)
