# -*- coding: utf-8 -*-
"""노출 기반 손상 그림: (1) 같은 가스 peak라도 노출시간에 따라 부재온도가 갈림,
(2) 가스 peak vs 부재 peak 산점(색=300C 이상 노출시간), 등급경계 표시."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pinn"))
from exposure_labels import member_temperature, fire_curve, MEMBERS, T_DAMAGE, T_HIGH
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)
FIRE = ROOT / "datasets" / "real_fire_1000"
plt.rcParams.update({"font.size": 11})
m = MEMBERS["steel_col"]

# ---- (1) concept: same gas peak, different exposure ----
t = np.linspace(0, 3600, 360)
peak = 650.0
# short hot spike vs sustained burn, same peak
short = 20 + (peak - 20) * np.exp(-((t - 600) / 180.0) ** 2)
longf = 20 + (peak - 20) * np.clip(np.minimum((t / 300.0), np.maximum(0, 1 - (t - 1800) / 1500.0)), 0, 1)
Tm_s = member_temperature(short, t, m); Tm_l = member_temperature(longf, t, m)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(t / 60, short, color="#C62828", lw=1.6, ls="--", label="gas — short spike")
ax.plot(t / 60, longf, color="#1565C0", lw=1.6, ls="--", label="gas — sustained burn")
ax.plot(t / 60, Tm_s, color="#C62828", lw=2.4, label=f"member — short (peak {Tm_s.max():.0f}°C)")
ax.plot(t / 60, Tm_l, color="#1565C0", lw=2.4, label=f"member — sustained (peak {Tm_l.max():.0f}°C)")
ax.axhline(T_DAMAGE, color="#EF6C00", ls=":", lw=1); ax.axhline(T_HIGH, color="#8E24AA", ls=":", lw=1)
ax.text(58, T_DAMAGE + 8, "damage 300°C", fontsize=8, color="#EF6C00", ha="right")
ax.text(58, T_HIGH + 8, "high-risk 600°C", fontsize=8, color="#8E24AA", ha="right")
ax.set_xlabel("time (min)"); ax.set_ylabel("temperature (°C)")
ax.set_title("Same gas peak (650°C), different exposure:\nmember temperature (and damage grade) diverge", fontsize=10.5)
ax.legend(fontsize=8, loc="center right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fig_exposure_concept.png", dpi=160); plt.close(fig)
print("saved fig_exposure_concept.png")

# ---- (2) scatter gas peak vs member peak over the corpus ----
scen = json.load((FIRE / "scenarios.json").open()); scen = scen if isinstance(scen, list) else list(scen.values())
gp, mp, expo = [], [], []
for s in scen[:1000]:
    Tg, tt = fire_curve(s["scenario_id"], s)
    if Tg is None or len(tt) < 5 or Tg.max() < 60:
        continue
    Tm = member_temperature(Tg, tt, m)
    gp.append(Tg.max()); mp.append(Tm.max())
    expo.append(float(np.sum((Tg[:-1] >= T_DAMAGE) * np.diff(tt)) / 60.0))
gp = np.array(gp); mp = np.array(mp); expo = np.array(expo)
fig, ax = plt.subplots(figsize=(7.0, 4.8))
sc = ax.scatter(gp, mp, c=np.clip(expo, 0, 30), cmap="viridis", s=22, edgecolors="none", alpha=0.85)
ax.plot([0, 900], [0, 900], color="#888", ls="--", lw=1, label="member = gas (instant equilibrium)")
for thr, c, lb in [(T_DAMAGE, "#EF6C00", "300°C"), (T_HIGH, "#8E24AA", "600°C")]:
    ax.axhline(thr, color=c, ls=":", lw=1); ax.axvline(thr, color=c, ls=":", lw=0.8)
cb = fig.colorbar(sc); cb.set_label("gas exposure above 300°C (min)")
ax.set_xlim(0, 900); ax.set_ylim(0, 900)
ax.set_xlabel("gas peak temperature (°C)"); ax.set_ylabel("member peak temperature (°C)")
ax.set_title("Peak gas temperature over-states member demand;\nmember peak is set by exposure time, not the instantaneous gas peak", fontsize=10)
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "fig_exposure_scatter.png", dpi=160); plt.close(fig)
print("saved fig_exposure_scatter.png  (n=%d)" % len(gp))
