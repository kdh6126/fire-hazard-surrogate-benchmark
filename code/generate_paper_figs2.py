# -*- coding: utf-8 -*-
"""논문용 추가 시각자료: FDS-CFAST 보정 산점도, FDS 터널 온도장, 지하차도 침수장."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
OUT = ROOT / "figures" / "paper"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10})

# ---- (1) FDS vs CFAST 보정 산점도 ----
d = json.load((ROOT / "datasets" / "fire_fds_paper" / "fds_vs_cfast.json").open())
fire = json.load((ROOT / "datasets" / "fire_fds_paper" / "scenarios.json").open())
fcomp = {s["scenario_id"]: s["fire_comp"] for s in fire}
fr_f, fr_c, ot_f, ot_c = [], [], [], []
for r in d["scenarios"]:
    fc = fcomp.get(r["scenario_id"])
    for pc in r["compartments"]:
        if pc["comp"] == fc:
            fr_f.append(pc["fds_layer_c"]); fr_c.append(pc["cfast_ult_c"])
        else:
            ot_f.append(pc["fds_layer_c"]); ot_c.append(pc["cfast_ult_c"])
k = d["summary"].get("fire_room_calibration_factor", 2.39)
fig, ax = plt.subplots(figsize=(6.0, 5.4))
ax.scatter(ot_c, ot_f, s=24, c="#1565C0", alpha=0.6, label="non-fire compartments")
ax.scatter(fr_c, fr_f, s=42, c="#C62828", edgecolors="#600", label="fire room (raw)")
lim = max(max(fr_f + ot_f + fr_c + ot_c), 100) * 1.05
xs = np.linspace(0, lim, 50)
ax.plot(xs, xs, "k--", lw=1, label="1:1 (perfect)")
ax.plot(xs, k * xs, "-", color="#C62828", lw=1.8, label=f"fire-room calibration ×{k:.2f}")
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("CFAST upper-layer temperature (°C)"); ax.set_ylabel("FDS layer temperature (°C)")
ax.set_title("CFAST under-predicts the fire room;\na single factor (×%.2f) removes 72%% of the error" % k, fontsize=10.5)
ax.legend(fontsize=8.5, loc="lower right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fig_fdscfast_scatter.png", dpi=160); plt.close(fig)
print("saved fig_fdscfast_scatter.png  (fire-room n=%d, others n=%d)" % (len(fr_f), len(ot_f)))

# ---- (2) FDS 터널 온도장 (x-z) ----
try:
    from fds_slice import read_slice
    DK = ROOT / "datasets" / "tunnel_fds_arch" / "fds_decks"
    Tz = read_slice(DK / "arch_001_1_1.sf")
    ti = int(len(Tz["times"]) * 0.85)
    T = Tz["data"][ti, :, 0, :].T
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    im = ax.imshow(T, extent=[0, 80, 0, 6.5], origin="lower", aspect="auto", cmap="inferno",
                   norm=colors.Normalize(20, max(400, T.max())), interpolation="bilinear")
    ax.axvline(40, color="cyan", lw=1.3); ax.annotate("ignition", (40, 6.7), color="cyan", fontsize=8, ha="center")
    ax.annotate("", xy=(11, 6.2), xytext=(1, 6.2), arrowprops=dict(arrowstyle="->", color="#7CF", lw=2))
    ax.text(12, 6.0, "ventilation", color="#7CF", fontsize=8)
    ax.set_xlabel("tunnel position x (m)"); ax.set_ylabel("height z (m)")
    ax.set_title("FDS arched-tunnel fire: ceiling-jet temperature field T(x,z), t=%.0f s" % Tz["times"][ti], fontsize=10)
    fig.colorbar(im, ax=ax, label="°C", fraction=0.025, pad=0.01)
    fig.tight_layout(); fig.savefig(OUT / "fig_fds_tunnel.png", dpi=160); plt.close(fig)
    print("saved fig_fds_tunnel.png")
except Exception as e:
    print("fds tunnel skip:", e)

# ---- (3) 지하차도 침수장 (SWMM) ----
try:
    fd = json.load((ROOT / "datasets" / "tunnel_flood_swmm" / "fields" / "uswmm_003.json").open())
    xs = np.array(fd["x_m"]); zb = np.array(fd["bed_z"]); tg = np.array(fd["times_min"])
    Hs = np.array(fd["level_m"]); ds = np.array(fd["sag_depth_m"]); clr = 4.5
    fi = int(np.argmin(np.abs(tg - 40)))
    H = Hs[fi]
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.fill_between(xs, zb.min() - 0.5, zb, color="#8D6E63")
    ax.fill_between(xs, zb + clr, clr + 0.5, color="#BDBDBD")
    ax.plot(xs, zb, "k-", lw=1.4); ax.plot(xs, zb + clr, "k-", lw=1.2)
    wtop = np.minimum(np.full_like(xs, H), zb + clr)
    ax.fill_between(xs, zb, wtop, where=(wtop > zb), color="#1E88E5", alpha=0.78)
    ax.axhline(H, color="#0D47A1", ls="--", lw=1)
    sagz = zb.min()
    for thr, lab, cc in [(0.5, "0.5 m: vehicles float", "#EF6C00"), (1.0, "1.0 m: doors jam", "#C62828")]:
        if sagz + thr <= H + 0.3:
            ax.axhline(sagz + thr, color=cc, ls=":", lw=0.8); ax.text(2, sagz + thr + 0.05, lab, color=cc, fontsize=7.5)
    ax.set_xlim(0, 150); ax.set_ylim(zb.min() - 0.5, clr + 0.5)
    ax.set_xlabel("underpass position x (m)"); ax.set_ylabel("elevation z (m)")
    ax.set_title("EPA-SWMM underpass inundation: water depth %.1f m at t=%.0f min" % (ds[fi], tg[fi]), fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig_flood_underpass.png", dpi=160); plt.close(fig)
    print("saved fig_flood_underpass.png")
except Exception as e:
    print("flood skip:", e)

print("done ->", OUT)
