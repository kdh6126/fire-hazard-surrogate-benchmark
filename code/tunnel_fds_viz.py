# -*- coding: utf-8 -*-
"""FDS 터널 GT 시각화(종단면 GIF) + 축약(Li-Ingason)모델과의 차이 비교.
  python code/tunnel_fds_viz.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import font_manager as fm
for c in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(c).exists():
        fm.fontManager.addfont(c); plt.rcParams["font.family"] = fm.FontProperties(fname=c).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "tunnel_fds_demo"
GIF = ROOT / "figures" / "tunnel_fds"; GIF.mkdir(parents=True, exist_ok=True)
T0 = 20.0; T_DMG, T_HIGH, T_COL = 300.0, 600.0, 1000.0


def reduced_peak(hrr_mw, H, u):
    """Li-Ingason 축약모델 천장 첨두온도(°C) — FDS와 비교용(캡 없음)."""
    Q = hrr_mw * 1000.0
    dT = 17.5 * Q ** (2 / 3) / H ** (5 / 3)
    if u > 1.0:
        dT *= (1.0 / u) ** 0.35
    return T0 + dT


def render_gif(rec, scen):
    sid = rec["scenario_id"]
    d = json.load((D / "devc_timeseries" / f"{sid}.json").open())
    xs = np.array(d["x_m"], float); ts = np.array(d["times_s"], float)
    Txt = np.array(d["T_xt"])                       # (nt, nx)
    s = next(s for s in scen if s["scenario_id"] == sid)
    L = s["length_m"]; xf = s["fire_pos_m"]; u = s["vent_ms"]
    # 부드러운 x격자 보간
    xg = np.linspace(xs.min(), xs.max(), 120)
    fig, (axt, axl) = plt.subplots(2, 1, figsize=(10, 4.6), gridspec_kw={"height_ratios": [1, 1.1]})
    norm = colors.Normalize(T0, max(400, Txt.max())); cmap = matplotlib.colormaps["inferno"]
    # 시간 다운샘플(최대 36프레임)
    idxs = np.linspace(0, len(ts) - 1, min(36, len(ts))).astype(int)

    def draw(fi):
        ti = idxs[fi]; Tx = np.interp(xg, xs, Txt[ti])
        axt.clear(); axl.clear()
        for k in range(len(xg) - 1):
            axt.add_patch(plt.Rectangle((xg[k], 0), xg[k + 1] - xg[k], 1, color=cmap(norm(Tx[k])), lw=0))
        axt.plot([xf, xf], [0, 1], "c-", lw=2); axt.annotate("발화", (xf, 1.05), ha="center", color="c", fontsize=8)
        axt.annotate("", xy=(L * 0.12, 1.28), xytext=(0, 1.28), arrowprops=dict(arrowstyle="->", color="#1565C0", lw=2))
        axt.text(L * 0.14, 1.24, f"환기 {u:.1f} m/s", color="#1565C0", fontsize=8)
        axt.set_xlim(0, L); axt.set_ylim(0, 1.5); axt.axis("off")
        axt.set_title(f"FDS  {sid}  HRR{s['hrr_mw']:.0f}MW·길이{L:.0f}m  t={ts[ti]:.0f}s  → {rec['gt_risk_level']}",
                      fontsize=10, fontweight="bold")
        axl.plot(xs, Txt[ti], "ko-", lw=1.5, ms=3)
        for thr, cc in [(T_DMG, "#EF6C00"), (T_HIGH, "#C62828"), (T_COL, "#6A1B9A")]:
            axl.axhline(thr, color=cc, ls=":", lw=0.8)
        axl.set_xlim(0, L); axl.set_ylim(0, max(400, Txt.max()) * 1.05)
        axl.set_xlabel("터널 위치 x (m)"); axl.set_ylabel("천장 온도(°C)")
        return []
    FuncAnimation(fig, draw, frames=len(idxs), blit=False).save(GIF / f"{sid}.gif", writer=PillowWriter(fps=6))
    plt.close(fig); print("GIF:", sid, rec["gt_risk_level"], flush=True)


def main():
    lab = json.load((D / "tunnel_fds_gt_labels.json").open())["scenarios"]
    scen = json.load((D / "scenarios.json").open())
    smap = {s["scenario_id"]: s for s in scen}
    # 대표 GIF: 등급별 1개
    by_g = {}
    for r in lab: by_g.setdefault(r["gt_risk_label"], r)
    for g in sorted(by_g, reverse=True):
        render_gif(by_g[g], scen)
    # FDS vs 축약모델 비교
    rows = []
    for r in lab:
        s = smap[r["scenario_id"]]
        red = reduced_peak(s["hrr_mw"], s["height_m"], s["vent_ms"])
        rows.append((r["scenario_id"], s["hrr_mw"], s["vent_ms"], r["peak_ceiling_temp_c"], red))
    fds = np.array([x[3] for x in rows]); redm = np.array([x[4] for x in rows])
    ratio = fds / np.clip(redm, 1, None)
    print("\n[FDS vs 축약(Li-Ingason) 천장 첨두온도]")
    print(f"  평균 비율 FDS/축약 = {ratio.mean():.2f} (중앙 {np.median(ratio):.2f})")
    print(f"  축약모델 평균 절대오차 = {np.abs(fds-redm).mean():.0f} °C")
    fig, ax = plt.subplots(figsize=(6.2, 6))
    GC = {0: "#2E7D32", 1: "#EF6C00", 2: "#C62828", 3: "#6A1B9A"}
    for r, x in zip(lab, rows):
        ax.scatter(x[4], x[3], s=70, color=GC[r["gt_risk_label"]], edgecolors="#333", zorder=3)
    lim = max(fds.max(), redm.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1 (완전일치)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("축약모델(Li-Ingason) 천장 첨두온도 (°C)"); ax.set_ylabel("FDS 천장 첨두온도 (°C)")
    ax.set_title("FDS(정밀) vs 축약모델 — 색=손상등급", fontsize=11, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(GIF / "fds_vs_reduced.png", dpi=120); plt.close(fig)
    print("saved ->", GIF)


if __name__ == "__main__":
    main()
