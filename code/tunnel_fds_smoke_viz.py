# -*- coding: utf-8 -*-
"""아치 터널 FDS — 온도+연기 2D 종단면(x-z) 확산 애니메이션 + 아치 단면 도식.
  python code/tunnel_fds_smoke_viz.py
"""
from __future__ import annotations
import json, math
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
D = ROOT / "datasets" / "tunnel_fds_arch"
GIF = ROOT / "figures" / "tunnel_fds_smoke"; GIF.mkdir(parents=True, exist_ok=True)


def load(sid):
    d = json.load((D / "field_timeseries" / f"{sid}.json").open())
    xs = np.array(d["x_m"], float); zs = np.array(d["z_dm"], float) / 10.0
    ts = np.array(d["times_s"], float)
    nt = len(ts)
    T = np.zeros((nt, len(zs), len(xs))); S = np.zeros_like(T)
    for j, x in enumerate(d["x_m"]):
        for k, z in enumerate(d["z_dm"]):
            T[:, k, j] = d["T"][f"{x}_{z}"]; S[:, k, j] = d["S"][f"{x}_{z}"]
    return d, xs, zs, ts, T, S


def draw_arch(ax, Ly, wall_h, R):
    """y-z 단면에 마제형 아치 윤곽."""
    yc = Ly / 2
    ax.plot([0, 0], [0, wall_h], "k-", lw=2); ax.plot([Ly, Ly], [0, wall_h], "k-", lw=2)
    ax.plot([0, Ly], [0, 0], "k-", lw=2)
    th = np.linspace(0, math.pi, 60)
    ax.plot(yc + R * np.cos(th), wall_h + R * np.sin(th), "k-", lw=2)
    ax.fill_between([0, Ly], [0, 0], [wall_h + R, wall_h + R], color="#EEEEEE", zorder=0)
    poly_y = np.concatenate([[0, 0], yc + R * np.cos(th), [Ly]])
    poly_z = np.concatenate([[0, wall_h], wall_h + R * np.sin(th), [wall_h]])
    ax.fill(poly_y, poly_z, color="white", zorder=1)
    ax.plot(poly_y, poly_z, "k-", lw=1.5, zorder=2)
    ax.set_xlim(-0.5, Ly + 0.5); ax.set_ylim(0, wall_h + R + 0.5); ax.set_aspect("equal")
    ax.set_title("단면(마제형 아치)", fontsize=9); ax.set_xticks([]); ax.set_yticks([])


def render(sid):
    d, xs, zs, ts, T, S = load(sid)
    L = max(xs) + 5; Lz = d["Lz"]; xf = d["fire_pos_m"]; u = d["vent_ms"]
    Ly = 8.0; wall_h = d["wall_h_m"]; R = Ly / 2
    ext = [xs.min(), xs.max(), zs.min(), zs.max()]
    Tn = colors.Normalize(20, max(300, T.max())); Sn = colors.Normalize(0, max(S.max(), 1e-6))
    smoke_cmap = colors.LinearSegmentedColormap.from_list("smoke", ["#FFFFFF", "#888888", "#111111"])
    idxs = np.linspace(0, len(ts) - 1, min(40, len(ts))).astype(int)

    fig = plt.figure(figsize=(12, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 1], hspace=0.35, wspace=0.18)
    axT = fig.add_subplot(gs[0, 0]); axS = fig.add_subplot(gs[1, 0]); axC = fig.add_subplot(gs[:, 1])
    draw_arch(axC, Ly, wall_h, R)
    imT = axT.imshow(T[0], extent=ext, origin="lower", aspect="auto", cmap="inferno", norm=Tn, interpolation="bilinear")
    imS = axS.imshow(S[0], extent=ext, origin="lower", aspect="auto", cmap=smoke_cmap, norm=Sn, interpolation="bilinear")
    fig.colorbar(imT, ax=axT, label="온도(°C)", fraction=0.046, pad=0.01)
    fig.colorbar(imS, ax=axS, label="연기(SOOT 분율)", fraction=0.046, pad=0.01)
    for ax, ttl in [(axT, "온도 종단면 T(x,z)"), (axS, "연기 확산 종단면 S(x,z)")]:
        ax.axvline(xf, color="cyan", lw=1.5); ax.set_ylabel("높이 z (m)", fontsize=8); ax.set_title(ttl, fontsize=10)
    axS.set_xlabel("터널 위치 x (m)  →  환기 방향", fontsize=9)
    sup = fig.suptitle("", fontsize=11, fontweight="bold")

    def upd(fi):
        ti = idxs[fi]
        imT.set_data(T[ti]); imS.set_data(S[ti])
        sup.set_text(f"FDS 아치터널 {sid}  HRR{d['hrr_mw']:.0f}MW·환기{u:.1f}m/s  t={ts[ti]:.0f}s")
        return imT, imS
    FuncAnimation(fig, upd, frames=len(idxs), blit=False).save(GIF / f"{sid}.gif", writer=PillowWriter(fps=6))
    plt.close(fig)
    print("GIF:", sid, f"HRR{d['hrr_mw']:.0f}MW", "smoke_max=%.4f" % S.max(), flush=True)


def main():
    for sid in ["arch_001", "arch_002", "arch_003", "arch_004"]:
        render(sid)
    print("saved ->", GIF)


if __name__ == "__main__":
    main()
