# -*- coding: utf-8 -*-
"""아치 터널 FDS 슬라이스(.sf) 고해상 시각화:
  (1) 온도 x-z 종단면  (2) 연기 x-z 종단면  (3) 연기 x-y 평면(천장부) — 2D 확산 전방위
  python code/tunnel_fds_sf_viz.py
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
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fds_slice import read_slice
for c in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(c).exists():
        fm.fontManager.addfont(c); plt.rcParams["font.family"] = fm.FontProperties(fname=c).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "tunnel_fds_arch"; DK = D / "fds_decks"
GIF = ROOT / "figures" / "tunnel_fds_smoke"; GIF.mkdir(parents=True, exist_ok=True)
SMOKE = colors.LinearSegmentedColormap.from_list("smoke", ["#FFFFFF", "#9a9a9a", "#111111"])
Lx, Ly = 80.0, 8.0; WALL_H, R = 2.5, 4.0; Lz = WALL_H + R


def render(sid):
    sc = {s["scenario_id"]: s for s in json.load((D / "scenarios.json").open())}[sid]
    Tz = read_slice(DK / f"{sid}_1_1.sf")   # 온도 x-z
    Sz = read_slice(DK / f"{sid}_1_2.sf")   # 연기 x-z
    Sy = read_slice(DK / f"{sid}_1_3.sf")   # 연기 x-y
    nt = min(len(Tz["times"]), len(Sz["times"]), len(Sy["times"]))
    T = Tz["data"][:nt, :, 0, :].transpose(0, 2, 1)        # (nt, nz, nx)
    Sxz = Sz["data"][:nt, :, 0, :].transpose(0, 2, 1)      # (nt, nz, nx)
    Sxy = Sy["data"][:nt, :, :, 0].transpose(0, 2, 1)      # (nt, ny, nx)
    times = Tz["times"][:nt]
    # x-y 평면 슬라이스 높이에서 아치 밖(라이닝) 마스킹
    zslice = (Sy["idx"][4]) * (Lz / (T.shape[1] - 1))      # K index → z(m) 근사
    hw = math.sqrt(max(R ** 2 - (max(zslice, WALL_H) - WALL_H) ** 2, 0.0)); yc = Ly / 2
    ny = Sxy.shape[1]; ygrid = np.linspace(0, Ly, ny)
    wall_mask = (np.abs(ygrid - yc) > hw)
    xf = sc["fire_pos_m"]; u = sc["vent_ms"]
    extZ = [0, Lx, 0, Lz]; extY = [0, Lx, 0, Ly]
    Tn = colors.Normalize(20, max(400, T.max())); Sn = colors.Normalize(0, max(Sxz.max(), Sxy.max(), 1e-9))
    idxs = np.linspace(0, nt - 1, min(48, nt)).astype(int)

    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[5, 0.9], hspace=0.42, wspace=0.05)
    aT = fig.add_subplot(gs[0, 0]); aS = fig.add_subplot(gs[1, 0]); aP = fig.add_subplot(gs[2, 0])
    aC = fig.add_subplot(gs[:, 1])
    # 아치 단면 도식
    th = np.linspace(0, math.pi, 60)
    py = np.concatenate([[0, 0], yc + R * np.cos(th), [Ly]]); pz = np.concatenate([[0, WALL_H], WALL_H + R * np.sin(th), [WALL_H]])
    aC.fill(py, pz, color="white"); aC.plot(py, pz, "k-", lw=1.6); aC.axhline(zslice, color="#888", ls=":", lw=1)
    aC.set_xlim(-0.5, Ly + 0.5); aC.set_ylim(0, Lz + 0.4); aC.set_aspect("equal"); aC.set_xticks([]); aC.set_yticks([])
    aC.set_title("단면\n(마제형)", fontsize=8)
    imT = aT.imshow(T[0], extent=extZ, origin="lower", aspect="auto", cmap="inferno", norm=Tn, interpolation="bilinear")
    imS = aS.imshow(Sxz[0], extent=extZ, origin="lower", aspect="auto", cmap=SMOKE, norm=Sn, interpolation="bilinear")
    Pdata0 = np.ma.array(Sxy[0], mask=np.broadcast_to(wall_mask[:, None], Sxy[0].shape))
    imP = aP.imshow(Pdata0, extent=extY, origin="lower", aspect="auto", cmap=SMOKE, norm=Sn, interpolation="bilinear")
    aP.set_facecolor("#DDDDDD")
    fig.colorbar(imT, ax=aT, fraction=0.04, pad=0.01, label="°C")
    fig.colorbar(imS, ax=aS, fraction=0.04, pad=0.01, label="SOOT")
    fig.colorbar(imP, ax=aP, fraction=0.04, pad=0.01, label="SOOT")
    for ax in (aT, aS, aP): ax.axvline(xf, color="cyan", lw=1.2)
    aT.set_title("① 온도 종단면 T(x,z)", fontsize=10); aT.set_ylabel("z(m)", fontsize=8)
    aS.set_title("② 연기 종단면 S(x,z) — 수직 확산", fontsize=10); aS.set_ylabel("z(m)", fontsize=8)
    aP.set_title(f"③ 연기 평면 S(x,y) @천장 z≈{zslice:.1f}m — 수평 확산", fontsize=10); aP.set_ylabel("y(m)", fontsize=8)
    aP.set_xlabel("터널 위치 x (m)  →  환기 방향", fontsize=9)
    sup = fig.suptitle("", fontsize=12, fontweight="bold")

    def upd(fi):
        ti = idxs[fi]
        imT.set_data(T[ti]); imS.set_data(Sxz[ti])
        imP.set_data(np.ma.array(Sxy[ti], mask=np.broadcast_to(wall_mask[:, None], Sxy[ti].shape)))
        sup.set_text(f"FDS 아치터널 {sid}  HRR{sc['hrr_mw']:.0f}MW·환기{u:.1f}m/s  t={times[ti]:.0f}s  (발화 x={xf:.0f})")
        return imT, imS, imP
    FuncAnimation(fig, upd, frames=len(idxs), blit=False).save(GIF / f"{sid}_full.gif", writer=PillowWriter(fps=6))
    plt.close(fig)
    print(f"GIF: {sid}_full  T_max={T.max():.0f}C  S_max={max(Sxz.max(),Sxy.max()):.4f}", flush=True)


def main():
    for sid in ["arch_001", "arch_002", "arch_003", "arch_004"]:
        render(sid)
    print("saved ->", GIF)


if __name__ == "__main__":
    main()
