# -*- coding: utf-8 -*-
"""④ 아치 터널 FDS 연기 3D 시각화 — 두 직교 슬라이스(x-z 중앙면, x-y 천장면)를
3D 터널 박스에 배치 + 아치 윤곽. (Smokeview 헤드리스 렌더 불가 → 동일 FDS 데이터의 3D 합성)
  python code/tunnel_fds_3d_viz.py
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
DK = ROOT / "datasets" / "tunnel_fds_arch" / "fds_decks"
GIF = ROOT / "figures" / "tunnel_fds_smoke"; GIF.mkdir(parents=True, exist_ok=True)
SMOKE = colors.LinearSegmentedColormap.from_list("smoke", ["#FFFFFF", "#999999", "#222222"])
Ly = 8.0; WALL_H, R = 2.5, 4.0; Lz = WALL_H + R


def render(sid="arch_001"):
    sc = {s["scenario_id"]: s for s in json.load((ROOT / "datasets/tunnel_fds_arch/scenarios.json").open())}[sid]
    Sz = read_slice(DK / f"{sid}_1_2.sf")   # 연기 x-z
    Sy = read_slice(DK / f"{sid}_1_3.sf")   # 연기 x-y
    nt = min(len(Sz["times"]), len(Sy["times"]))
    Sxz = Sz["data"][:nt, :, 0, :]          # (nt, nx, nz)
    Sxy = Sy["data"][:nt, :, :, 0]          # (nt, nx, ny)
    times = Sz["times"][:nt]
    Lx = sc["length_m"]; xf = sc["fire_pos_m"]; u = sc["vent_ms"]; yc = Ly / 2
    nx = Sxz.shape[1]; nz = Sxz.shape[2]; ny = Sxy.shape[2]
    xs = np.linspace(0, Lx, nx); zs = np.linspace(0, Lz, nz); ys = np.linspace(0, Ly, ny)
    vmax = max(Sxz.max(), Sxy.max(), 1e-9); norm = colors.Normalize(0, vmax)
    # 천장 슬라이스 z 위치
    zce = Sy["idx"][4] * (Lz / (nz - 1))
    idxs = np.linspace(0, nt - 1, 30).astype(int)
    # 메쉬(다운샘플)
    sx = max(1, nx // 80)
    Xz, Zz = np.meshgrid(xs[::sx], zs)               # x-z 평면 격자 (nz, nx')
    Xy, Yy = np.meshgrid(xs[::sx], ys)               # x-y 평면 격자 (ny, nx')

    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_subplot(111, projection="3d")

    def arch_wire():
        th = np.linspace(0, math.pi, 30)
        ay = yc + R * np.cos(th); az = WALL_H + R * np.sin(th)
        for x0 in [0, Lx]:
            ax.plot([x0] * len(th), ay, az, color="#444", lw=1)
            ax.plot([x0, x0], [0, 0], [0, WALL_H], color="#444", lw=1)
            ax.plot([x0, x0], [Ly, Ly], [0, WALL_H], color="#444", lw=1)
            ax.plot([x0, x0], [0, Ly], [0, 0], color="#444", lw=1)
        ax.plot([0, Lx], [yc, yc], [Lz, Lz], color="#888", lw=0.8)

    def draw(fi):
        ax.clear(); ti = idxs[fi]
        # x-z 중앙면 (y=yc)
        fz = SMOKE(norm(Sxz[ti, ::sx, :].T))         # (nz, nx')
        ax.plot_surface(Xz, np.full_like(Xz, yc), Zz, facecolors=fz, shade=False, alpha=0.85,
                        rstride=1, cstride=1, linewidth=0, antialiased=False)
        # x-y 천장면 (z=zce)
        fy = SMOKE(norm(Sxy[ti, ::sx, :].T))         # (ny, nx')
        ax.plot_surface(Xy, Yy, np.full_like(Xy, zce), facecolors=fy, shade=False, alpha=0.85,
                        rstride=1, cstride=1, linewidth=0, antialiased=False)
        arch_wire()
        ax.plot([xf, xf], [yc, yc], [0, 1.2], color="red", lw=3)            # 발화
        ax.quiver(0, yc, Lz * 0.5, Lx * 0.12, 0, 0, color="#1565C0", lw=2)  # 환기
        ax.text(Lx * 0.14, yc, Lz * 0.6, f"환기 {u:.1f}m/s", color="#1565C0", fontsize=8)
        ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_zlim(0, Lz)
        ax.set_box_aspect((Lx, Ly * 3, Lz * 3))
        ax.set_xlabel("x (m, 종방향)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8); ax.set_zlabel("z (m)", fontsize=8)
        ax.view_init(elev=22, azim=-60)
        ax.set_title(f"FDS 아치터널 연기 3D 합성  {sid}  HRR{sc['hrr_mw']:.0f}MW  t={times[ti]:.0f}s\n"
                     f"(x-z 중앙면 + x-y 천장면, 회색=연기)", fontsize=10, fontweight="bold")
        return []
    FuncAnimation(fig, draw, frames=len(idxs), blit=False).save(GIF / f"{sid}_3d.gif", writer=PillowWriter(fps=5))
    plt.close(fig); print(f"3D GIF: {sid}_3d  smoke_max={vmax:.4f}", flush=True)


def main():
    for sid in ["arch_001", "arch_002"]:
        render(sid)
    print("saved ->", GIF)


if __name__ == "__main__":
    main()
