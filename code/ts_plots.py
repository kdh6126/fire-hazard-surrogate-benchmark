# -*- coding: utf-8 -*-
"""Time-series plots (Korean) for the 3 scenarios — for the PPT."""
from __future__ import annotations
import sys, os, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
FIG = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/ppt_fig"); FIG.mkdir(parents=True, exist_ok=True)


def read_devc(p):
    rows = list(csv.reader(open(p)))
    names = [c.strip().strip('"') for c in rows[1]]
    data = np.array([[float(x) for x in r] for r in rows[2:]])
    return names, data


def gas():
    p = ROOT / "datasets/gasleak_bridge_fds/fds_decks/gasleak_bridge_devc.csv"
    names, d = read_devc(p); t = d[:, 0]
    lab = {"CH4_under_deck": "상판 하부(정체)", "CH4_plume": "플룸(상승)",
           "CH4_street": "가로(20 m)", "CH4_pier_top": "교각 상부"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, nm in enumerate(names[1:], 1):
        a1.plot(t, d[:, i] * 100, lw=1.8, label=lab.get(nm, nm))
    a1.axhspan(5, 15, color="#e11", alpha=0.12); a1.axhline(5, color="#e11", ls="--", lw=1)
    a1.text(t[-1] * 0.98, 10, "인화한계 5–15%", color="#c11", ha="right", fontsize=8)
    a1.set_xlabel("시간 (s)"); a1.set_ylabel("메탄 농도 (vol %)"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
    a1.set_title("지점별 메탄 농도 시계열", fontsize=11)
    # flammable cloud size vs time (section)
    s = read_slice(ROOT / "datasets/gasleak_bridge_fds/fds_decks/gasleak_bridge_1_1.sf")
    D = s["data"][:, :, 0, :]; ts = s["times"]
    flam = np.array([((D[k] >= 0.05) & (D[k] <= 0.15)).sum() for k in range(len(ts))])
    a2.plot(ts, flam, color="#c11", lw=2)
    a2.fill_between(ts, flam, color="#e11", alpha=0.15)
    a2.set_xlabel("시간 (s)"); a2.set_ylabel("인화성 영역 (단면 셀 수)")
    a2.set_title("가연성 가스운 규모 시계열", fontsize=11); a2.grid(alpha=0.3)
    fig.suptitle("시나리오 C/L — 가스 누출·축적 산출 데이터", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "ts_gas.png", dpi=130); plt.close(fig); print("ts_gas.png")


def coupang():
    p = ROOT / "datasets/coupang_icheon_fds/fds_decks/coupang_icheon_devc.csv"
    names, d = read_devc(p); t = d[:, 0]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, nm in enumerate(names[1:], 1):
        ax.plot(t, d[:, i], lw=1.9, label=nm.replace("T_", ""))
    ax.axhline(300, color="#888", ls=":", lw=1); ax.text(10, 310, "손상 임계 300 ℃", color="#666", fontsize=8)
    ax.set_xlabel("시간 (s)"); ax.set_ylabel("가스 온도 (℃)"); ax.legend(title="층", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title("시나리오 D — 층별(B2→4F) 온도 시계열 : 지하 발화 → 전 층 확산", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "ts_coupang.png", dpi=130); plt.close(fig); print("ts_coupang.png")


def tunnel():
    p = ROOT / "datasets/tunnel_soundbarrier_fds/fds_decks/sgi_soundtunnel_devc.csv"
    names, d = read_devc(p); t = d[:, 0]
    xs = np.array([int(n.replace("T_", "")) for n in names[1:]])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    # ceiling temp along tunnel at several times (spread front)
    for tt in (40, 80, 120, 160, 240):
        k = int(np.argmin(np.abs(t - tt)))
        a1.plot(xs, d[k, 1:], marker="o", ms=3, lw=1.6, label=f"{t[k]:.0f}s")
    a1.axvline(49, color="#c00", ls="--", lw=1); a1.text(49, a1.get_ylim()[1] * 0.9, " 화원(트럭)", color="#c00", fontsize=8)
    a1.set_xlabel("터널 길이 x (m)"); a1.set_ylabel("천장 온도 (℃)"); a1.legend(fontsize=8, title="시간")
    a1.grid(alpha=0.3); a1.set_title("천장 온도 분포 — 확산 전선", fontsize=11)
    # visibility min vs time
    sv = read_slice(ROOT / "datasets/tunnel_soundbarrier_fds/fds_decks/sgi_soundtunnel_1_5.sf")
    V = sv["data"][:, :, :, 0]; tv = sv["times"]
    vmin = np.array([np.percentile(V[k], 5) for k in range(len(tv))])   # 하위5% 가시거리
    a2.plot(tv, np.clip(vmin, 0, 30), color="#1a6", lw=2)
    a2.axhline(10, color="#c00", ls="--", lw=1); a2.text(tv[-1] * 0.98, 11, "대피 한계 10 m", color="#c00", ha="right", fontsize=8)
    a2.set_xlabel("시간 (s)"); a2.set_ylabel("가시거리 하위5% (m)")
    a2.set_title("머리높이 가시거리 시계열", fontsize=11); a2.grid(alpha=0.3)
    fig.suptitle("시나리오 E — 터널 화재·연기 산출 데이터", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "ts_tunnel.png", dpi=130); plt.close(fig); print("ts_tunnel.png")


if __name__ == "__main__":
    gas(); coupang(); tunnel()
