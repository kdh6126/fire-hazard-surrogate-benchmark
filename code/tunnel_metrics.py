# -*- coding: utf-8 -*-
"""터널 연기 축적 정량 지표: 제연(실패/작동) × 풍속(0/2.5/5).
면적대비 연기 포화도 · 평균 soot 농도 · 가시거리 · 최고온도 → 비교표 + 그림."""
from __future__ import annotations
import sys, os, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm, colors
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
DK = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "fds_decks"
OUT = ROOT / "datasets" / "tunnel_soundbarrier_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)
FIG = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/ppt_fig"); FIG.mkdir(parents=True, exist_ok=True)

CASES = [("w00", "제연실패", 0), ("w25", "제연실패", 2.5), ("w50", "제연실패", 5),
         ("e00", "제연작동", 0), ("e25", "제연작동", 2.5), ("e50", "제연작동", 5)]
SOOT_THR = 1e-3       # 가시적 연기 임계 soot 질량분율
T_EVAL = 150.0


def metrics(sfx):
    r = {}
    ps = DK / f"sgi_soundtunnel_{sfx}_1_2.sf"      # soot x-z
    if not ps.exists(): return None
    s = read_slice(ps); D = s["data"][:, :, 0, :]; ts = s["times"]  # (nt,nx,nz)
    k = int(np.argmin(np.abs(ts - min(T_EVAL, ts[-1]))))
    fld = D[k]                                          # (nx,nz)
    nz = fld.shape[1]; occ = max(1, int(round(2.5 / 8.0 * nz)))    # 점유구역 z<=2.5 m
    r["sat"] = 100.0 * (fld[:, :occ] >= SOOT_THR).mean()   # 점유구역(대피높이) 연기 포화 %
    r["sat_all"] = 100.0 * (fld >= SOOT_THR).mean()        # 단면 전체 포화 %
    r["mean"] = float(fld[:, :occ].mean()) * 1000          # 점유구역 평균 soot (×10^-3)
    pt = DK / f"sgi_soundtunnel_{sfx}_1_1.sf"
    r["tmax"] = float(read_slice(pt)["data"].max()) if pt.exists() else np.nan
    pv = DK / f"sgi_soundtunnel_{sfx}_1_5.sf"           # visibility x-y @1.8m
    if pv.exists():
        V = read_slice(pv)["data"]; kk = min(k, V.shape[0] - 1)
        r["vis"] = float(np.percentile(np.clip(V[kk], 0, 30), 50))   # 중앙 가시거리
    else:
        r["vis"] = np.nan
    return r


def main():
    rows = [["케이스", "제연", "풍속(m/s)", "점유구역 포화(%)", "단면전체 포화(%)", "점유 soot(×10⁻³)", "가시거리(m)", "최고온도(℃)"]]
    data = {}
    for sfx, mode, w in CASES:
        m = metrics(sfx)
        if m is None:
            rows.append([sfx, mode, w, "계산중", "-", "-", "-", "-"]); continue
        rows.append([sfx, mode, w, f"{m['sat']:.1f}", f"{m['sat_all']:.1f}", f"{m['mean']:.2f}", f"{m['vis']:.1f}", f"{m['tmax']:.0f}"])
        data[(mode, w)] = m
    # CSV
    with open(OUT / "tunnel_smoke_metrics.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    for r in rows: print("  ", r)
    if len(data) < 2:
        print("데이터 부족 — 계산 완료 후 재실행"); return
    # 그림: 포화면적 & 가시거리 그룹막대
    winds = [0, 2.5, 5]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(winds)); wd = 0.35
    for a, key, ylab, ttl in [(a1, "sat", "점유구역 연기 포화 (%)", "대피높이(z≤2.5 m) 연기 포화 — 낮을수록 양호"),
                              (a2, "vis", "가시거리 중앙 (m)", "머리높이 가시거리 — 높을수록 양호")]:
        for oi, mode in enumerate(["제연실패", "제연작동"]):
            vals = [data.get((mode, w), {}).get(key, np.nan) for w in winds]
            a.bar(x + (oi - 0.5) * wd, vals, wd, label=mode,
                  color=["#c0392b", "#2a8c82"][oi], alpha=0.85)
        a.set_xticks(x); a.set_xticklabels([f"{w} m/s" for w in winds])
        a.set_xlabel("종방향 풍속"); a.set_ylabel(ylab); a.set_title(ttl, fontsize=11); a.legend(); a.grid(alpha=0.3, axis="y")
    a2.axhline(10, color="#c00", ls="--", lw=1); a2.text(2, 10.5, "대피 한계 10 m", color="#c00", fontsize=8)
    fig.suptitle("터널 연기 축적 정량 — 제연(실패/작동) × 풍속", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "tunnel_metrics.png", dpi=130); plt.close(fig)
    print("saved tunnel_metrics.png + tunnel_smoke_metrics.csv")
    section_grid()


def section_grid():
    """제연(실패/작동) × 풍속(0/2.5/5) soot 단면 2×3 그리드."""
    SMOKE = colors.LinearSegmentedColormap.from_list(
        "smoke", [(0, (0.98, 0.98, 0.99)), (0.15, (0.72, 0.72, 0.75)),
                  (0.5, (0.40, 0.40, 0.44)), (1.0, (0.05, 0.05, 0.07))])
    grid = [("w00", "e00", 0), ("w25", "e25", 2.5), ("w50", "e50", 5)]
    LXt, LZt = 140.0, 8.0; smax = 1e-4; cells = {}
    for wf, ef, _ in grid:
        for sfx in (wf, ef):
            p = DK / f"sgi_soundtunnel_{sfx}_1_2.sf"
            if not p.exists(): continue
            s = read_slice(p); D = s["data"][:, :, 0, :].transpose(0, 2, 1); ts = s["times"]
            k = int(np.argmin(np.abs(ts - min(150.0, ts[-1]))))
            cells[sfx] = D[k]; smax = max(smax, float(np.percentile(D[k], 99.0)))
    if len(cells) < 2: return
    Sn = colors.Normalize(0, smax)
    fig, axes = plt.subplots(3, 2, figsize=(13, 7.2), gridspec_kw={"hspace": 0.42, "wspace": 0.08})
    for row, (wf, ef, w) in enumerate(grid):
        for col, (sfx, mode) in enumerate([(wf, "제연 실패"), (ef, "제연 작동")]):
            ax = axes[row, col]
            if sfx not in cells:
                ax.set_axis_off(); continue
            im = ax.imshow(cells[sfx], extent=[0, LXt, 0, LZt], origin="lower", aspect=3.0,
                           cmap=SMOKE, norm=Sn, interpolation="bilinear")
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((45, 0.15), 8, 2.8, fill=False, ec="#c00", lw=1.1))
            ax.axhline(2.5, color="#08a", lw=0.7, ls="--", alpha=0.7)   # 대피높이
            ax.set_title(f"{mode} · 풍속 {w} m/s", fontsize=10, loc="left")
            ax.set_ylabel("z (m)"); ax.set_xticks([0, 35, 70, 105, 140])
            if row < 2: ax.set_xticklabels([])
    axes[2, 0].set_xlabel("x — 터널 길이 (m)"); axes[2, 1].set_xlabel("x — 터널 길이 (m)")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="soot")
    fig.suptitle("터널 연기 단면 — 제연(실패/작동) × 풍속  (파선=대피높이 2.5 m, 적색=화원)",
                 fontsize=13, fontweight="bold")
    fig.savefig(FIG / "param_tunnel_exhaust.png", dpi=125, bbox_inches="tight"); plt.close(fig)
    print("saved param_tunnel_exhaust.png")


if __name__ == "__main__":
    main()
