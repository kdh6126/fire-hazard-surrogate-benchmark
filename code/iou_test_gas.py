# -*- coding: utf-8 -*-
"""가스 시나리오 IoU/Precision 시범 파이프라인.
FDS 정답(G) → GIS 격자 → %LEL 등급 → 고위험 이진 |  CD-PINN 모사 예측(P) 동일 처리
→ Precision, IoU, mIoU 산출 + 격자맵/오버랩 시각화. (구조 확정용 시범; P는 대체모델 자리표시)."""
from __future__ import annotations
import sys, os, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm, colors
from scipy.ndimage import gaussian_filter, shift
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
OUTF = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가시범"); OUTF.mkdir(parents=True, exist_ok=True)

LEL = 0.05                     # 메탄 폭발하한 (vol fraction)
GRID = (24, 12)                # GIS 격자 (열 x 행) — 구조 강제매핑
# 등급 경계 (%LEL): 안전<10 / 주의10-50 / 위험50-100 / 심각>100
GBINS = [10, 50, 100]
GNAMES = ["안전", "주의", "위험", "심각"]
HIRISK = 2                     # 위험 등급 이상 = 고위험


def coarsen(fld, gx, gy):
    nx, ny = fld.shape
    xs = np.array_split(np.arange(nx), gx); ys = np.array_split(np.arange(ny), gy)
    out = np.zeros((gx, gy))
    for i, xi in enumerate(xs):
        for j, yj in enumerate(ys):
            out[i, j] = fld[np.ix_(xi, yj)].mean()
    return out


def grade(pctlel):
    g = np.zeros_like(pctlel, dtype=int)
    for b in GBINS:
        g += (pctlel >= b).astype(int)
    return g                    # 0..3


def metrics(P_hr, G_hr):
    TP = int((P_hr & G_hr).sum()); FP = int((P_hr & ~G_hr).sum())
    FN = int((~P_hr & G_hr).sum()); TN = int((~P_hr & ~G_hr).sum())
    prec = TP / (TP + FP) if TP + FP else float("nan")
    rec = TP / (TP + FN) if TP + FN else float("nan")
    iou = TP / (TP + FP + FN) if TP + FP + FN else float("nan")
    return dict(TP=TP, FP=FP, FN=FN, TN=TN, precision=prec, recall=rec, iou=iou)


def miou(Pg, Gg):
    vals = []
    for k in range(len(GNAMES)):
        p = Pg == k; g = Gg == k
        u = (p | g).sum()
        vals.append((p & g).sum() / u if u else np.nan)
    return float(np.nanmean(vals)), vals


def main():
    rng = np.random.default_rng(7)
    # --- FDS 정답 G (z=4.0 m 상판 하부 = 가스 축적면, 수평 x-y) ---
    s = read_slice(ROOT / "datasets/gasleak_bridge_fds/fds_decks/gasleak_bridge_1_3.sf")
    VF = s["data"][:, :, :, 0][-1]                        # (nx, ny) 최종시각
    Gc = coarsen(VF, *GRID)
    Gpct = Gc / LEL * 100.0
    Gg = grade(Gpct); G_hr = Gg >= HIRISK
    # --- CD-PINN 모사 예측 P (정답 + 현실적 오차: 평활+승법잡음+공간이동) ---
    Pc = gaussian_filter(Gc, sigma=0.8)
    Pc = shift(Pc, (0.4, 0.2), order=1, mode="nearest")
    Pc = Pc * np.exp(rng.normal(0, 0.15, Gc.shape))
    Ppct = Pc / LEL * 100.0
    Pg = grade(Ppct); P_hr = Pg >= HIRISK
    # --- 지표 ---
    m = metrics(P_hr, G_hr); mi, per = miou(Pg, Gg)
    res = dict(scenario="S1_가스누출(메탄)", grid=GRID, hirisk_grade=GNAMES[HIRISK],
               **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()},
               mIoU=round(mi, 3), per_grade_IoU={GNAMES[k]: round(per[k], 3) for k in range(4)})
    json.dump(res, open(OUTF / "iou_gas_result.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

    # --- 시각화 ---
    gcmap = colors.ListedColormap(["#e9eef5", "#f7d774", "#e8833a", "#b5223a"])
    nrm = colors.BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], gcmap.N)
    fig = plt.figure(figsize=(13, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.34, wspace=0.22)

    def gmap(ax, g, title):
        im = ax.imshow(g.T, origin="lower", cmap=gcmap, norm=nrm, aspect="auto")
        ax.set_title(title, fontsize=11, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
        return im
    a0 = fig.add_subplot(gs[0, 0]); im = gmap(a0, Gg, "정답 G (FDS 생성) — %LEL 등급")
    a1 = fig.add_subplot(gs[0, 1]); gmap(a1, Pg, "예측 P (CD-PINN 모사) — %LEL 등급")
    # 오버랩 TP/FP/FN
    a2 = fig.add_subplot(gs[0, 2])
    ov = np.zeros(GRID, dtype=int)
    ov[(P_hr & G_hr)] = 1; ov[(P_hr & ~G_hr)] = 2; ov[(~P_hr & G_hr)] = 3
    ocmap = colors.ListedColormap(["#eef1f5", "#2e8b57", "#c0392b", "#e0a41a"])
    a2.imshow(ov.T, origin="lower", cmap=ocmap, norm=colors.BoundaryNorm([-.5,.5,1.5,2.5,3.5],4), aspect="auto")
    a2.set_title("고위험 매칭 — TP(초)·FP(적)·FN(황)", fontsize=11, fontweight="bold"); a2.set_xticks([]); a2.set_yticks([])
    # 등급 범례
    from matplotlib.patches import Patch
    a0.legend(handles=[Patch(color=gcmap.colors[k], label=GNAMES[k]) for k in range(4)],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=8, frameon=False)
    # 지표 막대
    a3 = fig.add_subplot(gs[1, :2])
    ks = ["precision", "recall", "iou"]; kl = ["Precision", "Recall", "IoU(고위험)"]
    vs = [m[k] for k in ks] + [mi]; kl += ["mIoU(등급)"]
    bars = a3.bar(kl, vs, color=["#1f3864", "#3b6ea5", "#2e8b57", "#7a5ea5"], alpha=0.9)
    for b, v in zip(bars, vs): a3.text(b.get_x()+b.get_width()/2, v+0.02, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")
    a3.set_ylim(0, 1.05); a3.set_ylabel("점수"); a3.grid(alpha=0.3, axis="y")
    a3.set_title("평가지표 — 성능지표 #6(Precision, 보조 IoU/mIoU)", fontsize=11, fontweight="bold")
    # 요약 텍스트
    a4 = fig.add_subplot(gs[1, 2]); a4.axis("off")
    txt = (f"시나리오: S1 가스누출(메탄)\n격자: {GRID[0]}×{GRID[1]} (GIS 구조매핑)\n"
           f"고위험 기준: '{GNAMES[HIRISK]}' 등급 이상\n\n"
           f"TP={m['TP']}  FP={m['FP']}  FN={m['FN']}\n"
           f"Precision = TP/(TP+FP) = {m['precision']:.2f}\n"
           f"IoU = TP/(TP+FP+FN) = {m['iou']:.2f}\n"
           f"mIoU(등급별 평균) = {mi:.2f}\n\n"
           f"등급별 IoU: " + ", ".join(f"{GNAMES[k]} {per[k]:.2f}" for k in range(4)))
    a4.text(0, 1, txt, va="top", ha="left", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.6", fc="#f2f5fa", ec="#1f3864"))
    fig.suptitle("복합재난 피해예측 정확도 — 가스 시나리오 IoU/Precision 시범 (FDS 정답 G vs CD-PINN 예측 P)",
                 fontsize=13.5, fontweight="bold")
    fig.savefig(OUTF / "iou_gas_demo.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    print("saved:", OUTF / "iou_gas_demo.png")
    return res


if __name__ == "__main__":
    main()
