# -*- coding: utf-8 -*-
"""시나리오 D(물류창고) 파라메트릭 비교:
  초기진화(실패/성공) × 가연성 단열재(有/無) × 고밀도 적재(고/저)
5 케이스 연기 단면 + 요약 지표(연기 포화면적·최고온도) 비교."""
from __future__ import annotations
import sys, os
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
DK = ROOT / "datasets" / "coupang_icheon_fds" / "fds_decks"
OUT = ROOT / "datasets" / "coupang_icheon_fds" / "viz"; OUT.mkdir(parents=True, exist_ok=True)
FIG = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/ppt_fig"); FIG.mkdir(parents=True, exist_ok=True)
LX, LZ = 24.0, 33.0
SMOKE = colors.LinearSegmentedColormap.from_list(
    "smoke", [(0, (0.98, 0.98, 0.99)), (0.15, (0.72, 0.72, 0.75)),
              (0.5, (0.40, 0.40, 0.44)), (1.0, (0.05, 0.05, 0.07))])
CASES = [("d_base", "①기준\n(진화실패·단열재有·고밀도)"),
         ("d_supp", "②초기진화 성공\n(스프링클러)"),
         ("d_noins", "③가연성 단열재 제거"),
         ("d_low", "④저밀도 적재"),
         ("d_best", "⑤복합 최선\n(진화성공·단열재無·저밀도)")]
SOOT_THR = 5e-4


def sec(sfx, idx):
    p = DK / f"coupang_icheon_{sfx}_1_{idx}.sf"
    if not p.exists(): return None
    s = read_slice(p); return s["times"], s["data"][:, :, 0, :].transpose(0, 2, 1)  # (nt,nz,nx)


def main():
    avail = [(s, l) for s, l in CASES if (DK / f"coupang_icheon_{s}_1_2.sf").exists()]
    if len(avail) < 2:
        print("D param: 케이스 부족", [a[0] for a in avail]); return
    smax = 1e-4; panels = []; metr = []
    for sfx, lab in avail:
        ts, S = sec(sfx, 2); k = len(ts) - 1
        panels.append((lab, ts[k], S[k])); smax = max(smax, float(np.percentile(S, 99.0)))
        msoot = float(S[k].mean()) * 1000                            # 평균 연기 농도(×10^-3)
        r = sec(sfx, 1); mtemp = float(r[1][len(r[0]) - 1].mean()) if r else np.nan  # 단면 평균 온도
        metr.append((sfx, msoot, mtemp))
    Sn = colors.Normalize(0, smax)
    # 단면 5패널
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 7.4))
    if len(panels) == 1: axes = [axes]
    for ax, (lab, tk, S) in zip(axes, panels):
        im = ax.imshow(S, extent=[0, LX, 0, LZ], origin="lower", aspect="auto",
                       cmap=SMOKE, norm=Sn, interpolation="bilinear")
        for z in (4.5, 9.5, 15.5, 21.5, 27.0):        # 층 경계 가이드
            ax.axhline(z, color="#59f", lw=0.4, alpha=0.4)
        ax.set_title(lab, fontsize=9.5); ax.set_xlabel("x (m)"); ax.set_xticks([])
    axes[0].set_ylabel("높이 z (m)  [B2→4F]")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="soot")
    fig.suptitle("시나리오 D — 초기진화·가연성단열재·적재밀도 조건별 연기 확산 (연직 단면)",
                 fontsize=13, fontweight="bold")
    fig.savefig(FIG / "param_coupang_matrix.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    # 요약 지표 막대
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    xs = np.arange(len(metr)); labs = [m[0].replace("d_", "") for m in metr]
    a1.bar(xs, [m[1] for m in metr], color="#555", alpha=0.85)
    a1.set_xticks(xs); a1.set_xticklabels(labs, fontsize=9); a1.set_ylabel("단면 평균 연기농도 (soot ×10⁻³)")
    a1.set_title("연기 축적(단면 평균 농도)", fontsize=11); a1.grid(alpha=0.3, axis="y")
    a2.bar(xs, [m[2] for m in metr], color="#c0392b", alpha=0.85)
    a2.axhline(300, color="#888", ls=":", lw=1); a2.text(0, 305, "손상 임계 300℃", fontsize=8, color="#666")
    a2.set_xticks(xs); a2.set_xticklabels(labs, fontsize=9); a2.set_ylabel("단면 평균온도 (℃)")
    a2.set_title("화세(단면 평균온도)", fontsize=11); a2.grid(alpha=0.3, axis="y")
    fig.suptitle("시나리오 D — 조건별 요약 지표 비교", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "param_coupang_bars.png", dpi=130); plt.close(fig)
    print("saved param_coupang_matrix.png + param_coupang_bars.png")
    for m in metr: print(f"  {m[0]}: 평균연기 {m[1]:.2f}  평균온도 {m[2]:.0f}℃")


if __name__ == "__main__":
    main()
