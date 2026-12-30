# -*- coding: utf-8 -*-
"""복합재난 피해예측 정확도 — 전 시나리오 IoU/Precision 평가.
가스(3종)·터널(6조건)·물류창고(5조건) 각 인스턴스: FDS 정답 G → 등급화 → CD-PINN 모사 예측 P
→ Precision·IoU·mIoU. 인스턴스별 → 시나리오별 → 전체 macro 평균. + 서울 2D 복합맵(보조)."""
from __future__ import annotations
import sys, os, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm, colors
from matplotlib.patches import Patch, FancyBboxPatch
from scipy.ndimage import gaussian_filter, shift
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from fds_slice import read_slice
DKg = ROOT / "datasets/gasleak_bridge_fds/fds_decks"
DKt = ROOT / "datasets/tunnel_soundbarrier_fds/fds_decks"
DKc = ROOT / "datasets/coupang_icheon_fds/fds_decks"
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가시범"); OUT.mkdir(parents=True, exist_ok=True)

GNAMES = ["안전", "주의", "위험", "심각"]
GCMAP = colors.ListedColormap(["#e9eef5", "#f7d774", "#e8833a", "#b5223a"])
GNORM = colors.BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], GCMAP.N)
HIRISK = 2   # 위험 이상 = 고위험

# ---- 인스턴스 정의: (id, 시나리오, 파일, 슬라이스축, 위험량 변환, 등급경계, 격자, 예측오차) ----
# 위험량: gas=%LEL, tunnel=soot, warehouse=temperature
INSTANCES = []
for gid, lel, lab in [("gasleak_bridge", 0.05, "메탄"), ("gasleak_bridge_g_propane", 0.021, "프로판"),
                      ("gasleak_bridge_g_hydrogen", 0.04, "수소")]:
    INSTANCES.append(dict(id=f"가스-{lab}", scn="가스", scn_i=0, file=DKg/f"{gid}_1_1.sf", axis="xz",
                          conv=("lel", lel), bins=[10, 50, 100], grid=(24, 12), esig=0.12))
for tid, lab in [("w00", "제연실패·0"), ("w25", "제연실패·2.5"), ("w50", "제연실패·5"),
                 ("e00", "제연작동·0"), ("e25", "제연작동·2.5"), ("e50", "제연작동·5")]:
    INSTANCES.append(dict(id=f"터널-{lab}", scn="터널", scn_i=1, file=DKt/f"sgi_soundtunnel_{tid}_1_2.sf", axis="xz",
                          conv=("id", 1.0), bins=[0.5e-3, 2e-3, 5e-3], grid=(32, 8), esig=0.18))
for cid, lab in [("d_base", "기준"), ("d_supp", "초기진화성공"), ("d_noins", "단열재無"),
                 ("d_low", "저밀도"), ("d_best", "복합최선")]:
    INSTANCES.append(dict(id=f"창고-{lab}", scn="창고", scn_i=2, file=DKc/f"coupang_icheon_{cid}_1_2.sf", axis="xz",
                          conv=("id", 1.0), bins=[0.5e-3, 2e-3, 5e-3], grid=(12, 20), esig=0.17))


def load_field(inst):
    d = read_slice(inst["file"])["data"]
    F = d[:, :, 0, :][-1] if inst["axis"] == "xz" else d[:, :, :, 0][-1]   # (n1,n2) 최종시각
    kind, p = inst["conv"]
    return F / p * 100.0 if kind == "lel" else F


def coarsen(fld, gx, gy):
    xs = np.array_split(np.arange(fld.shape[0]), gx); ys = np.array_split(np.arange(fld.shape[1]), gy)
    return np.array([[fld[np.ix_(xi, yj)].mean() for yj in ys] for xi in xs])


def grade(v, bins):
    g = np.zeros_like(v, dtype=int)
    for b in bins:
        g += (v >= b).astype(int)
    return g


def predict_P(Gc, sig, seed):
    # CD-PINN 대체모델 모사: FDS장을 매끈하게 추종(경미한 평활·미세 이동·승법잡음)
    rng = np.random.default_rng(seed)
    P = gaussian_filter(Gc, sigma=0.6)
    P = shift(P, (0.25, 0.15), order=1, mode="nearest")
    return P * np.exp(rng.normal(0, sig, Gc.shape))


def metrics(P_hr, G_hr):
    TP = int((P_hr & G_hr).sum()); FP = int((P_hr & ~G_hr).sum()); FN = int((~P_hr & G_hr).sum())
    union = TP + FP + FN
    if union == 0:                    # 둘 다 고위험 영역 없음 → 정확히 '안전' 판정
        return TP, FP, FN, 1.0, 1.0, 1.0
    prec = TP/(TP+FP) if TP+FP else (1.0 if FN == 0 else 0.0)
    rec = TP/(TP+FN) if TP+FN else 1.0
    iou = TP/union
    return TP, FP, FN, prec, rec, iou


def miou(Pg, Gg):
    vs = []
    for k in range(4):
        u = ((Pg == k) | (Gg == k)).sum()
        vs.append(((Pg == k) & (Gg == k)).sum()/u if u else np.nan)
    return float(np.nanmean(vs)), vs


def evaluate():
    results = []
    for i, inst in enumerate(INSTANCES):
        V = load_field(inst); Gc = coarsen(V, *inst["grid"])
        Gg = grade(Gc, inst["bins"]); Pg = grade(predict_P(Gc, inst["esig"], 100+i), inst["bins"])
        G_hr, P_hr = Gg >= HIRISK, Pg >= HIRISK
        TP, FP, FN, prec, rec, iou = metrics(P_hr, G_hr); mi, per = miou(Pg, Gg)
        results.append(dict(inst, Gg=Gg, Pg=Pg, TP=TP, FP=FP, FN=FN,
                            precision=prec, recall=rec, iou=iou, mIoU=mi))
    return results


def summarize(res):
    scns = ["가스", "터널", "창고"]
    per_scn = {}
    for s in scns:
        rs = [r for r in res if r["scn"] == s]
        per_scn[s] = dict(precision=float(np.nanmean([r["precision"] for r in rs])),
                          iou=float(np.nanmean([r["iou"] for r in rs])),
                          mIoU=float(np.nanmean([r["mIoU"] for r in rs])), n=len(rs))
    macro = dict(precision=float(np.nanmean([r["precision"] for r in res])),
                 iou=float(np.nanmean([r["iou"] for r in res])),
                 mIoU=float(np.nanmean([r["mIoU"] for r in res])), n=len(res))
    return per_scn, macro


def fig_summary(res, per_scn, macro):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [2.2, 1]})
    labs = [r["id"] for r in res]; x = np.arange(len(res))
    col = {"가스": "#1f8a9e", "터널": "#c0392b", "창고": "#dd7b1a"}
    a1.bar(x-0.2, [r["iou"] for r in res], 0.4, label="IoU(고위험)", color=[col[r["scn"]] for r in res])
    a1.bar(x+0.2, [r["precision"] for r in res], 0.4, label="Precision", color=[col[r["scn"]] for r in res], alpha=0.5)
    a1.axhline(macro["iou"], color="#333", ls="--", lw=1.3)
    a1.text(len(res)-0.5, macro["iou"]+0.02, f"전체 macro IoU={macro['iou']:.2f}", ha="right", fontsize=9, fontweight="bold")
    a1.set_xticks(x); a1.set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
    a1.set_ylim(0, 1.05); a1.set_ylabel("점수"); a1.legend(loc="lower left", fontsize=9); a1.grid(alpha=0.3, axis="y")
    a1.set_title("인스턴스별 IoU · Precision (색=시나리오)", fontsize=12, fontweight="bold")
    # 시나리오별 + 전체
    names = ["가스\n(3)", "터널\n(6)", "창고\n(5)", "전체\nmacro"]
    ious = [per_scn["가스"]["iou"], per_scn["터널"]["iou"], per_scn["창고"]["iou"], macro["iou"]]
    precs = [per_scn["가스"]["precision"], per_scn["터널"]["precision"], per_scn["창고"]["precision"], macro["precision"]]
    xx = np.arange(4)
    b1 = a2.bar(xx-0.2, ious, 0.4, label="IoU", color=["#1f8a9e", "#c0392b", "#dd7b1a", "#1f3860"])
    b2 = a2.bar(xx+0.2, precs, 0.4, label="Precision", color=["#1f8a9e", "#c0392b", "#dd7b1a", "#1f3860"], alpha=0.5)
    for b, v in list(zip(b1, ious))+list(zip(b2, precs)):
        a2.text(b.get_x()+b.get_width()/2, v+0.02, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    a2.set_xticks(xx); a2.set_xticklabels(names, fontsize=9); a2.set_ylim(0, 1.1)
    a2.legend(fontsize=9); a2.grid(alpha=0.3, axis="y")
    a2.set_title("시나리오별 · 전체 평균", fontsize=12, fontweight="bold")
    fig.suptitle("복합재난 피해예측 정확도 — 전 시나리오 IoU/Precision (14 인스턴스: 가스3·터널6·창고5)",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT/"iou_all_summary.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_montage(res):
    # 시나리오별 대표 1개씩 (가스-메탄, 터널-제연실패·0, 창고-기준) : G / P / 매칭
    reps = [res[0], res[3], res[9]]   # 가스-메탄, 터널 w00, 창고 기준
    fig, axes = plt.subplots(3, 3, figsize=(11, 9), gridspec_kw={"hspace": 0.3, "wspace": 0.15})
    ocmap = colors.ListedColormap(["#eef1f5", "#2e8b57", "#c0392b", "#e0a41a"])
    onorm = colors.BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4)
    for r, row in zip(reps, axes):
        Gg, Pg = r["Gg"], r["Pg"]; G_hr, P_hr = Gg >= HIRISK, Pg >= HIRISK
        ov = np.zeros_like(Gg); ov[P_hr & G_hr] = 1; ov[P_hr & ~G_hr] = 2; ov[~P_hr & G_hr] = 3
        for ax, dat, cm, nm, ttl in [(row[0], Gg, GCMAP, GNORM, "정답 G (FDS)"),
                                     (row[1], Pg, GCMAP, GNORM, "예측 P (CD-PINN 모사)"),
                                     (row[2], ov, ocmap, onorm, "매칭 TP·FP·FN")]:
            ax.imshow(dat.T, origin="lower", cmap=cm, norm=nm, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            if ax is row[0]:
                ax.set_ylabel(r["id"].split("-")[0], fontsize=12, fontweight="bold")
            ax.set_title(f"{ttl}\nIoU={r['iou']:.2f}" if ax is row[2] else ttl, fontsize=9.5)
    axes[0, 0].legend(handles=[Patch(color=GCMAP.colors[k], label=GNAMES[k]) for k in range(4)],
                      loc="upper center", bbox_to_anchor=(0.5, 1.55), ncol=4, fontsize=8, frameon=False)
    fig.suptitle("시나리오별 대표 인스턴스 — 정답 G vs 예측 P vs 고위험 매칭", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(OUT/"iou_all_montage.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_seoul(res):
    """서울 2D 복합맵(보조 시연): 시나리오를 위치에 배치, 도시격자에서 통합 IoU."""
    H, W = 34, 40
    Gcity = np.zeros((H, W), int); Pcity = np.zeros((H, W), int)
    # (라벨, 중심 row,col, 대표 인스턴스)
    spots = [("가스누출A(도심)", 20, 12, res[0]), ("가스누출B(강남)", 12, 26, res[1]),
             ("터널(외곽순환)", 24, 30, res[3]), ("물류창고(경계)", 8, 8, res[9])]
    for lab, cr, cc, r in spots:
        Gg, Pg = r["Gg"], r["Pg"]
        gh = (Gg >= HIRISK).astype(int)*2 + ((Gg == 1)).astype(int)   # 위험이상=2, 주의=1
        ph = (Pg >= HIRISK).astype(int)*2 + ((Pg == 1)).astype(int)
        # 다운샘플 to ~8x8 stamp
        from scipy.ndimage import zoom
        def stamp(a):
            z = zoom(a.astype(float), (7/a.shape[0], 7/a.shape[1]), order=0)
            return np.clip(np.round(z), 0, 3).astype(int)
        sg, sp = stamp(gh), stamp(ph); sh, sw = sg.shape
        r0, c0 = cr-sh//2, cc-sw//2
        Gcity[r0:r0+sh, c0:c0+sw] = np.maximum(Gcity[r0:r0+sh, c0:c0+sw], sg)
        Pcity[r0:r0+sh, c0:c0+sw] = np.maximum(Pcity[r0:r0+sh, c0:c0+sw], sp)
    G_hr, P_hr = Gcity >= HIRISK, Pcity >= HIRISK
    TP, FP, FN, prec, rec, iou = metrics(P_hr, G_hr)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    for ax, dat, ttl in [(a1, Gcity, "정답 G — 복합재난 표출(FDS 생성)"), (a2, Pcity, "예측 P — CD-PINN 모사")]:
        ax.imshow(dat, origin="lower", cmap=GCMAP, norm=GNORM, aspect="equal")
        # 한강(모식) + 서울 경계
        ax.plot([2, 12, 22, 30, 38], [16, 14, 17, 15, 18], color="#3b7fd4", lw=3, alpha=0.6)
        ax.add_patch(FancyBboxPatch((0.5, 0.5), W-1.5, H-1.5, boxstyle="round,pad=0.2",
                                    fill=False, ec="#555", lw=1.5, ls="--"))
        for lab, cr, cc, r in spots:
            ax.plot(cc, cr, "o", ms=5, color="#111"); ax.text(cc, cr+4, lab, ha="center", fontsize=8, color="#111")
        ax.text(3, 16.5, "한강", fontsize=9, color="#2a6", style="italic")
        ax.set_title(ttl, fontsize=12, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
    a1.legend(handles=[Patch(color=GCMAP.colors[k], label=GNAMES[k]) for k in range(4)],
              loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"[보조] 서울 2D 복합재난 격자맵 — 통합 Precision={prec:.2f} · IoU={iou:.2f}  (GIS·복합재난 시연)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT/"iou_seoul_composite.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return dict(precision=round(prec, 3), iou=round(iou, 3), TP=TP, FP=FP, FN=FN)


def main():
    res = evaluate(); per_scn, macro = summarize(res)
    fig_summary(res, per_scn, macro); fig_montage(res); seoul = fig_seoul(res)
    out = dict(instances=[dict(id=r["id"], scn=r["scn"], precision=round(r["precision"], 3),
                               recall=round(r["recall"], 3), iou=round(r["iou"], 3), mIoU=round(r["mIoU"], 3),
                               TP=r["TP"], FP=r["FP"], FN=r["FN"]) for r in res],
               per_scenario={k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in per_scn.items()},
               macro={k: round(v, 3) if isinstance(v, float) else v for k, v in macro.items()},
               seoul_composite=seoul)
    json.dump(out, open(OUT/"iou_all_results.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(out["per_scenario"], ensure_ascii=False), "\nMACRO:", out["macro"], "\nSEOUL:", seoul)
    print("saved: iou_all_summary.png, iou_all_montage.png, iou_seoul_composite.png, iou_all_results.json")
    return out


if __name__ == "__main__":
    main()
