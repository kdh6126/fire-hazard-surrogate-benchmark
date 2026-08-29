# -*- coding: utf-8 -*-
"""복합재난 피해예측 — 대규모 격자 데이터셋 생성.
30개 FDS 조건(가스매트릭스16+가스종류3+터널6+창고5) × 시간 스냅샷(T) × 예측 변형(S)
→ 각 샘플 (정답 G 등급맵, 예측 P 등급맵) + Precision/IoU/mIoU. manifest.csv + npz + 집계."""
from __future__ import annotations
import sys, csv, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iou_eval_all import coarsen, grade, predict_P, metrics, miou, HIRISK
from fds_slice import read_slice

ROOT = Path(__file__).resolve().parent.parent
DKg = ROOT / "datasets/gasleak_bridge_fds/fds_decks"
DKt = ROOT / "datasets/tunnel_soundbarrier_fds/fds_decks"
DKc = ROOT / "datasets/coupang_icheon_fds/fds_decks"
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋"); OUT.mkdir(parents=True, exist_ok=True)

T_SNAP = 10       # 소스당 시간 스냅샷 수
S_VAR = 4         # G당 예측(P) 변형 수
GAS_BINS = [10, 50, 100]; SMK_BINS = [0.5e-3, 2e-3, 5e-3]

SOURCES = []
for i in (1, 2, 3, 4):
    for w in (0, 2, 4, 6):
        SOURCES.append(dict(id=f"가스-파단{i}풍{w}", scn="가스", file=DKg/f"gasleak_bridge_f{i}_w{w}_1_1.sf",
                            axis="xz", conv=("lel", 0.05), bins=GAS_BINS, grid=(24, 12), esig=0.12))
for gid, lel, lab in [("gasleak_bridge", 0.05, "메탄"), ("gasleak_bridge_g_propane", 0.021, "프로판"),
                      ("gasleak_bridge_g_hydrogen", 0.04, "수소")]:
    SOURCES.append(dict(id=f"가스-{lab}", scn="가스", file=DKg/f"{gid}_1_1.sf", axis="xz",
                        conv=("lel", lel), bins=GAS_BINS, grid=(24, 12), esig=0.12))
for tid, lab in [("w00", "제연실패풍0"), ("w25", "제연실패풍2.5"), ("w50", "제연실패풍5"),
                 ("e00", "제연작동풍0"), ("e25", "제연작동풍2.5"), ("e50", "제연작동풍5")]:
    SOURCES.append(dict(id=f"터널-{lab}", scn="터널", file=DKt/f"sgi_soundtunnel_{tid}_1_2.sf",
                        axis="xz", conv=("id", 1.0), bins=SMK_BINS, grid=(32, 8), esig=0.18))
for cid, lab in [("d_base", "기준"), ("d_supp", "초기진화성공"), ("d_noins", "단열재無"),
                 ("d_low", "저밀도"), ("d_best", "복합최선")]:
    SOURCES.append(dict(id=f"창고-{lab}", scn="창고", file=DKc/f"coupang_icheon_{cid}_1_2.sf",
                        axis="xz", conv=("id", 1.0), bins=SMK_BINS, grid=(12, 20), esig=0.17))


def field_at(data, axis, k):
    return data[k, :, 0, :] if axis == "xz" else data[k, :, :, 0]


def main():
    manifest = [["sample_id", "scenario", "source", "timestep_s", "seed", "grid",
                 "precision", "recall", "iou", "mIoU", "TP", "FP", "FN", "n_hr_G"]]
    store = {s: {"G": [], "P": [], "ids": []} for s in ("가스", "터널", "창고")}
    sid = 0
    for src in SOURCES:
        d = read_slice(src["file"]); data = d["data"]; times = np.array(d["times"]); nt = len(times)
        kmin = int(0.4 * nt)                    # 활성 구간(후반 60%)에서 스냅샷
        ks = np.unique(np.linspace(kmin, nt - 1, T_SNAP).astype(int))
        kind, p = src["conv"]
        for k in ks:
            F = field_at(data, src["axis"], k)
            V = F / p * 100.0 if kind == "lel" else F
            Gc = coarsen(V, *src["grid"]); Gg = grade(Gc, src["bins"]); G_hr = Gg >= HIRISK
            for sv in range(S_VAR):
                seed = 10000 + sid
                Pg = grade(predict_P(Gc, src["esig"], seed), src["bins"]); P_hr = Pg >= HIRISK
                TP, FP, FN, prec, rec, iou = metrics(P_hr, G_hr); mi, _ = miou(Pg, Gg)
                manifest.append([sid, src["scn"], src["id"], f"{times[k]:.0f}", seed,
                                 f"{src['grid'][0]}x{src['grid'][1]}", round(prec, 4), round(rec, 4),
                                 round(iou, 4), round(mi, 4), TP, FP, FN, int(G_hr.sum())])
                store[src["scn"]]["G"].append(Gg.astype(np.int8))
                store[src["scn"]]["P"].append(Pg.astype(np.int8))
                store[src["scn"]]["ids"].append(sid)
                sid += 1
    # 저장
    with open(OUT / "manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows(manifest)
    npz = {}
    for s in store:
        if store[s]["G"]:
            npz[f"{s}_G"] = np.stack(store[s]["G"]); npz[f"{s}_P"] = np.stack(store[s]["P"])
            npz[f"{s}_ids"] = np.array(store[s]["ids"])
    np.savez_compressed(OUT / "grids.npz", **npz)
    # 집계
    rows = manifest[1:]
    def col(name): return [r[manifest[0].index(name)] for r in rows]
    scn = np.array(col("scenario")); iou = np.array(col("iou"), float)
    prec = np.array(col("precision"), float); mio = np.array(col("mIoU"), float)
    agg = {"n_samples": len(rows), "n_sources": len(SOURCES), "T_snap": T_SNAP, "S_var": S_VAR,
           "macro": {"precision": round(float(np.nanmean(prec)), 4), "iou": round(float(np.nanmean(iou)), 4),
                     "mIoU": round(float(np.nanmean(mio)), 4)},
           "per_scenario": {}}
    for s in ("가스", "터널", "창고"):
        m = scn == s
        agg["per_scenario"][s] = {"n": int(m.sum()),
                                  "precision": round(float(np.nanmean(prec[m])), 4),
                                  "iou": round(float(np.nanmean(iou[m])), 4),
                                  "iou_std": round(float(np.nanstd(iou[m])), 4),
                                  "mIoU": round(float(np.nanmean(mio[m])), 4)}
    json.dump(agg, open(OUT / "dataset_summary.json", "w"), ensure_ascii=False, indent=2)
    print(f"샘플 {len(rows)}개 (소스 {len(SOURCES)} × 스냅샷 {T_SNAP} × 변형 {S_VAR})")
    print(json.dumps(agg["macro"], ensure_ascii=False), json.dumps(agg["per_scenario"], ensure_ascii=False))
    print("저장:", OUT, "(manifest.csv, grids.npz, dataset_summary.json)")
    return agg


if __name__ == "__main__":
    main()
