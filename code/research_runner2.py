# -*- coding: utf-8 -*-
"""자동 연구 러너 배치2 — 앙상블 · 해상도 강건성 · 시드 안정성. research_log에 누적."""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, miou, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn, build, log, now

torch.set_num_threads(4)
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")


def train_cfg(sc, width, depth, unet, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y = build(sc, sc["sources"]); mu = float(Y.mean()); sd = float(Y.std())+1e-8
    m = make_cnn(X.shape[1], width, depth, unet); opt = torch.optim.Adam(m.parameters(), 2e-3); lf = nn.MSELoss()
    Xt = torch.tensor(X); Yt = torch.tensor((Y-mu)/sd); n = len(X); bs = 64
    for ep in range(250):
        idx = torch.randperm(n)
        for b in range(0, n, bs):
            j = idx[b:b+bs]; opt.zero_grad(); lf(m(Xt[j]), Yt[j]).backward(); opt.step()
    return m, mu, sd


def predict_raw(m, grid, tn, cond, mu, sd):
    xin = torch.tensor(make_input(grid, tn, cond))[None]
    with torch.no_grad(): pr = m(xin).numpy()[0, 0]
    return np.clip(np.expm1(pr*sd+mu), 0, None)


def eval_ensemble(models_musd, sc, gridsel="base"):
    P, I, M = [], [], []
    grids = {"base": [sc["grids"][0]], "fine": [sc["grids"][1]], "multi": sc["grids"]}[gridsel]
    for src in sc["sources"]:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3*nt)
        for k in range(k0, nt):
            if k % 2 != 1: continue
            for grid in grids:
                G = cv(k, grid); Gg = grade(G, sc["bins"]); Ghr = Gg >= HIRISK
                preds = [predict_raw(m, grid, times[k]/times[-1], src["cond"], mu, sd) for m, mu, sd in models_musd]
                Pp = np.mean(preds, 0); Pg = grade(Pp, sc["bins"]); Phr = Pg >= HIRISK
                _, _, _, p, r, io = metrics(Phr, Ghr); mi, _ = miou(Pg, Gg)
                P.append(p); I.append(io); M.append(mi)
    return P, I, M


def agg(P, I, M): return round(float(np.nanmean(P)), 4), round(float(np.nanmean(I)), 4), round(float(np.nanmean(M)), 4)


def main():
    t0 = time.time()
    log({"time": now(), "exp": "START2", "cfg": "batch2", "precision": "", "iou": "", "mIoU": "", "note": "앙상블·해상도·시드"})
    # 시나리오별 모델 사전학습(재사용)
    CFGS = [(128, 3, False), (64, 5, False), (48, 0, True)]
    scen_models = {}
    for sc in SCEN:
        scen_models[sc["scn"]] = [(sc,) + train_cfg(sc, w, d, u) for (w, d, u) in CFGS]
    # 1) 단일 최고(w128_d3) — base / fine / multi 해상도 강건성
    for sel in ("base", "fine", "multi"):
        aP, aI, aM = [], [], []
        for sc in SCEN:
            m0 = [scen_models[sc["scn"]][0][1:]]     # (m,mu,sd)
            P, I, M = eval_ensemble(m0, sc, sel); aP += P; aI += I; aM += M
        p, i, mm = agg(aP, aI, aM)
        log({"time": now(), "exp": "해상도강건성", "cfg": f"w128d3_{sel}", "precision": p, "iou": i, "mIoU": mm, "note": f"{(time.time()-t0)/60:.0f}min"})
    # 2) 앙상블(3모델 평균) — base
    aP, aI, aM = [], [], []
    for sc in SCEN:
        ms = [x[1:] for x in scen_models[sc["scn"]]]
        P, I, M = eval_ensemble(ms, sc, "base"); aP += P; aI += I; aM += M
    p, i, mm = agg(aP, aI, aM)
    log({"time": now(), "exp": "앙상블", "cfg": "3모델평균_base", "precision": p, "iou": i, "mIoU": mm, "note": f"{(time.time()-t0)/60:.0f}min"})
    # 3) 시드 안정성 — w128_d3 × 3seed (base)
    ious = []
    for seed in (0, 1, 2):
        aP, aI, aM = [], [], []
        for sc in SCEN:
            m, mu, sd = train_cfg(sc, 128, 3, False, seed=seed)
            P, I, M = eval_ensemble([(m, mu, sd)], sc, "base"); aP += P; aI += I; aM += M
        p, i, mm = agg(aP, aI, aM); ious.append(i)
        log({"time": now(), "exp": "시드안정성", "cfg": f"w128d3_s{seed}", "precision": p, "iou": i, "mIoU": mm, "note": f"{(time.time()-t0)/60:.0f}min"})
    log({"time": now(), "exp": "시드요약", "cfg": "w128d3", "precision": "", "iou": f"{np.mean(ious):.3f}±{np.std(ious):.3f}", "mIoU": "", "note": "3seed IoU"})
    log({"time": now(), "exp": "DONE2", "cfg": f"{(time.time()-t0)/60:.0f}min", "precision": "", "iou": "", "mIoU": "", "note": "배치2 완료"})


if __name__ == "__main__":
    main()
