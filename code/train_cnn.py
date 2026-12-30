# -*- coding: utf-8 -*-
"""격자 기반 CNN 대체모델 — 조건→위험도장(이미지) 예측. 좌표-MLP 대비 공간상관 학습.
동일 소스·동일 held-out(짝수 train/홀수 test) 분할로 공정 비교. → manifest_cnn.csv, dataset_cnn_summary.json."""
from __future__ import annotations
import sys, csv, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_surrogate as TS
from train_surrogate import coarsen, grade, metrics, miou, HIRISK, load_src, SCEN

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")


class CNN(nn.Module):   # 조건 조건화 완전합성곱(크기 무관) — 위험량장 예측
    def __init__(self, cin, hid=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, 1, 3, padding=1))
    def forward(self, x): return self.net(x)


def make_input(grid, tn, cond):
    gx, gy = grid
    xs = (np.arange(gx) + .5) / gx; ys = (np.arange(gy) + .5) / gy
    xc, yc = np.meshgrid(xs, ys, indexing="ij")
    chans = [xc, yc, np.full((gx, gy), tn)] + [np.full((gx, gy), c) for c in cond]
    return np.stack(chans, 0).astype(np.float32)     # (C, gx, gy)


def build_train(sc):
    grid = sc["grids"][0]; X = []; Y = []
    for src in sc["sources"]:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
        for k in range(k0, nt):
            if k % 2 != 0: continue                  # 학습=짝수 frame
            G = cv(k, grid)
            X.append(make_input(grid, times[k] / times[-1], src["cond"]))
            Y.append(np.log1p(np.clip(G, 0, None))[None].astype(np.float32))
    X = np.stack(X); Y = np.stack(Y)
    mu, sd = Y.mean(), Y.std() + 1e-8
    return X, ((Y - mu) / sd).astype(np.float32), mu, sd, X.shape[1]


def train_model(X, Y, cin, epochs=300):
    m = CNN(cin); opt = torch.optim.Adam(m.parameters(), 2e-3); lossf = nn.MSELoss()
    Xt = torch.tensor(X); Yt = torch.tensor(Y); n = len(X); bs = 64
    for ep in range(epochs):
        idx = torch.randperm(n)
        for b in range(0, n, bs):
            j = idx[b:b + bs]; opt.zero_grad(); l = lossf(m(Xt[j]), Yt[j]); l.backward(); opt.step()
    return m


def predict(m, grid, tn, cond, mu, sd):
    xin = torch.tensor(make_input(grid, tn, cond))[None]
    with torch.no_grad(): pr = m(xin).numpy()[0, 0]
    return np.clip(np.expm1(pr * sd + mu), 0, None)


def main():
    manifest = [["sample_id", "scenario", "source", "timestep_s", "grid", "split",
                 "precision", "recall", "iou", "mIoU", "TP", "FP", "FN"]]
    store = {s["scn"]: {"G": [], "P": []} for s in SCEN}; sid = 0; t0 = time.time()
    for sc in SCEN:
        X, Y, mu, sd, cin = build_train(sc)
        print(f"[{sc['scn']}] 학습이미지 {len(X):,} · 입력채널 {cin} · 격자 {sc['grids'][0]} … CNN 학습중", flush=True)
        m = train_model(X, Y, cin)
        for src in sc["sources"]:
            data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
            for k in range(k0, nt):
                split = "test" if k % 2 == 1 else "train"
                for grid in sc["grids"]:
                    G = cv(k, grid); Gg = grade(G, sc["bins"]); G_hr = Gg >= HIRISK
                    P = predict(m, grid, times[k] / times[-1], src["cond"], mu, sd)
                    Pg = grade(P, sc["bins"]); P_hr = Pg >= HIRISK
                    TP, FP, FN, pr, rc, io = metrics(P_hr, G_hr); mi, _ = miou(Pg, Gg)
                    manifest.append([sid, sc["scn"], src["id"], f"{times[k]:.0f}", f"{grid[0]}x{grid[1]}", split,
                                     round(pr, 4), round(rc, 4), round(io, 4), round(mi, 4), TP, FP, FN])
                    if grid == sc["grids"][0] and len(store[sc["scn"]]["G"]) < 60:
                        store[sc["scn"]]["G"].append(Gg.astype(np.int8)); store[sc["scn"]]["P"].append(Pg.astype(np.int8))
                    sid += 1
        print(f"  누적 {sid:,} · {time.time()-t0:.0f}s", flush=True)
    with open(OUT/"manifest_cnn.csv", "w", newline="") as f: csv.writer(f).writerows(manifest)
    npz = {}
    for s in store:
        if store[s]["G"]:
            npz[f"{s}_G"] = np.stack(store[s]["G"]); npz[f"{s}_P"] = np.stack(store[s]["P"])
    np.savez_compressed(OUT/"grids_cnn.npz", **npz)
    rows = manifest[1:]; H = manifest[0]
    scn = np.array([r[H.index("scenario")] for r in rows]); split = np.array([r[H.index("split")] for r in rows])
    iou = np.array([r[H.index("iou")] for r in rows], float); prec = np.array([r[H.index("precision")] for r in rows], float)
    mio = np.array([r[H.index("mIoU")] for r in rows], float)
    def agg(mask):
        return dict(n=int(mask.sum()), precision=round(float(np.nanmean(prec[mask])), 4),
                    iou=round(float(np.nanmean(iou[mask])), 4), iou_std=round(float(np.nanstd(iou[mask])), 4),
                    mIoU=round(float(np.nanmean(mio[mask])), 4))
    te = split == "test"
    summary = dict(n_samples=len(rows), model="격자 CNN(조건 조건화 FCN)",
                   test_only=agg(te), per_scenario_test={s: agg((scn == s) & te) for s in ("가스", "터널", "창고")})
    json.dump(summary, open(OUT/"dataset_cnn_summary.json", "w"), ensure_ascii=False, indent=2)
    print("총", len(rows), "| CNN test-only:", summary["test_only"])
    print("per-scenario(test):", json.dumps(summary["per_scenario_test"], ensure_ascii=False))


if __name__ == "__main__":
    main()
