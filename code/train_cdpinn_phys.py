# -*- coding: utf-8 -*-
"""공간 CD-PINN — 좌표망 (x,y,t,조건)→위험량 + 이류-확산 물리항(PDE residual) + 계수 discovery(u,v,D).
저장소 CD-PINN(1D 시간+물리항)의 공간 확장. 데이터 손실 + λ·물리 손실. 동일 held-out 비교."""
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
LAM = 0.05          # 물리 손실 가중
NCOLL = 20000       # 물리 collocation 표본


class CDPINN(nn.Module):   # 매끈한 좌표망 + 학습 물리계수 (u,v,D)
    def __init__(self, ncond, hid=64, depth=4):
        super().__init__()
        L = [nn.Linear(3 + ncond, hid), nn.Tanh()]
        for _ in range(depth - 1): L += [nn.Linear(hid, hid), nn.Tanh()]
        L += [nn.Linear(hid, 1)]
        self.net = nn.Sequential(*L)
        self.log_D = nn.Parameter(torch.tensor(-3.0))   # D>0
        self.uv = nn.Parameter(torch.zeros(2))          # 이류 속도
    def forward(self, xytc):
        return torch.nn.functional.softplus(self.net(xytc))   # c>=0
    def phys_residual(self, xyt, cond):
        xyt = xyt.clone().requires_grad_(True)
        inp = torch.cat([xyt, cond], 1)
        c = self.forward(inp)
        g = torch.autograd.grad(c, xyt, torch.ones_like(c), create_graph=True)[0]
        cx, cy, ct = g[:, 0:1], g[:, 1:2], g[:, 2:3]
        cxx = torch.autograd.grad(cx, xyt, torch.ones_like(cx), create_graph=True)[0][:, 0:1]
        cyy = torch.autograd.grad(cy, xyt, torch.ones_like(cy), create_graph=True)[0][:, 1:2]
        D = torch.exp(self.log_D)
        return ct + self.uv[0] * cx + self.uv[1] * cy - D * (cxx + cyy)


def build_data(sc):
    grid = sc["grids"][0]; X = []; Y = []
    for src in sc["sources"]:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
        for k in range(k0, nt):
            if k % 2 != 0: continue
            G = cv(k, grid); gx, gy = grid
            xs = (np.arange(gx) + .5) / gx; ys = (np.arange(gy) + .5) / gy
            xx, yy = np.meshgrid(xs, ys, indexing="ij")
            tn = times[k] / times[-1]
            feat = np.concatenate([np.stack([xx.ravel(), yy.ravel(), np.full(gx*gy, tn)], 1),
                                   np.tile(src["cond"], (gx*gy, 1))], 1)
            X.append(feat); Y.append(G.ravel())
    X = np.concatenate(X).astype(np.float32); Y = np.concatenate(Y).astype(np.float32)
    S = max(np.percentile(Y, 99), 1e-6)                 # 정규화 스케일
    return X, (Y / S).astype(np.float32), S


def train(sc, epochs=150):
    X, Yn, S = build_data(sc); ncond = X.shape[1] - 3
    m = CDPINN(ncond); opt = torch.optim.Adam(m.parameters(), 2e-3); mse = nn.MSELoss()
    Xt = torch.tensor(X); Yt = torch.tensor(Yn).unsqueeze(1); n = len(X); bs = 4096
    for ep in range(epochs):
        idx = torch.randperm(n)
        for b in range(0, n, bs):
            j = idx[b:b+bs]; opt.zero_grad()
            pred = m(Xt[j]); ld = mse(pred, Yt[j])
            cj = idx[torch.randint(0, n, (min(NCOLL, n)//8,))]     # 물리 collocation(부분)
            res = m.phys_residual(Xt[cj, :3], Xt[cj, 3:])
            lp = (res ** 2).mean()
            (ld + LAM * lp).backward(); opt.step()
    return m, S, ncond


def predict(m, S, grid, tn, cond):
    gx, gy = grid; xs = (np.arange(gx)+.5)/gx; ys = (np.arange(gy)+.5)/gy
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    feat = np.concatenate([np.stack([xx.ravel(), yy.ravel(), np.full(gx*gy, tn)], 1),
                           np.tile(cond, (gx*gy, 1))], 1).astype(np.float32)
    with torch.no_grad(): pr = m(torch.tensor(feat)).numpy().ravel()
    return np.clip(pr * S, 0, None).reshape(gx, gy)


def main():
    manifest = [["sample_id", "scenario", "source", "timestep_s", "grid", "split",
                 "precision", "recall", "iou", "mIoU", "TP", "FP", "FN"]]
    coeffs = {}; sid = 0; t0 = time.time()
    for sc in SCEN:
        m, S, ncond = train(sc)
        D = float(torch.exp(m.log_D)); uv = m.uv.detach().numpy().tolist()
        coeffs[sc["scn"]] = {"D": round(D, 4), "u": round(uv[0], 4), "v": round(uv[1], 4)}
        print(f"[{sc['scn']}] 학습완료 · 계수 D={D:.3f} u={uv[0]:.2f} v={uv[1]:.2f} · {time.time()-t0:.0f}s", flush=True)
        for src in sc["sources"]:
            data, times, cv = load_src(src); nt = len(times); k0 = int(0.3*nt)
            for k in range(k0, nt):
                split = "test" if k % 2 == 1 else "train"
                for grid in sc["grids"]:
                    G = cv(k, grid); Gg = grade(G, sc["bins"]); G_hr = Gg >= HIRISK
                    P = predict(m, S, grid, times[k]/times[-1], src["cond"])
                    Pg = grade(P, sc["bins"]); P_hr = Pg >= HIRISK
                    TP, FP, FN, pr, rc, io = metrics(P_hr, G_hr); mi, _ = miou(Pg, Gg)
                    manifest.append([sid, sc["scn"], src["id"], f"{times[k]:.0f}", f"{grid[0]}x{grid[1]}", split,
                                     round(pr, 4), round(rc, 4), round(io, 4), round(mi, 4), TP, FP, FN])
                    sid += 1
    with open(OUT/"manifest_cdpinn.csv", "w", newline="") as f: csv.writer(f).writerows(manifest)
    rows = manifest[1:]; H = manifest[0]
    scn = np.array([r[H.index("scenario")] for r in rows]); split = np.array([r[H.index("split")] for r in rows])
    iou = np.array([r[H.index("iou")] for r in rows], float); prec = np.array([r[H.index("precision")] for r in rows], float)
    mio = np.array([r[H.index("mIoU")] for r in rows], float)
    def agg(mask):
        return dict(n=int(mask.sum()), precision=round(float(np.nanmean(prec[mask])), 4),
                    iou=round(float(np.nanmean(iou[mask])), 4), iou_std=round(float(np.nanstd(iou[mask])), 4),
                    mIoU=round(float(np.nanmean(mio[mask])), 4))
    te = split == "test"
    summary = dict(n_samples=len(rows), model="공간 CD-PINN(이류-확산 물리항)", coeffs=coeffs,
                   test_only=agg(te), per_scenario_test={s: agg((scn == s) & te) for s in ("가스", "터널", "창고")})
    json.dump(summary, open(OUT/"dataset_cdpinn_summary.json", "w"), ensure_ascii=False, indent=2)
    print("총", len(rows), "| CD-PINN test-only:", summary["test_only"])
    print("계수:", json.dumps(coeffs, ensure_ascii=False))


if __name__ == "__main__":
    main()
