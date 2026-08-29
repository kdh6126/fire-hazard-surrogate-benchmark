# -*- coding: utf-8 -*-
"""CD-PICNN — Coefficient-Discovery Physics-Informed CNN.
CNN 백본(조건 조건화) + 하이퍼네트워크가 조건→이류·확산 계수(u,v,D) discovery + 유한차분 PDE 잔차.
핵심 실험: 조건-외삽(leave-condition-out)에서 물리항(CD-PICNN) vs 순수 CNN(λ=0) 비교."""
from __future__ import annotations
import sys, csv, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import coarsen, grade, metrics, miou, HIRISK, load_src, SCEN
from train_cnn import make_input

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
DT = 0.03            # 물리 잔차용 정규화 시간차
LAM = 0.1            # 물리 손실 가중


class Backbone(nn.Module):
    def __init__(self, cin, hid=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, 1, 3, padding=1))
    def forward(self, x): return F.softplus(self.net(x))     # 필드>=0


class Hyper(nn.Module):        # 조건 -> (u, v, logD) : 계수 discovery
    def __init__(self, ncond, hid=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(ncond, hid), nn.Tanh(), nn.Linear(hid, 3))
    def forward(self, cond):
        o = self.net(cond); return o[:, 0:1], o[:, 1:2], o[:, 2:3]   # u,v,logD


def fd(c):     # 유한차분 공간미분 (B,1,H,W)
    cx = torch.zeros_like(c); cy = torch.zeros_like(c); cxx = torch.zeros_like(c); cyy = torch.zeros_like(c)
    cx[:, :, 1:-1, :] = (c[:, :, 2:, :] - c[:, :, :-2, :]) / 2
    cy[:, :, :, 1:-1] = (c[:, :, :, 2:] - c[:, :, :, :-2]) / 2
    cxx[:, :, 1:-1, :] = c[:, :, 2:, :] - 2 * c[:, :, 1:-1, :] + c[:, :, :-2, :]
    cyy[:, :, :, 1:-1] = c[:, :, :, 2:] - 2 * c[:, :, :, 1:-1] + c[:, :, :, :-2]
    return cx, cy, cxx, cyy


def build_frames(sc, srcs):
    """조건 목록 srcs의 짝수 frame → (입력이미지, 정답필드, 조건벡터, tn)."""
    grid = sc["grids"][0]; rows = []
    for src in srcs:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
        for k in range(k0, nt):
            if k % 2 != 0: continue
            G = cv(k, grid); tn = times[k] / times[-1]
            rows.append((make_input(grid, tn, src["cond"]), G, np.array(src["cond"], np.float32), tn, grid))
    return rows


def train(sc, srcs, lam):
    rows = build_frames(sc, srcs)
    X = torch.tensor(np.stack([r[0] for r in rows]))
    allY = np.stack([r[1] for r in rows]); S = max(np.percentile(allY, 99), 1e-6)
    Y = torch.tensor((np.log1p(np.clip(allY, 0, None)))[:, None].astype(np.float32))
    C = torch.tensor(np.stack([r[2] for r in rows]))
    T = np.array([r[3] for r in rows], np.float32); grid = rows[0][4]
    cin = X.shape[1]; ncond = C.shape[1]
    bb = Backbone(cin); hy = Hyper(ncond)
    opt = torch.optim.Adam(list(bb.parameters()) + list(hy.parameters()), 2e-3)
    mse = nn.MSELoss(); n = len(rows); bs = 64
    mu = float(Y.mean()); sd = float(Y.std()) + 1e-8
    Yn = (Y - mu) / sd
    for ep in range(300):
        idx = torch.randperm(n)
        for b in range(0, n, bs):
            j = idx[b:b + bs]; opt.zero_grad()
            pred = bb(X[j])
            ld = mse((torch.log1p(pred) - mu) / sd, Yn[j])       # 데이터 손실(log 표준화)
            loss = ld
            if lam > 0:                                          # 물리 손실(유한차분 이류-확산)
                Xj = X[j].clone()
                ti = Xj[:, 2:3]                                  # 시간 채널
                c1 = bb(Xj)
                Xj2 = Xj.clone(); Xj2[:, 2:3] = ti + DT
                c2 = bb(Xj2)
                ct = (c2 - c1) / DT
                cx, cy, cxx, cyy = fd(c1)
                u, v, logD = hy(C[j]); D = torch.exp(logD)
                u = u[:, :, None, None]; v = v[:, :, None, None]; D = D[:, :, None, None]
                res = ct + u * cx + v * cy - D * (cxx + cyy)
                lp = (res[:, :, 1:-1, 1:-1] ** 2).mean()
                loss = ld + lam * lp
            loss.backward(); opt.step()
    return bb, hy, S


def predict(bb, grid, tn, cond):
    xin = torch.tensor(make_input(grid, tn, cond))[None]
    with torch.no_grad(): pr = bb(xin).numpy()[0, 0]
    return np.clip(pr, 0, None)


def eval_on(bb, sc, srcs, tag, manifest, sid):
    for src in srcs:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
        for k in range(k0, nt):
            grid = sc["grids"][0]
            G = cv(k, grid); Gg = grade(G, sc["bins"]); G_hr = Gg >= HIRISK
            P = predict(bb, grid, times[k] / times[-1], src["cond"]); Pg = grade(P, sc["bins"]); P_hr = Pg >= HIRISK
            TP, FP, FN, pr, rc, io = metrics(P_hr, G_hr); mi, _ = miou(Pg, Gg)
            manifest.append([sid[0], sc["scn"], src["id"], f"{times[k]:.0f}", tag,
                             round(pr, 4), round(io, 4), round(mi, 4)]); sid[0] += 1


def main():
    manifest = [["sample_id", "scenario", "source", "timestep_s", "model", "precision", "iou", "mIoU"]]
    coeffs = {}; sid = [0]; t0 = time.time()
    for sc in SCEN:
        srcs = sc["sources"]
        test_srcs = [s for i, s in enumerate(srcs) if i % 4 == 3]     # 조건-외삽 held-out(~25%)
        train_srcs = [s for i, s in enumerate(srcs) if i % 4 != 3]
        # (A) 순수 CNN (lam=0), (B) CD-PICNN (lam>0)
        bbA, _, _ = train(sc, train_srcs, lam=0.0)
        eval_on(bbA, sc, test_srcs, "CNN(외삽)", manifest, sid)
        bbB, hyB, _ = train(sc, train_srcs, lam=LAM)
        eval_on(bbB, sc, test_srcs, "CD-PICNN(외삽)", manifest, sid)
        # 학습된 계수(외삽 조건)
        with torch.no_grad():
            cc = {s["id"]: [float(x) for x in (lambda u, v, lD: (u.item(), v.item(), float(torch.exp(lD))))(*hyB(torch.tensor(s["cond"], dtype=torch.float32)[None]))] for s in test_srcs}
        coeffs[sc["scn"]] = cc
        print(f"[{sc['scn']}] 외삽 {len(test_srcs)}조건 · {time.time()-t0:.0f}s", flush=True)
    with open(OUT/"manifest_extrap.csv", "w", newline="") as f: csv.writer(f).writerows(manifest)
    rows = manifest[1:]; H = manifest[0]
    scn = np.array([r[1] for r in rows]); mdl = np.array([r[4] for r in rows])
    iou = np.array([r[6] for r in rows], float); prec = np.array([r[5] for r in rows], float); mio = np.array([r[7] for r in rows], float)
    def agg(m):
        return dict(n=int(m.sum()), precision=round(float(np.nanmean(prec[m])), 4),
                    iou=round(float(np.nanmean(iou[m])), 4), mIoU=round(float(np.nanmean(mio[m])), 4))
    summary = {"protocol": "leave-condition-out(조건 외삽)", "coeffs": coeffs,
               "CNN": agg(mdl == "CNN(외삽)"), "CD-PICNN": agg(mdl == "CD-PICNN(외삽)"),
               "per_scenario": {s: {"CNN": agg((scn == s) & (mdl == "CNN(외삽)")),
                                    "CD-PICNN": agg((scn == s) & (mdl == "CD-PICNN(외삽)"))} for s in ("가스", "터널", "창고")}}
    json.dump(summary, open(OUT/"dataset_extrap_summary.json", "w"), ensure_ascii=False, indent=2)
    print("조건-외삽 CNN:", summary["CNN"], "| CD-PICNN:", summary["CD-PICNN"])


if __name__ == "__main__":
    main()
