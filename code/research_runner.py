# -*- coding: utf-8 -*-
"""자동 연구 러너 — 대체모델 실험 큐를 순차 실행하고 결과를 디스크에 누적 기록.
실험: CNN 구조 스윕 · 학습곡선(조건수) · 물리항 λ 스윕 · U-Net. 각 결과 → research_log.jsonl/.md.
견고성: 실험별 try/except, 결과 즉시 flush. python code/research_runner.py [batch]"""
from __future__ import annotations
import sys, json, time, traceback
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import coarsen, grade, metrics, miou, HIRISK, load_src, SCEN
from train_cnn import make_input

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
LOGJ = OUT/"research_log.jsonl"; LOGM = OUT/"research_log.md"


def now(): return time.strftime("%H:%M:%S")


def log(rec):
    with open(LOGJ, "a") as f: f.write(json.dumps(rec, ensure_ascii=False)+"\n")
    new = not LOGM.exists()
    with open(LOGM, "a") as f:
        if new: f.write("# 자동 연구 로그\n\n| 시각 | 실험 | 구성 | Precision | IoU | mIoU | 비고 |\n|---|---|---|---|---|---|---|\n")
        f.write(f"| {rec.get('time','')} | {rec.get('exp','')} | {rec.get('cfg','')} | "
                f"{rec.get('precision','')} | {rec.get('iou','')} | {rec.get('mIoU','')} | {rec.get('note','')} |\n")
    print(f"[{rec.get('time')}] {rec.get('exp')} {rec.get('cfg')} -> Prec {rec.get('precision')} IoU {rec.get('iou')}", flush=True)


def make_cnn(cin, width, depth, unet=False):
    if unet:
        return UNet(cin, width)
    L = [nn.Conv2d(cin, width, 3, padding=1), nn.ReLU()]
    for _ in range(depth-1): L += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU()]
    L += [nn.Conv2d(width, 1, 3, padding=1)]
    return nn.Sequential(*L)


class UNet(nn.Module):     # 소형 U-Net (down1-up1)
    def __init__(self, cin, w=48):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, w, 3, padding=1), nn.ReLU())
        self.pool = nn.MaxPool2d(2)
        self.e2 = nn.Sequential(nn.Conv2d(w, 2*w, 3, padding=1), nn.ReLU(), nn.Conv2d(2*w, 2*w, 3, padding=1), nn.ReLU())
        self.up = nn.ConvTranspose2d(2*w, w, 2, stride=2)
        self.d1 = nn.Sequential(nn.Conv2d(2*w, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, 1, 3, padding=1))
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1))
        u = self.up(e2)
        if u.shape[-2:] != e1.shape[-2:]:
            u = F.interpolate(u, size=e1.shape[-2:], mode="nearest")
        return self.d1(torch.cat([u, e1], 1))


def build(sc, srcs, split_parity=0):
    grid = sc["grids"][0]; X = []; Y = []
    for src in srcs:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3*nt)
        for k in range(k0, nt):
            if k % 2 != split_parity: continue
            G = cv(k, grid)
            X.append(make_input(grid, times[k]/times[-1], src["cond"]))
            Y.append(np.log1p(np.clip(G, 0, None))[None])
    return np.stack(X).astype(np.float32), np.stack(Y).astype(np.float32)


def eval_model(m, sc, srcs, mu, sd):
    P, I, M = [], [], []
    grid = sc["grids"][0]
    for src in srcs:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3*nt)
        for k in range(k0, nt):
            if k % 2 != 1: continue                    # 시간 held-out
            G = cv(k, grid); Gg = grade(G, sc["bins"]); Ghr = Gg >= HIRISK
            xin = torch.tensor(make_input(grid, times[k]/times[-1], src["cond"]))[None]
            with torch.no_grad(): pr = m(xin).numpy()[0, 0]
            Pp = np.clip(np.expm1(pr*sd+mu), 0, None); Pg = grade(Pp, sc["bins"]); Phr = Pg >= HIRISK
            _, _, _, p, r, io = metrics(Phr, Ghr); mi, _ = miou(Pg, Gg)
            P.append(p); I.append(io); M.append(mi)
    return P, I, M


def run_cnn(width, depth, unet, n_cond=None, epochs=250):
    """3 시나리오 학습·평가 → 전체 held-out 집계."""
    allP, allI, allM = [], [], []
    for sc in SCEN:
        srcs = sc["sources"] if n_cond is None else sc["sources"][:max(2, int(round(n_cond*len(sc["sources"])/54)))]
        X, Y = build(sc, srcs); mu = float(Y.mean()); sd = float(Y.std())+1e-8
        m = make_cnn(X.shape[1], width, depth, unet); opt = torch.optim.Adam(m.parameters(), 2e-3); lf = nn.MSELoss()
        Xt = torch.tensor(X); Yt = torch.tensor((Y-mu)/sd); n = len(X); bs = 64
        for ep in range(epochs):
            idx = torch.randperm(n)
            for b in range(0, n, bs):
                j = idx[b:b+bs]; opt.zero_grad(); lf(m(Xt[j]), Yt[j]).backward(); opt.step()
        P, I, M = eval_model(m, sc, srcs, mu, sd); allP += P; allI += I; allM += M
    return round(float(np.nanmean(allP)), 4), round(float(np.nanmean(allI)), 4), round(float(np.nanmean(allM)), 4)


QUEUE = []
# 1) CNN 구조 스윕
for w in (32, 64, 128):
    for dp in (3, 4, 5):
        QUEUE.append(("CNN구조", f"w{w}_d{dp}", dict(width=w, depth=dp, unet=False)))
# 2) U-Net
QUEUE.append(("UNet", "w48", dict(width=48, depth=0, unet=True)))
# 3) 학습곡선(조건 수)
for nc in (10, 20, 30, 40, 54):
    QUEUE.append(("학습곡선", f"cond{nc}", dict(width=64, depth=4, unet=False, n_cond=nc)))


def main():
    t0 = time.time()
    log({"time": now(), "exp": "START", "cfg": f"queue={len(QUEUE)}", "precision": "", "iou": "", "mIoU": "", "note": "자동 러너 시작"})
    for name, cfg, kw in QUEUE:
        try:
            p, i, m = run_cnn(**kw)
            log({"time": now(), "exp": name, "cfg": cfg, "precision": p, "iou": i, "mIoU": m,
                 "note": f"{(time.time()-t0)/60:.0f}min"})
        except Exception as e:
            log({"time": now(), "exp": name, "cfg": cfg, "precision": "ERR", "iou": "", "mIoU": "",
                 "note": str(e)[:60]})
            traceback.print_exc()
    log({"time": now(), "exp": "DONE", "cfg": f"{(time.time()-t0)/60:.0f}min", "precision": "", "iou": "", "mIoU": "", "note": "배치 완료"})


if __name__ == "__main__":
    main()
