# -*- coding: utf-8 -*-
"""Repeated random-subsampling data-density sweep on the simulator corpus (tunnel + warehouse fire families),
replacing the single deterministic split of research_runner12 (reviewer R2-15).
For every held-out fraction (number of training conditions per family) we draw R random train/test partitions
(seeded), train CNN and U-Net, and score CNN / U-Net / retrieval / fixed blend as condition-macro IoU
(grade >= 2) on the held-out conditions. Reports mean and SD over draws.
  python code/research_density_repeat.py --threads 4 --repeats 5
Output: validation/density_repeat.json"""
import sys, time, json, argparse
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--epochs", type=int, default=250); A = ap.parse_args()
torch.set_num_threads(A.threads); ROOT = Path(__file__).resolve().parent.parent
FIRE = {"tunnel": 1, "warehouse": 2}; HELD = (2, 4, 6, 8)      # held-out conditions per family (of 12 / 11)
def frames(sc, srcs, par=None):
    grid = sc["grids"][0]; out = []
    for src in srcs:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
        for k in range(k0, nt):
            if par is not None and k % 2 != par: continue
            out.append((src, times[k] / times[-1], cv(k, grid)))
    return out, grid
def fit(X, Y, mu, sd, unet):
    m = make_cnn(X.shape[1], 48 if unet else 128, 3, unet); opt = torch.optim.Adam(m.parameters(), 2e-3); lf = nn.MSELoss()
    Xt = torch.tensor(X); Yt = torch.tensor((Y - mu) / sd); n = len(X)
    for ep in range(A.epochs):
        idx = torch.randperm(n)
        for b in range(0, n, 64):
            j = idx[b:b + 64]; opt.zero_grad(); lf(m(Xt[j]), Yt[j]).backward(); opt.step()
    return m
def train(sc, srcs):
    fr, grid = frames(sc, srcs, 0)
    X = np.stack([make_input(grid, tn, s["cond"]) for s, tn, G in fr]).astype(np.float32); Y = np.stack([np.log1p(np.clip(G, 0, None))[None] for s, tn, G in fr]).astype(np.float32)
    mu = float(Y.mean()); sd = float(Y.std()) + 1e-8
    return fit(X, Y, mu, sd, False), fit(X, Y, mu, sd, True), mu, sd, grid, fr
def pred(m, grid, tn, cond, mu, sd):
    with torch.no_grad(): pr = m(torch.tensor(make_input(grid, tn, cond))[None]).numpy()[0, 0]
    return np.clip(np.expm1(pr * sd + mu), 0, None)
def nearest(trf, cond, tn):
    best = None; bd = 1e9
    for s, t, G in trf:
        d = np.sum((np.array(s["cond"]) - np.array(cond)) ** 2) + (t - tn) ** 2
        if d < bd: bd = d; best = G
    return best
OUT = {"held_out_per_family": HELD, "repeats": A.repeats, "unit": "condition-macro IoU (grade>=2) over held-out conditions of both families; mean/sd over random draws", "draws": {}}
t0 = time.time()
for h in HELD:
    draws = []
    for rep in range(A.repeats):
        rng = np.random.default_rng(1000 * h + rep); torch.manual_seed(1000 * h + rep); per_cond = {k: {} for k in ("cnn", "unet", "nn", "hyb05")}
        for fam, idx in FIRE.items():
            sc = SCEN[idx]; srcs = sc["sources"]; te_i = set(rng.choice(len(srcs), h, replace=False).tolist())
            te = [s for i, s in enumerate(srcs) if i in te_i]; tr = [s for i, s in enumerate(srcs) if i not in te_i]
            cnn, unet, mu, sd, grid, trf = train(sc, tr)
            for s, tn, G in frames(sc, te)[0]:
                Ghr = grade(G, sc["bins"]) >= HIRISK; c = pred(cnn, grid, tn, s["cond"], mu, sd); u = pred(unet, grid, tn, s["cond"], mu, sd); nn_ = nearest(trf, s["cond"], tn)
                for k, P in {"cnn": c, "unet": u, "nn": nn_, "hyb05": 0.5 * (c + nn_)}.items():
                    per_cond[k].setdefault(s["id"], []).append(metrics(grade(P, sc["bins"]) >= HIRISK, Ghr)[5])
        draws.append({k: float(np.mean([np.mean(v) for v in d.values()])) for k, d in per_cond.items()} | {"n_train_tunnel": 12 - h, "n_train_warehouse": 11 - h})
        print(f"[held {h}/family, draw {rep}] " + " ".join(f"{k} {draws[-1][k]:.3f}" for k in ("cnn", "unet", "nn", "hyb05")) + f" | {(time.time()-t0)/60:.1f} min", flush=True)
    OUT["draws"][str(h)] = draws
    OUT.setdefault("summary", {})[str(h)] = {k: [round(float(np.mean([d[k] for d in draws])), 3), round(float(np.std([d[k] for d in draws])), 3)] for k in ("cnn", "unet", "nn", "hyb05")}
OUT["minutes"] = round((time.time() - t0) / 60, 1)
json.dump(OUT, open(ROOT / "validation/density_repeat.json", "w"), indent=1); print("saved validation/density_repeat.json", OUT["summary"])
