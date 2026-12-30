# -*- coding: utf-8 -*-
"""usage: python code/research_runner16_d0.py THREADS SEED
Sensitivity of the distance gate to d0 and of the fixed hybrid to the blend weight w,
on the fire families with the runner13/15 protocol (seed 0). One CNN training per split is
reused for all d0/w values, so this is cheap. Output: validation/sens_d0_w.json"""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
FAM = {"tunnel": 1, "warehouse": 2}; D0S = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5); WS = (0.0, 0.25, 0.5, 0.75, 1.0)
ROOT = Path(__file__).resolve().parent.parent
def frames(sc, srcs, par=None):
    grid = sc["grids"][0]; out = []
    for src in srcs:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
        for k in range(k0, nt):
            if par is not None and k % 2 != par: continue
            out.append((src, times[k] / times[-1], cv(k, grid)))
    return out, grid
def train_cnn(sc, srcs):
    fr, grid = frames(sc, srcs, 0)
    X = np.stack([make_input(grid, tn, s["cond"]) for s, tn, G in fr]).astype(np.float32)
    Y = np.stack([np.log1p(np.clip(G, 0, None))[None] for s, tn, G in fr]).astype(np.float32)
    mu = float(Y.mean()); sd = float(Y.std()) + 1e-8; m = make_cnn(X.shape[1], 128, 3, False)
    opt = torch.optim.Adam(m.parameters(), 2e-3); lf = nn.MSELoss(); Xt = torch.tensor(X); Yt = torch.tensor((Y - mu) / sd); n = len(fr)
    for ep in range(250):
        idx = torch.randperm(n)
        for b in range(0, n, 64):
            j = idx[b:b + 64]; opt.zero_grad(); lf(m(Xt[j]), Yt[j]).backward(); opt.step()
    return m, mu, sd, grid
def cpred(m, grid, tn, cond, mu, sd):
    with torch.no_grad(): pr = m(torch.tensor(make_input(grid, tn, cond))[None]).numpy()[0, 0]
    return np.clip(np.expm1(pr * sd + mu), 0, None)
def npred(trf, cond, tn):
    best = None; bd = 1e9
    for s, t, G in trf:
        d = np.sum((np.array(s["cond"]) - np.array(cond)) ** 2) + (t - tn) ** 2
        if d < bd: bd = d; best = G
    return best, bd
def evaluate(sc, te_fr, m, mu, sd, grid, trf):
    per = {}
    for s, tn, G in te_fr:
        Ghr = grade(G, sc["bins"]) >= HIRISK; c = cpred(m, grid, tn, s["cond"], mu, sd); nn_, dist = npred(trf, s["cond"], tn)
        row = {}
        for w in WS: row[f"w{w}"] = metrics(grade(w * c + (1 - w) * nn_, sc["bins"]) >= HIRISK, Ghr)[5]
        for d0 in D0S:
            a = dist / (dist + d0); row[f"d0_{d0}"] = metrics(grade(a * c + (1 - a) * nn_, sc["bins"]) >= HIRISK, Ghr)[5]
        per.setdefault(s["id"], []).append(row)
    return per
t0 = time.time(); cond = {"interp": {}, "extrap": {}}
for fam, idx in FAM.items():
    sc = SCEN[idx]; srcs = sc["sources"]
    m, mu, sd, grid = train_cnn(sc, srcs); per = evaluate(sc, frames(sc, srcs, 1)[0], m, mu, sd, grid, frames(sc, srcs, 0)[0])
    for cid, rows in per.items(): cond["interp"][cid] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    for f in range(4):
        te = [s for i, s in enumerate(srcs) if i % 4 == f]; trc = [s for i, s in enumerate(srcs) if i % 4 != f]
        if not te or len(trc) < 3: continue
        m, mu, sd, grid = train_cnn(sc, trc); per = evaluate(sc, frames(sc, te)[0], m, mu, sd, grid, frames(sc, trc, 0)[0])
        for cid, rows in per.items(): cond["extrap"][cid] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print(fam, "done", round((time.time() - t0) / 60, 1), "min", flush=True)
OUT = {"unit": "condition-macro IoU over 23 fire conditions (mean, sd)", "n_conditions": {p: len(cond[p]) for p in cond}}
for p in cond:
    keys = list(next(iter(cond[p].values())).keys())
    OUT[p] = {k: [round(float(np.mean([cond[p][c][k] for c in cond[p]])), 3), round(float(np.std([cond[p][c][k] for c in cond[p]])), 3)] for k in keys}
OUT["meta"] = {"minutes": round((time.time() - t0) / 60, 1), "D0S": D0S, "WS": WS, "note": "w=1 -> pure CNN, w=0 -> pure retrieval, w=0.5 -> fixed hybrid; d0 -> distance gate"}
OUT["meta"]["seed"] = SEED
json.dump(OUT, open(ROOT / f"validation/sens_d0_w_seed{SEED}.json", "w"), ensure_ascii=False, indent=1)
for p in cond: print(p, {k: v[0] for k, v in OUT[p].items()})
print(f"saved validation/sens_d0_w_seed{SEED}.json")
