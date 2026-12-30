# -*- coding: utf-8 -*-
"""NETWORK-hero re-run of the corpus benchmark (tunnel / warehouse / gas), same protocol and
per-instance record schema as research_runner15, with three network predictors and the lookup
baselines kept only for comparison:
  cnn     : fully convolutional CNN (width 128, depth 3)                 [network]
  unet    : small U-Net (width 48)                                      [network]
  cnn_ra  : retrieval-augmented CNN, nearest training field as an INPUT channel, self-excluded
            during training so the network must learn a correction, not a copy  [network]
  nn      : corpus lookup (baseline);  hyb05 / gated : output blends of cnn and nn (baselines)
Disagreement indicator: cnn vs cnn_ra (both networks); legacy cnn-vs-nn kept as dis_hyb.
  python code/research_runner17.py --seed 0 --grid 0 --threads 4
Output: validation/runner17_seed{seed}_grid{grid}.json"""
import sys, time, json, argparse
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--grid", type=int, default=0)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--fams", default="gas,tunnel,warehouse"); ap.add_argument("--epochs", type=int, default=250); A = ap.parse_args()
torch.manual_seed(A.seed); np.random.seed(A.seed); torch.set_num_threads(A.threads)
FAM = {"gas": 0, "tunnel": 1, "warehouse": 2}; D0 = 0.05
MODELS = ("cnn", "unet", "cnn_ra", "nn", "hyb05", "gated"); THR = (1, 2, 3)
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "validation" / f"runner17_seed{A.seed}_grid{A.grid}.json"

def frames(sc, srcs, par=None):
    grid = sc["grids"][A.grid]; out = []
    for src in srcs:
        data, times, cv = load_src(src); nt = len(times); k0 = int(0.3 * nt)
        for k in range(k0, nt):
            if par is not None and k % 2 != par: continue
            out.append({"src": src, "cond": src["cond"], "tn": times[k] / times[-1], "G": cv(k, grid)})
    return out, grid

def npred(trf, r, exclude_self=False, other_cond=False):
    """nearest training field. other_cond=True restricts the neighbour to OTHER conditions, so that the
    cnn_ra input can never be an adjacent frame of the same condition (used for cnn_ra in both
    training and testing; the plain retrieval baseline keeps the unrestricted lookup)."""
    cv = np.array(r["cond"]); best = None; bd = 1e9
    for s in trf:
        if exclude_self and s is r: continue
        if other_cond and s["src"]["id"] == r["src"]["id"]: continue
        d = np.sum((np.array(s["cond"]) - cv) ** 2) + (s["tn"] - r["tn"]) ** 2
        if d < bd: bd = d; best = s["G"]
    return best, bd

def ra_input(grid, r, nbr, mu, sd):
    return np.concatenate([make_input(grid, r["tn"], r["cond"]), ((np.log1p(np.clip(nbr, 0, None)) - mu) / sd)[None].astype(np.float32)], 0)

def fit(X, Y, mu, sd, unet=False):
    m = make_cnn(X.shape[1], 48 if unet else 128, 3, unet); opt = torch.optim.Adam(m.parameters(), 2e-3); lf = nn.MSELoss()
    Xt = torch.tensor(X); Yt = torch.tensor((Y - mu) / sd); n = len(X)
    for ep in range(A.epochs):
        idx = torch.randperm(n)
        for b in range(0, n, 64):
            j = idx[b:b + 64]; opt.zero_grad(); lf(m(Xt[j]), Yt[j]).backward(); opt.step()
    return m

def train_all(tr, grid):
    Y = np.stack([np.log1p(np.clip(r["G"], 0, None))[None] for r in tr]).astype(np.float32); mu = float(Y.mean()); sd = float(Y.std()) + 1e-8
    t0 = time.time(); X = np.stack([make_input(grid, r["tn"], r["cond"]) for r in tr]).astype(np.float32)
    m = fit(X, Y, mu, sd); t1 = time.time(); u = fit(X, Y, mu, sd, unet=True); t2 = time.time()
    Xr = np.stack([ra_input(grid, r, npred(tr, r, other_cond=True)[0], mu, sd) for r in tr]).astype(np.float32); ra = fit(Xr, Y, mu, sd); t3 = time.time()
    return (m, u, ra), mu, sd, {"cnn_s": round(t1 - t0, 1), "unet_s": round(t2 - t1, 1), "cnn_ra_s": round(t3 - t2, 1), "n_train": len(tr)}

def pred(m, grid, r, mu, sd, nbr=None):
    x = make_input(grid, r["tn"], r["cond"]) if nbr is None else ra_input(grid, r, nbr, mu, sd)
    with torch.no_grad(): pr = m(torch.tensor(x)[None]).numpy()[0, 0]
    return np.clip(np.expm1(pr * sd + mu), 0, None)

def timing(models, grid, trf, r, mu, sd, n=100):
    m, u, ra = models; out = {}
    for name, f in (("cnn", lambda: pred(m, grid, r, mu, sd)), ("unet", lambda: pred(u, grid, r, mu, sd)), ("retrieval", lambda: npred(trf, r)), ("cnn_ra", lambda: pred(ra, grid, r, mu, sd, nbr=npred(trf, r, other_cond=True)[0]))):
        for _ in range(10): f()
        t0 = time.perf_counter()
        for _ in range(n): f()
        out[name + "_ms"] = round((time.perf_counter() - t0) / n * 1e3, 3)
    out.update({"corpus_size": len(trf), "grid": list(grid), "threads": A.threads}); return out

def evaluate(sc, te, trf, models, mu, sd, grid, fam, proto, fold):
    m, u, ra = models; recs = []
    for r in te:
        Gg = grade(r["G"], sc["bins"]); nn_, dist = npred(trf, r); a = float(dist / (dist + D0)); nbr_oc = npred(trf, r, other_cond=True)[0]
        c = pred(m, grid, r, mu, sd); uu = pred(u, grid, r, mu, sd); cra = pred(ra, grid, r, mu, sd, nbr=nbr_oc if nbr_oc is not None else nn_)
        preds = {"cnn": c, "unet": uu, "cnn_ra": cra, "nn": nn_, "hyb05": 0.5 * (c + nn_), "gated": a * c + (1 - a) * nn_}; Pg = {k: grade(v, sc["bins"]) for k, v in preds.items()}
        rec = {"fam": fam, "cond": r["src"]["id"], "proto": proto, "fold": fold, "tn": round(float(r["tn"]), 4), "dist": round(float(dist), 5), "dens": {}, "m": {k: {} for k in MODELS}, "dis": {}, "dis_hyb": {}, "cells": int(Gg.size)}
        for thr in THR:
            Ghr = Gg >= thr; rec["dens"][thr] = round(float(Ghr.mean()), 4)
            for k in MODELS:
                TP, FP, FN, p, rc, io = metrics(Pg[k] >= thr, Ghr); f1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 1.0
                rec["m"][k][thr] = [round(p, 4), round(rc, 4), round(io, 4), round(f1, 4), TP, FP, FN]
            cm = Pg["cnn"] >= thr; rm_ = Pg["cnn_ra"] >= thr; Em = rm_ != Ghr; Dm = cm != rm_; rec["dis"][thr] = [int(Em.sum()), int(Dm.sum()), int((Em & Dm).sum())]
            nm = Pg["nn"] >= thr; hm = Pg["hyb05"] >= thr; Eh = hm != Ghr; Dh = cm != nm; rec["dis_hyb"][thr] = [int(Eh.sum()), int(Dh.sum()), int((Eh & Dh).sum())]
        recs.append(rec)
    return recs

t_all = time.time(); RECS = []; TIMING = {}; TRAIN = {}
for fam in A.fams.split(","):
    sc = SCEN[FAM[fam]]; srcs = sc["sources"]
    trf, grid = frames(sc, srcs, 0); te = frames(sc, srcs, 1)[0]
    models, mu, sd, tt = train_all(trf, grid); RECS += evaluate(sc, te, trf, models, mu, sd, grid, fam, "interp", -1); TRAIN[f"{fam}/interp"] = tt
    TIMING[fam] = timing(models, grid, trf, te[len(te) // 2], mu, sd)
    for f in range(4):
        tes = [s for i, s in enumerate(srcs) if i % 4 == f]; trc = [s for i, s in enumerate(srcs) if i % 4 != f]
        if not tes or len(trc) < 3: continue
        trf = frames(sc, trc, 0)[0]; te = frames(sc, tes)[0]; models, mu, sd, tt = train_all(trf, grid)
        RECS += evaluate(sc, te, trf, models, mu, sd, grid, fam, "extrap", f); TRAIN[f"{fam}/extrap{f}"] = tt
    for p in ("interp", "extrap"):
        sub = [r for r in RECS if r["fam"] == fam and r["proto"] == p]
        print(f"[seed{A.seed} grid{A.grid} {fam} {p}] N={len(sub)} " + " ".join(f"{k} {np.mean([r['m'][k][HIRISK][2] for r in sub]):.3f}" for k in MODELS) + f" | {(time.time()-t_all)/60:.1f} min", flush=True)
json.dump({"meta": {"seed": A.seed, "grid_index": A.grid, "threads": A.threads, "d0": D0, "epochs": A.epochs, "hirisk": HIRISK, "thresholds": list(THR), "models": list(MODELS),
                    "minutes": round((time.time() - t_all) / 60, 1), "record_fields": "m[model][thr]=[P,R,IoU,F1,TP,FP,FN]; dis[thr]=cnn-vs-cnn_ra disagreement vs cnn_ra error [err,flag,caught]; dis_hyb = legacy cnn-vs-nn vs hybrid error"},
           "timing": TIMING, "train": TRAIN, "records": RECS}, open(OUT, "w"), ensure_ascii=False)
print("saved", OUT, "records", len(RECS), "in", round((time.time() - t_all) / 60, 1), "min")
