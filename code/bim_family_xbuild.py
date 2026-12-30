# -*- coding: utf-8 -*-
"""Cross-building transfer test (second revision round, anticipating reviewer R2-1): can a predictor trained on three
buildings place the hazard of a fire in a fourth building it has never seen?
Only grid-agnostic predictors can be asked this question, so the test uses the coordinate regression (gradient-boosted
trees) with *physical* per-cell features that do not depend on the building's size or evaluation grid: offset of the cell
from the burner in metres (dx, dy, |d|), same-floor flag and floor offset, heat-release rate (normalized by the common
maximum) and normalized time. Two protocols on the doors-open families of all four buildings:
  xb          train on the even frames of three buildings, test on every frame of the fourth (all floors; the fire floor
              and the main window are selected at analysis time, as in the other protocols)
  within_phys the same physical-feature regression under leave-room-out *within* each building (4 folds, even frames of
              the other rooms), so that the effect of the feature change and the effect of the transfer can be separated
  all_phys    leave-room-out with the other rooms of *all four* buildings in training (does more building data help an
              unseen room of a building that is itself in the training set?)
Output: validation/bim2/xbuild_seed<seed>.json (eval2-style records with model key 'dreg_phys'), pred/xbuild_seed<s>_<model>_xb.npz
  python code/bim_family_xbuild.py --seeds 0,1,2 --threads 2"""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--k0", type=float, default=0.3)
ap.add_argument("--max_rows", type=int, default=2_000_000); ap.add_argument("--protocols", default="xb,within_phys,all_phys"); ap.add_argument("--tag", default="xbuild"); XA = ap.parse_args()
os.environ.setdefault("OMP_NUM_THREADS", str(XA.threads))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = [sys.argv[0], "--family", "open", "--k0", str(XA.k0), "--threads", str(XA.threads)]
import bim_family_eval2 as B
from sklearn.ensemble import HistGradientBoostingRegressor
B.HMAX = 2000.0   # common heat-release normalization across buildings
ROOT = B.ROOT; BIM = B.BIM; OUTD = B.OUTD; THR = B.THR
C3 = json.load(open(BIM / "family_v3/conditions_v3.json"))["open"]
for m, v in C3.items(): B.GRID[m] = tuple(v["cgrid"])
# ---- load the four doors-open families
DATA = {}
for model in ("Duplex", "FZK-Haus"):
    inst, conds, L = B.build(model); DATA[model] = (inst, conds, L)
C0, F0 = B.C, B.FAM; B.C, B.FAM = C3, BIM / "family_v3/open"
for model in ("Institute", "SmileyWest"):
    inst, conds, L = B.build(model); DATA[model] = (inst, conds, L)
B.C, B.FAM = C0, F0
STOREY = {"Duplex": 3.0, "FZK-Haus": 2.8, "Institute": 3.0, "SmileyWest": 2.7}   # approximate storey heights (m) for the vertical offset feature
for model, (inst, conds, L) in DATA.items(): print(f"[xbuild] {model}: {len(conds)} conditions, {len(inst)} instances, grid {B.GRID[model]}, L {L}", flush=True)

def phys_features(model, r):
    gx, gy = B.GRID[model]; Lx, Ly = DATA[model][2]
    xs = (np.arange(gx) + .5) / gx * Lx; ys = (np.arange(gy) + .5) / gy * Ly; xc, yc = np.meshgrid(xs, ys, indexing="ij")
    fx, fy, ff, hr, mf = r["cv"]; fxm, fym = fx * Lx, fy * Ly
    dx = xc - fxm; dy = yc - fym; d = np.sqrt(dx ** 2 + dy ** 2)
    dz = (r["floor"] - r["firefloor"]) * STOREY[model]
    feats = [dx, dy, d, np.abs(dx), np.abs(dy), np.full_like(xc, float(r["floor"] == r["firefloor"])), np.full_like(xc, dz), np.full_like(xc, hr), np.full_like(xc, r["tn"])]
    return np.stack([f.ravel() for f in feats], 1).astype(np.float32)

def fit_phys(train, seed):
    rng = np.random.default_rng(seed)
    X = np.concatenate([phys_features(m, r) for m, r in train]); Y = np.concatenate([np.log1p(np.clip(r["G"], 0, None)).ravel() for m, r in train]).astype(np.float32)
    mu = float(Y.mean()); sd = float(Y.std()) + 1e-8; Y = (Y - mu) / sd
    if len(X) > XA.max_rows:
        sel = rng.choice(len(X), XA.max_rows, replace=False); X, Y = X[sel], Y[sel]
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, max_leaf_nodes=63, random_state=seed); reg.fit(X, Y)
    return reg, mu, sd

def predict(reg, mu, sd, model, r):
    pr = reg.predict(phys_features(model, r)).reshape(B.GRID[model]); return np.clip(np.expm1(pr * sd + mu), 0, None)

def run_eval(reg, mu, sd, model, te, proto, fold, recs, store=None):
    for r in te:
        G = r["G"]; Gg = {tk: G >= thr for tk, thr in THR.items()}; P = predict(reg, mu, sd, model, r)
        rec = {"fam": model, "cond": r["cond"], "room": r["room"], "floor": r["floor"], "firefloor": r["firefloor"], "proto": proto, "fold": fold, "k": r["k"], "tn": round(r["tn"], 4),
               "early": r["early"], "dens": {tk: round(float(Gg[tk].mean()), 4) for tk in THR}, "m": {"dreg_phys": {}}, "cells": int(G.size)}
        B.score(P, Gg, rec["m"], "dreg_phys"); recs.append(rec)
        if store is not None:
            store["G"].append(G.astype(np.float32)); store["dreg_phys"].append(P.astype(np.float16))
            store["meta"].append({"cond": r["cond"], "room": r["room"], "floor": r["floor"], "firefloor": r["firefloor"], "k": r["k"], "tn": round(r["tn"], 4), "early": r["early"]})

def summary(recs, proto, model, thr="2"):
    sub = [r for r in recs if r["proto"] == proto and r["fam"] == model and r["floor"] == r["firefloor"] and not r["early"]]
    per = {}
    for r in sub: per.setdefault(r["cond"], []).append(r["m"]["dreg_phys"][thr][2])
    return float(np.mean([np.mean(v) for v in per.values()])) if per else float("nan"), len(sub)

MODELS = list(DATA.keys())
for seed in [int(s) for s in XA.seeds.split(",")]:
    t_all = time.time(); RECS = []; META = {"seed": seed, "k0": XA.k0, "models": ["dreg_phys"], "protocols": XA.protocols.split(","), "features": "dx, dy, |d|, |dx|, |dy| (m), same floor, dz (m), hrr/2000, tn", "train_s": {}, "summary": {}}
    for model in MODELS:
        PROTOS = XA.protocols.split(",")
        if "xb" in PROTOS:   # cross-building: train on the other three buildings
            train = [(m, r) for m in MODELS if m != model for r in DATA[m][0] if r["k"] % 2 == 0]
            t0 = time.time(); reg, mu, sd = fit_phys(train, seed); META["train_s"][f"xb_{model}"] = round(time.time() - t0, 1)
            store = {"G": [], "dreg_phys": [], "meta": []}; run_eval(reg, mu, sd, model, DATA[model][0], "xb", -1, RECS, store)
            np.savez_compressed(OUTD / "pred" / f"{XA.tag}_seed{seed}_{model}_xb.npz", meta=json.dumps(store["meta"]), G=np.stack(store["G"]), dreg_phys=np.stack(store["dreg_phys"]))
        inst = DATA[model][0]; rooms = sorted(set(r["room"] for r in inst))
        for f in range(4):
            te_rooms = [rm for i, rm in enumerate(rooms) if i % 4 == f]; te = [r for r in inst if r["room"] in te_rooms]
            if not te: continue
            if "within_phys" in PROTOS:   # within-building leave-room-out with the same features
                trr = [(model, r) for r in inst if r["room"] not in te_rooms and r["k"] % 2 == 0]
                if len(set(r["cond"] for _, r in trr)) >= 3:
                    t0 = time.time(); reg, mu, sd = fit_phys(trr, seed); META["train_s"][f"within_{model}_f{f}"] = round(time.time() - t0, 1); run_eval(reg, mu, sd, model, te, "within_phys", f, RECS)
            if "all_phys" in PROTOS:   # leave-room-out with the other rooms of all four buildings in training
                tra = [(m, r) for m in MODELS for r in DATA[m][0] if r["k"] % 2 == 0 and not (m == model and r["room"] in te_rooms)]
                t0 = time.time(); reg, mu, sd = fit_phys(tra, seed); META["train_s"][f"all_{model}_f{f}"] = round(time.time() - t0, 1); run_eval(reg, mu, sd, model, te, "all_phys", f, RECS)
        for proto in PROTOS:
            for thr in ("2", "s10"):
                v, n = summary(RECS, proto, model, thr); META["summary"][f"{proto}/{model}/{thr}"] = {"iou": round(v, 4), "n": n}
        print(f"[{XA.tag} seed {seed} {model}] " + " | ".join(f"{p} grade2 {META['summary'][f'{p}/{model}/2']['iou']:.3f} s10 {META['summary'][f'{p}/{model}/s10']['iou']:.3f}" for p in PROTOS) + f" | {(time.time()-t_all)/60:.1f} min", flush=True)
    META["minutes"] = round((time.time() - t_all) / 60, 1)
    json.dump({"meta": META, "records": RECS}, open(OUTD / f"{XA.tag}_seed{seed}.json", "w")); print("saved", OUTD / f"{XA.tag}_seed{seed}.json", len(RECS), flush=True)
