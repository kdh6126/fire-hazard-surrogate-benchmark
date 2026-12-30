# -*- coding: utf-8 -*-
"""Geometry-channel ablation on the corrected (v2) building family, three seeds (reviewer R2-10).
cnn_geo / unet_geo = the CNN and U-Net of bim_family_eval2 with two extra input channels: the head-height wall mask
of the mapped floor (from the corrected voxelization) and the normalized plan distance of every cell to the burner.
Leave-room-out protocol only (the ablation question is spatial generalization). Predictions are saved like eval2.
  python code/bim_family_geo2.py --family open --seed 0 --threads 4
Output: validation/bim2/geo_<family>_seed<seed>.json, validation/bim2/pred/geo_<family>_seed<seed>_<model>_extrap_f<fold>.npz"""
import sys, json, time
import numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bim_family_eval2 as B
from iou_eval_all import metrics
from train_cnn import make_input
A = B.A; ROOT = B.ROOT; C = B.C; THR = B.THR; MODELS = ("cnn_geo", "unet_geo")
OUT = B.OUTD / f"geo_{A.family}_seed{A.seed}.json"
GEO = {}
def geo_channels(model):
    if model in GEO: return GEO[model]
    occf = ROOT / "datasets/bim_fds/probe" / (f"{model}_occ.npz" if A.family == "original" else f"{model}_occ_v3_{A.family[:-1]}.npz" if A.family.endswith("3") else f"{model}_occ_v2_{A.family}.npz")
    z = np.load(occf); occ = z["occ"]; org = z["org"]; dx = 0.25; grid = B.GRID[model]; floors = C[model]["floors"]
    walls = {}
    for f in floors:
        k = min(max(int(round((f["z_head"] - org[2]) / dx)), 0), occ.shape[2] - 1); walls[f["floor"]] = (B.coarsen(occ[:, :, k].astype(float), *grid) > 0.5).astype(np.float32)
    Lx = C[model]["grid"][0] * dx; Ly = C[model]["grid"][1] * dx; gx, gy = grid
    xs = (np.arange(gx) + .5) / gx * Lx; ys = (np.arange(gy) + .5) / gy * Ly; XX, YY = np.meshgrid(xs, ys, indexing="ij"); diag = np.hypot(Lx, Ly)
    dist = {c["chid"]: (np.hypot(XX - c["fire_x"], YY - c["fire_y"]) / diag).astype(np.float32) for c in C[model]["cases"]}
    GEO[model] = (walls, dist); return GEO[model]
def geo_input(model, grid, r):
    walls, dist = geo_channels(model)
    return np.concatenate([make_input(grid, r["tn"], r["cv"]), walls[r["floor"]][None], dist[r["cond"]][None]], 0).astype(np.float32)
def train_geo(model, tr, grid):
    Y = np.stack([np.log1p(np.clip(r["G"], 0, None))[None] for r in tr]).astype(np.float32); mu = float(Y.mean()); sd = float(Y.std()) + 1e-8
    X = np.stack([geo_input(model, grid, r) for r in tr]).astype(np.float32); t0 = time.time()
    return {"cnn_geo": B.fit(X, Y, mu, sd), "unet_geo": B.fit(X, Y, mu, sd, unet=True)}, mu, sd, round(time.time() - t0, 1)
def pred(m, model, grid, r, mu, sd):
    with torch.no_grad(): p = m(torch.tensor(geo_input(model, grid, r))[None]).numpy()[0, 0]
    return np.clip(np.expm1(p * sd + mu), 0, None)
t_all = time.time(); RECS = []; META = {"seed": A.seed, "family": A.family, "k0": A.k0, "models": list(MODELS), "fams": {}}
for model in A.models.split(","):
    part = B.OUTD / "partial" / f"geo_{B.TAG}_{model}.json"
    if part.exists():
        z = json.load(open(part)); RECS += z["records"]; META["fams"][model] = z["fm"]; print(f"[geo {B.TAG} {model}] loaded checkpoint ({len(z['records'])} records)", flush=True); continue
    inst, conds, L = B.build(model); grid = B.GRID[model]
    if not inst: continue
    rooms = sorted(set(r["room"] for r in inst)); META["fams"][model] = {"n_conditions": len(conds), "train_s": {}}; n0 = len(RECS)
    for f in range(4):
        te_rooms = [rm for i, rm in enumerate(rooms) if i % 4 == f]; te = [r for r in inst if r["room"] in te_rooms]; trr = [r for r in inst if r["room"] not in te_rooms and r["k"] % 2 == 0]
        if not te or len(set(r["cond"] for r in trr)) < 3: continue
        M, mu, sd, tt = train_geo(model, trr, grid); META["fams"][model]["train_s"][f"extrap{f}"] = tt
        store = {k: [] for k in MODELS}; store["G"] = []; meta = []
        for r in te:
            G = r["G"]; Gg = {tk: G >= thr for tk, thr in THR.items()}; preds = {k: pred(M[k], model, grid, r, mu, sd) for k in MODELS}
            rec = {"fam": model, "cond": r["cond"], "room": r["room"], "floor": r["floor"], "firefloor": r["firefloor"], "proto": "extrap", "fold": f, "k": r["k"], "tn": round(r["tn"], 4), "early": r["early"],
                   "dens": {tk: round(float(Gg[tk].mean()), 4) for tk in THR}, "m": {k: {} for k in MODELS}, "cells": int(G.size)}
            for k in MODELS: B.score(preds[k], Gg, rec["m"], k)
            RECS.append(rec); meta.append({"cond": r["cond"], "room": r["room"], "floor": r["floor"], "firefloor": r["firefloor"], "k": r["k"], "tn": round(r["tn"], 4), "early": r["early"]})
            store["G"].append(G.astype(np.float32))
            for k in MODELS: store[k].append(preds[k].astype(np.float16))
        np.savez_compressed(B.OUTD / "pred" / f"geo_{B.TAG}_{model}_extrap_f{f}.npz", meta=json.dumps(meta), **{k: np.stack(v) for k, v in store.items()})
    part.parent.mkdir(exist_ok=True); B.jdump({"fm": META["fams"][model], "records": RECS[n0:]}, part)
    sub = [r for r in RECS if r["fam"] == model and r["floor"] == r["firefloor"] and not r["early"]]
    print(f"[geo {B.TAG} {model} extrap fire-floor grade>=2] N={len(sub)} " + " ".join(f"{k} {np.mean([r['m'][k]['2'][2] for r in sub]):.3f}" for k in MODELS) + f" | {(time.time()-t_all)/60:.1f} min", flush=True)
META["minutes"] = round((time.time() - t_all) / 60, 1)
B.jdump({"meta": META, "records": RECS}, OUT); print("saved", OUT, len(RECS))
