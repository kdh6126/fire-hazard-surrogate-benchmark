# -*- coding: utf-8 -*-
"""Revision benchmark on the BIM real-geometry family (v2): same training recipe and protocols as
bim_family_eval.py, plus (reviewer requests)
  * location-aware lookup baselines: nn_align (nearest field translated so that its fire position coincides with
    the query's), knn3 / knn3_align (inverse-distance weighted 3 nearest, plain / aligned)
  * coordinate-conditioned regression dreg (gradient-boosted trees on per-cell features: cell coordinates,
    offset and distance to the fire, floors, HRR, time)
  * a 'timeblock' protocol (train on the first 70 % of every run, test on the held-out last 30 %, contiguous)
  * optional full time window (--k0 0.0) so the early growth phase can be evaluated
  * input-perturbation sensitivity of the networks (fire position +-1 m, HRR +-25 %) under leave-room-out
  * every continuous prediction and reference field is SAVED (float16 npz) so that thresholds, recall / false
    negatives, boundary errors, room-grouped statistics etc. can be recomputed without retraining.
  python code/bim_family_eval2.py --family open --seed 0 --threads 4 [--k0 0.3] [--protocols interp,extrap,timeblock]
Outputs: validation/bim2/<family>_seed<seed>_k<k0>.json and validation/bim2/pred/<family>_seed<seed>_k<k0>_<proto>_f<fold>.npz
"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--models", default="Duplex,FZK-Haus")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--epochs", type=int, default=250); ap.add_argument("--family", default="open")
ap.add_argument("--k0", type=float, default=0.3); ap.add_argument("--tag", default=None); ap.add_argument("--protocols", default="interp,extrap,timeblock"); ap.add_argument("--no_sens", action="store_true")
A = ap.parse_args()
os.environ["OMP_NUM_THREADS"] = str(A.threads)
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fds_slice import read_slice
from iou_eval_all import coarsen, grade, metrics
from train_cnn import make_input
from research_runner import make_cnn
torch.manual_seed(A.seed); np.random.seed(A.seed); torch.set_num_threads(A.threads)
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"
if A.family == "original": FAM = BIM / "family"; C = json.load(open(FAM / "conditions.json"))
elif A.family in ("open", "closed"): FAM = BIM / "family_v2" / A.family; C = json.load(open(BIM / "family_v2/conditions_v2.json"))[A.family]
elif A.family in ("open3", "closed3"): FAM = BIM / "family_v3" / A.family[:-1]; C = json.load(open(BIM / "family_v3/conditions_v3.json"))[A.family[:-1]]   # additional buildings (revision)
elif A.family in ("hrr", "t300"): FAM = BIM / "family_v3" / A.family; C = json.load(open(BIM / "family_v3/conditions_ext.json"))[A.family]
else: raise SystemExit("unknown family " + A.family)
if A.models == "Duplex,FZK-Haus" and A.family in ("open3", "closed3"): A.models = ",".join(C.keys())
OUTD = ROOT / "validation/bim2"; (OUTD / "pred").mkdir(parents=True, exist_ok=True)
TAG = A.tag or f"{A.family}_seed{A.seed}_k{A.k0:g}"
D0 = 0.05; SMK_BINS = (0.5e-3, 2e-3, 5e-3)
# absolute thresholds: grade 1-3 of the paper, plus visibility-based tenability limits (S = 3/(8700*Y*1.196) m ->
# Y = 2.87e-5 for S = 10 m, 5.75e-5 for S = 5 m; verified against the FDS VISIBILITY slices)
THR = {"1": 0.5e-3, "2": 2e-3, "3": 5e-3, "s10": 2.87e-5, "s5": 5.75e-5}
NETS = ("cnn", "unet", "cnn_ra"); LOOK = ("nn", "nn_align", "knn3", "knn3_align", "hyb05", "gated"); OTHER = ("dreg",)
MODELS = NETS + LOOK + OTHER
HMAX = None   # optional common HRR normalization (set by bim_family_hrr_ext.py)
GRID = {"Duplex": (19, 54), "FZK-Haus": (24, 22)}; GRID.update({m: tuple(v["cgrid"]) for m, v in C.items() if "cgrid" in v})   # new buildings: 0.75 m cells

def load_case(model, case):
    d = FAM / model; chid = case["chid"]; floors = C[model]["floors"]
    if not (d / f"{chid}.out").exists() or "STOP: FDS completed successfully" not in (d / f"{chid}.out").read_text(errors="ignore"): return None
    out = []
    for f in range(len(floors)):
        s = read_slice(d / f"{chid}_1_{3*f+1}.sf"); assert "SOOT" in s["quantity"], s["quantity"]
        out.append((f, s["times"], s["data"][:, :, :, 0]))
    return out

def build(model):
    floors = C[model]["floors"]; nf = len(floors); Lx = C[model]["grid"][0] * C[model]["dx"]; Ly = C[model]["grid"][1] * C[model]["dx"]
    gx, gy = GRID[model]; hmax = HMAX or max(c["hrrpua"] for c in C[model]["cases"]); inst = []; conds = []
    for case in C[model]["cases"]:
        sl = load_case(model, case)
        if sl is None: continue
        conds.append(case["chid"])
        for f, times, data in sl:
            nt = len(times); k0 = int(A.k0 * nt)
            for k in range(k0, nt):
                tn = times[k] / times[-1]
                cv = [case["fire_x"] / Lx, case["fire_y"] / Ly, case["floor"] / max(nf - 1, 1), case["hrrpua"] / hmax, f / max(nf - 1, 1)]
                inst.append({"cond": case["chid"], "room": f"{model}/f{case['floor']}r{case['room']}", "cv": cv, "floor": f, "firefloor": case["floor"], "k": k, "tn": float(tn),
                             "early": bool(tn < 0.3), "fg": (case["fire_x"] / Lx * gx, case["fire_y"] / Ly * gy), "G": coarsen(data[k], gx, gy)})
    return inst, conds, (Lx, Ly)

# ---------------- lookup predictors ----------------
def shift_field(F, di, dj):
    """translate a field by integer cells, zero-filling the uncovered band."""
    out = np.zeros_like(F); gx, gy = F.shape
    si0, si1 = max(di, 0), min(gx, gx + di); sj0, sj1 = max(dj, 0), min(gy, gy + dj)
    if si1 > si0 and sj1 > sj0: out[si0:si1, sj0:sj1] = F[si0 - di:si1 - di, sj0 - dj:sj1 - dj]
    return out

def neighbours(tr, r, k=1, other_cond=False):
    cv = np.array(r["cv"]); d = np.array([np.sum((np.array(s["cv"]) - cv) ** 2) + (s["tn"] - r["tn"]) ** 2 for s in tr])
    if other_cond:
        d = d.copy(); d[[s["cond"] == r["cond"] for s in tr]] = np.inf
    idx = np.argsort(d)[:k]; return [tr[i] for i in idx], d[idx]

def aligned(F, s, r):
    di = int(round(r["fg"][0] - s["fg"][0])); dj = int(round(r["fg"][1] - s["fg"][1]))
    return shift_field(F, di, dj) if (di or dj) else F

def lookup_preds(tr, r):
    nb, d = neighbours(tr, r, 3); w = 1.0 / (d + 1e-6); w = w / w.sum()
    nn_ = nb[0]["G"]; out = {"nn": nn_, "nn_align": aligned(nn_, nb[0], r),
                             "knn3": sum(wi * s["G"] for wi, s in zip(w, nb)), "knn3_align": sum(wi * aligned(s["G"], s, r) for wi, s in zip(w, nb))}
    return out, float(d[0])

# ---------------- networks ----------------
def ra_input(grid, r, nbr, mu, sd):
    ch = (np.log1p(np.clip(nbr, 0, None)) - mu) / sd
    return np.concatenate([make_input(grid, r["tn"], r["cv"]), ch[None].astype(np.float32)], 0)

def fit(X, Y, mu, sd, unet=False):
    m = make_cnn(X.shape[1], 48 if unet else 128, 3, unet); opt = torch.optim.Adam(m.parameters(), 2e-3); lf = nn.MSELoss()
    Xt = torch.tensor(X); Yt = torch.tensor((Y - mu) / sd); n = len(X)
    for ep in range(A.epochs):
        idx = torch.randperm(n)
        for b in range(0, n, 64):
            j = idx[b:b + 64]; opt.zero_grad(); lf(m(Xt[j]), Yt[j]).backward(); opt.step()
    return m

def cpred(m, grid, r, mu, sd, nbr=None, cv=None, tn=None):
    rr = dict(r); rr["cv"] = cv if cv is not None else r["cv"]; rr["tn"] = tn if tn is not None else r["tn"]
    x = make_input(grid, rr["tn"], rr["cv"]) if nbr is None else ra_input(grid, rr, nbr, mu, sd)
    with torch.no_grad(): pr = m(torch.tensor(x)[None]).numpy()[0, 0]
    return np.clip(np.expm1(pr * sd + mu), 0, None)

# ---------------- coordinate-conditioned regression ----------------
def cell_features(grid, r, L):
    gx, gy = grid; Lx, Ly = L
    xs = (np.arange(gx) + .5) / gx; ys = (np.arange(gy) + .5) / gy; xc, yc = np.meshgrid(xs, ys, indexing="ij")
    fx, fy, ff, hr, mf = r["cv"]; dxm = (xc - fx) * Lx; dym = (yc - fy) * Ly; dist = np.sqrt(dxm ** 2 + dym ** 2) / np.sqrt(Lx ** 2 + Ly ** 2)
    same = np.full_like(xc, float(abs(ff - mf) < 1e-6))
    feats = [xc, yc, (xc - fx), (yc - fy), dist, np.full_like(xc, ff), np.full_like(xc, mf), same, np.full_like(xc, hr), np.full_like(xc, r["tn"])]
    return np.stack([f.ravel() for f in feats], 1).astype(np.float32)

def fit_dreg(tr, grid, L, mu, sd):
    rng = np.random.default_rng(A.seed); n_cells = grid[0] * grid[1]
    X = np.concatenate([cell_features(grid, r, L) for r in tr]); Y = np.concatenate([((np.log1p(np.clip(r["G"], 0, None)) - mu) / sd).ravel() for r in tr]).astype(np.float32)
    if len(X) > 1_500_000:
        sel = rng.choice(len(X), 1_500_000, replace=False); X, Y = X[sel], Y[sel]
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, max_leaf_nodes=63, random_state=A.seed); m.fit(X, Y); return m

def dreg_pred(m, grid, L, r, mu, sd):
    pr = m.predict(cell_features(grid, r, L)).reshape(grid); return np.clip(np.expm1(pr * sd + mu), 0, None)

# ---------------- training ----------------
def train_all(tr, grid, L):
    Y = np.stack([np.log1p(np.clip(r["G"], 0, None))[None] for r in tr]).astype(np.float32)
    mu = float(Y.mean()); sd = float(Y.std()) + 1e-8; T = {}
    X = np.stack([make_input(grid, r["tn"], r["cv"]) for r in tr]).astype(np.float32)
    t0 = time.time(); cnn = fit(X, Y, mu, sd); T["cnn"] = time.time() - t0
    t0 = time.time(); unet = fit(X, Y, mu, sd, unet=True); T["unet"] = time.time() - t0
    t0 = time.time(); Xr = np.stack([ra_input(grid, r, neighbours(tr, r, 1, other_cond=True)[0][0]["G"], mu, sd) for r in tr]).astype(np.float32); ra = fit(Xr, Y, mu, sd); T["cnn_ra"] = time.time() - t0
    t0 = time.time(); dreg = fit_dreg(tr, grid, L, mu, sd); T["dreg"] = time.time() - t0
    return {"cnn": cnn, "unet": unet, "cnn_ra": ra, "dreg": dreg}, mu, sd, {k: round(v, 1) for k, v in T.items()}

def score(P, Gg_dict, rec_m, key):
    for tk, thr in THR.items():
        Ph = P >= thr; Gh = Gg_dict[tk]
        TP, FP, FN, p, rc, io = metrics(Ph, Gh); f1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 1.0
        rec_m[key][tk] = [round(p, 4), round(rc, 4), round(io, 4), round(f1, 4), TP, FP, FN]

def evaluate(te, tr, M, mu, sd, grid, L, model, proto, fold, sens):
    recs = []; store = {k: [] for k in MODELS}; store["G"] = []; meta = []; tinf = {k: [] for k in MODELS}
    for r in te:
        G = r["G"]; Gg = {tk: G >= thr for tk, thr in THR.items()}
        t0 = time.perf_counter(); lk, dist = lookup_preds(tr, r); tinf["nn"].append(time.perf_counter() - t0)
        nbr_oc = neighbours(tr, r, 1, other_cond=True)[0][0]["G"]
        preds = dict(lk)
        for k in ("cnn", "unet"):
            t0 = time.perf_counter(); preds[k] = cpred(M[k], grid, r, mu, sd); tinf[k].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); preds["cnn_ra"] = cpred(M["cnn_ra"], grid, r, mu, sd, nbr=nbr_oc); tinf["cnn_ra"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); preds["dreg"] = dreg_pred(M["dreg"], grid, L, r, mu, sd); tinf["dreg"].append(time.perf_counter() - t0)
        a = float(dist / (dist + D0)); preds["hyb05"] = 0.5 * (preds["cnn"] + preds["nn"]); preds["gated"] = a * preds["cnn"] + (1 - a) * preds["nn"]
        rec = {"fam": model, "cond": r["cond"], "room": r["room"], "floor": r["floor"], "firefloor": r["firefloor"], "proto": proto, "fold": fold, "k": r["k"], "tn": round(r["tn"], 4),
               "early": r["early"], "dens": {tk: round(float(Gg[tk].mean()), 4) for tk in THR}, "m": {k: {} for k in MODELS}, "cells": int(G.size)}
        for k in MODELS: score(preds[k], Gg, rec["m"], k)
        # disagreement indicator (cnn vs cnn_ra, error of cnn_ra; and cnn vs unet, error of unet) at grade 2
        for pair, (ma, mb) in {"dis_ra": ("cnn", "cnn_ra"), "dis_unet": ("cnn", "unet")}.items():
            Pa = preds[ma] >= THR["2"]; Pb = preds[mb] >= THR["2"]; E = Pb != Gg["2"]; D = Pa != Pb
            rec[pair] = [int(E.sum()), int(D.sum()), int((E & D).sum())]
        if sens and proto == "extrap":
            Lx, Ly = L; rec["sens"] = {}
            for k in ("cnn", "unet"):
                rec["sens"][k] = {}
                for name, dcv in (("x+1", (1 / Lx, 0, 0, 0, 0)), ("x-1", (-1 / Lx, 0, 0, 0, 0)), ("y+1", (0, 1 / Ly, 0, 0, 0)), ("y-1", (0, -1 / Ly, 0, 0, 0)),
                                  ("hrr+25", (0, 0, 0, 0.25 * r["cv"][3], 0)), ("hrr-25", (0, 0, 0, -0.25 * r["cv"][3], 0))):
                    cv = [c + d for c, d in zip(r["cv"], dcv)]; Pp = cpred(M[k], grid, r, mu, sd, cv=cv)
                    TP, FP, FN, p, rc, io = metrics(Pp >= THR["2"], Gg["2"]); rec["sens"][k][name] = round(io, 4)
        recs.append(rec); meta.append({"cond": r["cond"], "room": r["room"], "floor": r["floor"], "firefloor": r["firefloor"], "k": r["k"], "tn": round(r["tn"], 4), "early": r["early"]})
        store["G"].append(G.astype(np.float32))
        for k in MODELS: store[k].append(preds[k].astype(np.float16))
    np.savez_compressed(OUTD / "pred" / f"{TAG}_{model}_{proto}_f{fold}.npz", meta=json.dumps(meta), **{k: np.stack(v) for k, v in store.items()})
    return recs, {k: round(1000 * float(np.median(v)), 3) for k, v in tinf.items() if v}

def jdump(obj, path):
    """write JSON via a temporary file and an atomic rename, so a reboot mid-write cannot leave a half-written checkpoint"""
    tmp = Path(str(path) + ".tmp"); json.dump(obj, open(tmp, "w")); os.replace(tmp, path)

def main():
    t_all = time.time(); RECS = []; META = {"seed": A.seed, "family": A.family, "k0": A.k0, "d0": D0, "epochs": A.epochs, "thresholds": THR, "models": list(MODELS), "fams": {}}
    protos = A.protocols.split(",")
    for model in A.models.split(","):
        part = OUTD / "partial" / f"{TAG}_{model}.json"   # per-building checkpoint (the machine may restart during a 30 h run)
        if part.exists():
            z = json.load(open(part)); RECS += z["records"]; META["fams"][model] = z["fm"]; print(f"[{TAG} {model}] loaded checkpoint {part.name} ({len(z['records'])} records)", flush=True); continue
        inst, conds, L = build(model); grid = GRID[model]
        if not inst: print("no completed cases for", model); continue
        rooms = sorted(set(r["room"] for r in inst)); fm = {"n_conditions": len(conds), "n_rooms": len(rooms), "n_instances": len(inst), "grid": list(grid), "train_s": {}, "infer_ms": {}}
        print(f"[{TAG} {model}] {len(conds)} conditions, {len(rooms)} rooms, {len(inst)} instances", flush=True)
        n0 = len(RECS)
        # stage-level checkpoint (one building takes up to 16 h; the machine restarted three times during the revision runs)
        stf = OUTD / "partial" / f"{TAG}_{model}_stages.json"; stf.parent.mkdir(exist_ok=True)
        if stf.exists():
            z = json.load(open(stf)); RECS += z["records"]; fm = z["fm"]; done = z["done"]; print(f"[{TAG} {model}] resumed stages {done} ({len(z['records'])} records)", flush=True)
        else: done = []
        def ckpt(name):
            done.append(name); jdump({"fm": fm, "records": RECS[n0:], "done": done}, stf)
        if "interp" in protos and "interp" not in done:
            tr = [r for r in inst if r["k"] % 2 == 0]; te = [r for r in inst if r["k"] % 2 == 1]
            M, mu, sd, T = train_all(tr, grid, L); recs, ti = evaluate(te, tr, M, mu, sd, grid, L, model, "interp", -1, False); RECS += recs; fm["train_s"]["interp"] = T; fm["infer_ms"] = ti; ckpt("interp")
        if "extrap" in protos:
            for f in range(4):
                if f"extrap{f}" in done: continue
                te_rooms = [rm for i, rm in enumerate(rooms) if i % 4 == f]
                te = [r for r in inst if r["room"] in te_rooms]; trr = [r for r in inst if r["room"] not in te_rooms and r["k"] % 2 == 0]
                if not te or len(set(r["cond"] for r in trr)) < 3: continue
                M, mu, sd, T = train_all(trr, grid, L); recs, _ = evaluate(te, trr, M, mu, sd, grid, L, model, "extrap", f, not A.no_sens); RECS += recs; fm["train_s"][f"extrap{f}"] = T; ckpt(f"extrap{f}")
        if "timeblock" in protos and "timeblock" not in done:
            tr = [r for r in inst if r["tn"] < 0.7]; te = [r for r in inst if r["tn"] >= 0.7]
            M, mu, sd, T = train_all(tr, grid, L); recs, _ = evaluate(te, tr, M, mu, sd, grid, L, model, "timeblock", -1, False); RECS += recs; fm["train_s"]["timeblock"] = T; ckpt("timeblock")
        META["fams"][model] = fm
        jdump({"fm": fm, "records": RECS[n0:]}, part)
        for p in protos:
            sub = [r for r in RECS if r["fam"] == model and r["proto"] == p and r["floor"] == r["firefloor"] and not r["early"]]
            if sub: print(f"[{TAG} {model} {p} fire-floor, grade>=2] N={len(sub)} " + " ".join(f"{k} {np.mean([r['m'][k]['2'][2] for r in sub]):.3f}" for k in MODELS) + f" | {(time.time()-t_all)/60:.1f} min", flush=True)
    META["minutes"] = round((time.time() - t_all) / 60, 1)
    jdump({"meta": META, "records": RECS}, OUTD / f"{TAG}.json")
    print("saved", OUTD / f"{TAG}.json", "records", len(RECS))

if __name__ == "__main__":
    main()
