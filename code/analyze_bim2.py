# -*- coding: utf-8 -*-
"""Statistics for the revision benchmark (bim_family_eval2 outputs).
  python code/analyze_bim2.py --family open --k0 0.3 --seeds 0,1,2
Produces validation/bim2/stats_<family>_k<k0>.json with
  condmacro        : condition-macro IoU / precision / recall per model, protocol, building (fire floor, main window)
  thresholds       : the same at every threshold key (grades 1-3, visibility 10 m / 5 m)
  missed           : pooled false-negative rate (missed hazard cells / reference hazard cells) and remote-hazard recall
  rooms            : per-room (14) and per-fold table under leave-room-out; worst room
  tests            : paired tests over conditions (n=28) AND over rooms (n=14, HRR levels averaged) with room-cluster bootstrap
  early / timeblock / sens / boundary / disagreement / safe_frames
"""
import json, argparse, glob
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from scipy import ndimage
ap = argparse.ArgumentParser(); ap.add_argument("--family", default="open"); ap.add_argument("--k0", type=float, default=0.3); ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--models", default="Duplex,FZK-Haus"); A = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent; V = ROOT / "validation/bim2"; rng = np.random.default_rng(0)
CELL = {"Duplex": 0.5, "FZK-Haus": 0.76, "Institute": 0.75, "SmileyWest": 0.75}
NICE = {"cnn": "CNN", "unet": "U-Net", "cnn_ra": "RA-CNN", "nn": "Retrieval", "nn_align": "Retrieval (fire-aligned)", "knn3": "3-NN weighted", "knn3_align": "3-NN weighted (aligned)",
        "hyb05": "Hybrid blend", "gated": "Gate blend", "dreg": "Coord. regression (GBT)"}
seeds = [int(s) for s in A.seeds.split(",")]; runs = []
for s in seeds:
    p = V / f"{A.family}_seed{s}_k{A.k0:g}.json"
    if p.exists(): runs.append(json.load(open(p)))
assert runs, "no runs found"
MODELS = runs[0]["meta"]["models"]; THR = list(runs[0]["meta"]["thresholds"].keys()); FAMS = A.models.split(",")
print(f"{len(runs)} seed runs, models {MODELS}")

def sel(recs, proto, fams=None, firefloor=True, early=False, fold=None):
    for r in recs:
        if r["proto"] != proto: continue
        if fams and r["fam"] not in fams: continue
        if firefloor and r["floor"] != r["firefloor"]: continue
        if early is not None and r.get("early", False) != early: continue
        if fold is not None and r["fold"] != fold: continue
        yield r

def condmacro(recs, proto, m, thr="2", stat=2, **kw):
    acc = {}
    for r in sel(recs, proto, **kw): acc.setdefault(r["cond"], []).append(r["m"][m][thr][stat])
    return {c: float(np.mean(v)) for c, v in acc.items()}

def seed_avg(proto, m, thr="2", stat=2, **kw):
    per = [condmacro(r["records"], proto, m, thr, stat, **kw) for r in runs]; keys = sorted(set.intersection(*[set(p) for p in per]))
    return {k: float(np.mean([p[k] for p in per])) for k in keys}, {k: float(np.std([p[k] for p in per])) for k in keys}

def room_of(cond): return cond.split("_h")[0]          # e.g. duplex_f0_r7
def paired(a, b, by_room=False):
    keys = sorted(set(a) & set(b))
    if by_room:
        rooms = sorted(set(room_of(k) for k in keys))
        av = {rm: np.mean([a[k] for k in keys if room_of(k) == rm]) for rm in rooms}; bv = {rm: np.mean([b[k] for k in keys if room_of(k) == rm]) for rm in rooms}
        d = np.array([av[rm] - bv[rm] for rm in rooms]); n = len(rooms)
        bs = np.array([rng.choice(d, n, replace=True).mean() for _ in range(4000)])
    else:
        d = np.array([a[k] - b[k] for k in keys]); n = len(keys)
        # room-cluster bootstrap: resample rooms, take all conditions of each drawn room
        rooms = sorted(set(room_of(k) for k in keys)); byr = {rm: [a[k] - b[k] for k in keys if room_of(k) == rm] for rm in rooms}
        bs = np.array([np.mean(np.concatenate([byr[rm] for rm in rng.choice(rooms, len(rooms), replace=True)])) for _ in range(4000)])
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) and n >= 5 else 1.0
    return {"mean_diff": round(float(d.mean()), 4), "ci95_cluster_bootstrap": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
            "p_wilcoxon": round(p, 5), "n": n, "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())}

OUT = {"meta": {"family": A.family, "k0": A.k0, "seeds": seeds, "n_runs": len(runs), "models": MODELS, "n_records": [len(r["records"]) for r in runs]}}
protos = sorted(set(r["proto"] for r in runs[0]["records"]))
# 1. condition-macro IoU / P / R, fire floor, main window
OUT["condmacro"] = {}
for proto in protos:
    OUT["condmacro"][proto] = {}
    for name, fams in [(f, [f]) for f in FAMS] + [("pooled", FAMS)]:
        row = {}
        for m in MODELS:
            mu, sd = seed_avg(proto, m, fams=fams); muP, _ = seed_avg(proto, m, stat=0, fams=fams); muR, _ = seed_avg(proto, m, stat=1, fams=fams)
            if not mu: continue
            row[m] = {"iou": round(float(np.mean(list(mu.values()))), 3), "seed_sd": round(float(np.mean(list(sd.values()))), 3), "precision": round(float(np.mean(list(muP.values()))), 3),
                      "recall": round(float(np.mean(list(muR.values()))), 3), "n_conditions": len(mu)}
        OUT["condmacro"][proto][name] = row
    print(f"== {proto} (fire floor, main window) pooled: " + "  ".join(f"{m} {OUT['condmacro'][proto]['pooled'][m]['iou']:.3f}" for m in MODELS if m in OUT["condmacro"][proto]["pooled"]))
# all floors pooled (for reference)
OUT["condmacro_allfloors"] = {proto: {m: round(float(np.mean(list(seed_avg(proto, m, firefloor=False)[0].values()))), 3) for m in MODELS} for proto in protos}
# 2. thresholds
OUT["thresholds"] = {proto: {thr: {m: round(float(np.mean(list(seed_avg(proto, m, thr=thr)[0].values()))), 3) for m in MODELS} for thr in THR} for proto in protos}
for proto in protos: print(f"   thresholds {proto}: " + " | ".join(f"{thr}: " + " ".join(f"{m}={OUT['thresholds'][proto][thr][m]:.2f}" for m in ("unet", "cnn", "nn", "nn_align", "dreg")) for thr in THR))

# 2b. IoU excluding frames with an empty reference mask (the 'safe frame = 1' convention inflates strict thresholds)
OUT["thresholds_nonempty"] = {}
for proto in protos:
    OUT["thresholds_nonempty"][proto] = {}
    for thr in THR:
        row = {}; nfr = 0; ntot = 0
        for m in MODELS:
            acc = {}
            for run in runs:
                for r in sel(run["records"], proto):
                    ntot += 1
                    if r["dens"][thr] > 0: acc.setdefault(r["cond"], []).append(r["m"][m][thr][2]); nfr += 1
            row[m] = round(float(np.mean([np.mean(v) for v in acc.values()])), 3) if acc else None
        row["frac_frames_with_hazard"] = round(nfr / max(ntot, 1), 3)
        OUT["thresholds_nonempty"][proto][thr] = row
    print(f"   non-empty-frame IoU {proto}: " + " | ".join(f"{thr}({OUT['thresholds_nonempty'][proto][thr]['frac_frames_with_hazard']:.2f}): " + " ".join(f"{m}={OUT['thresholds_nonempty'][proto][thr][m]}" for m in ("unet", "cnn", "nn", "nn_align", "dreg")) for thr in THR))
# 3. pooled missed-hazard rate and safe frames
OUT["missed"] = {}
for proto in protos:
    OUT["missed"][proto] = {}
    for thr in ("2", "s10"):
        row = {}
        for m in MODELS:
            TP = FP = FN = 0; nz = 0; nsafe = 0; hall = 0
            for run in runs:
                for r in sel(run["records"], proto):
                    v = r["m"][m][thr]; TP += v[4]; FP += v[5]; FN += v[6]
                    if r["dens"][thr] == 0: nsafe += 1; hall += int(v[5] > 0)
            row[m] = {"fn_rate": round(FN / max(TP + FN, 1), 3), "fp_rate_of_pred": round(FP / max(TP + FP, 1), 3), "pooled_iou": round(TP / max(TP + FP + FN, 1), 3),
                      "safe_frames": nsafe, "hallucinated_in_safe": hall}
        OUT["missed"][proto][thr] = row
    print(f"   missed {proto} grade2 FN-rate: " + " ".join(f"{m} {OUT['missed'][proto]['2'][m]['fn_rate']:.2f}" for m in MODELS))
# 4. rooms and folds (extrap)
if "extrap" in protos:
    rooms = {}; folds = {}
    for run in runs:
        for r in sel(run["records"], "extrap"):
            for m in MODELS:
                rooms.setdefault(r["room"], {}).setdefault(m, []).append(r["m"][m]["2"][2]); folds.setdefault(f"{r['fam']}/f{r['fold']}", {}).setdefault(m, []).append(r["m"][m]["2"][2])
    OUT["rooms"] = {rm: {m: round(float(np.mean(v)), 3) for m, v in d.items()} for rm, d in sorted(rooms.items())}
    OUT["folds"] = {k: {m: round(float(np.mean(v)), 3) for m, v in d.items()} for k, d in sorted(folds.items())}
    OUT["room_recall"] = {rm: round(float(np.mean([r["m"]["unet"]["2"][1] for run in runs for r in sel(run["records"], "extrap") if r["room"] == rm])), 3) for rm in rooms}
    OUT["worst_room"] = {m: min(OUT["rooms"].items(), key=lambda kv: kv[1][m])[0] for m in MODELS}
    wins = {m: 0 for m in MODELS}
    for rm, d in OUT["rooms"].items(): wins[max(d, key=d.get)] += 1
    OUT["room_wins"] = wins
    print("   room wins:", wins, " worst room U-Net:", OUT["worst_room"]["unet"], OUT["rooms"][OUT["worst_room"]["unet"]]["unet"])
    # 5. tests: by condition and by room
    OUT["tests"] = {}
    for proto in protos:
        A_ = {m: seed_avg(proto, m)[0] for m in MODELS}; T = {}
        for ref, others in (("unet", [m for m in MODELS if m != "unet"]), ("cnn", ["nn_align", "knn3_align", "dreg"]), ("nn_align", ["nn", "knn3_align", "dreg"])):
            T[ref] = {m: {"by_condition": paired(A_[ref], A_[m]), "by_room": paired(A_[ref], A_[m], by_room=True)} for m in others if A_[m]}
        for fam in FAMS:
            sub = {m: {k: v for k, v in A_[m].items() if k.startswith(fam.lower().replace("-", ""))} for m in MODELS}
            T[f"unet_vs_{fam}"] = {m: {"by_condition": paired(sub["unet"], sub[m]), "by_room": paired(sub["unet"], sub[m], by_room=True)} for m in ("cnn", "nn", "nn_align", "dreg") if sub[m]}
        OUT["tests"][proto] = T
    for m in ("cnn", "nn", "nn_align", "knn3_align", "dreg"):
        t = OUT["tests"]["extrap"]["unet"].get(m)
        if t: print(f"   extrap U-Net vs {m:10s}: cond d={t['by_condition']['mean_diff']:+.3f} p={t['by_condition']['p_wilcoxon']:.4f} n={t['by_condition']['n']} | room d={t['by_room']['mean_diff']:+.3f} p={t['by_room']['p_wilcoxon']:.4f} n={t['by_room']['n']} CI{t['by_room']['ci95_cluster_bootstrap']}")
# 6. early phase (only present when k0 = 0)
if any(r.get("early") for r in runs[0]["records"]):
    OUT["early"] = {}
    for proto in protos:
        e = {m: seed_avg(proto, m, early=True) for m in MODELS}; l = {m: seed_avg(proto, m, early=False) for m in MODELS}
        OUT["early"][proto] = {m: {"early_iou": round(float(np.mean(list(e[m][0].values()))), 3), "late_iou": round(float(np.mean(list(l[m][0].values()))), 3),
                                   "early_recall": round(float(np.mean(list(seed_avg(proto, m, stat=1, early=True)[0].values()))), 3)} for m in MODELS if e[m][0]}
        nz = [r["dens"]["2"] > 0 for run in runs for r in sel(run["records"], proto, early=True)]; OUT["early"][proto]["frac_early_frames_with_hazard"] = round(float(np.mean(nz)), 3) if nz else None
        print(f"   early {proto}: " + " ".join(f"{m} {OUT['early'][proto][m]['early_iou']:.2f}/{OUT['early'][proto][m]['late_iou']:.2f}" for m in ("unet", "cnn", "nn_align", "dreg") if m in OUT["early"][proto]))
# 7. input sensitivity
sens = {}
for run in runs:
    for r in sel(run["records"], "extrap"):
        if "sens" not in r: continue
        for m, d in r["sens"].items():
            for k, v in d.items(): sens.setdefault(m, {}).setdefault(k, []).append(v - r["m"][m]["2"][2])
            sens.setdefault(m, {}).setdefault("base", []).append(r["m"][m]["2"][2])
if sens:
    OUT["sens"] = {m: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for m, d in sens.items()}
    print("   sensitivity (mean IoU change vs unperturbed):", OUT["sens"])
# 8. disagreement indicator
OUT["disagreement"] = {}
for proto in protos:
    for key in ("dis_ra", "dis_unet"):
        E = D = C = cells = 0
        for run in runs:
            for r in sel(run["records"], proto):
                if key in r: E += r[key][0]; D += r[key][1]; C += r[key][2]; cells += r["cells"]
        if cells: OUT["disagreement"][f"{proto}/{key}"] = {"band_frac": round(D / cells, 4), "error_frac": round(E / cells, 4), "caught_frac_of_errors": round(C / max(E, 1), 3), "lift": round((C / max(D, 1)) / max(E / cells, 1e-9), 1)}
# 9. boundary error from saved fields (grade 2, fire floor, main window; extrap)
def boundary(mask):
    return mask & ~ndimage.binary_erosion(mask)
bd = {}
for s in seeds:
    for fam in FAMS:
        for f in glob.glob(str(V / "pred" / f"{A.family}_seed{s}_k{A.k0:g}_{fam}_extrap_f*.npz")):
            z = np.load(f); meta = json.loads(str(z["meta"])); G = z["G"]; thr = runs[0]["meta"]["thresholds"]["2"]
            for m in MODELS:
                P = z[m].astype(np.float32)
                for i, mt in enumerate(meta):
                    if mt["floor"] != mt["firefloor"] or mt["early"]: continue
                    g = G[i] >= thr; p = P[i] >= thr
                    if not g.any() or not p.any(): continue
                    dg = ndimage.distance_transform_edt(~boundary(g)); dp = ndimage.distance_transform_edt(~boundary(p))
                    d = 0.5 * (dg[boundary(p)].mean() + dp[boundary(g)].mean()) * CELL[fam]
                    bd.setdefault(m, {}).setdefault(mt["cond"], []).append(d)
if bd:
    OUT["boundary_m"] = {m: {"condmacro_mean_m": round(float(np.mean([np.mean(v) for v in d.values()])), 2), "n_conditions": len(d)} for m, d in bd.items()}
    print("   boundary error (m, extrap grade2):", {m: v["condmacro_mean_m"] for m, v in OUT["boundary_m"].items()})
# 10. remote-hazard recall: hazard cells farther than 3 m from the fire (spread beyond the fire room), extrap, grade 2 and s10
cond_meta = {}
for fam in FAMS:
    cj = (json.load(open(ROOT / "datasets/bim_fds/family_v3/conditions_v3.json"))[A.family[:-1]] if A.family in ("open3", "closed3") else
          json.load(open(ROOT / "datasets/bim_fds/family_v3/conditions_ext.json"))[A.family] if A.family in ("t300", "hrr") else
          json.load(open(ROOT / "datasets/bim_fds/family_v2/conditions_v2.json"))[A.family] if A.family != "original" else json.load(open(ROOT / "datasets/bim_fds/family/conditions.json")))
    Lx = cj[fam]["grid"][0] * cj[fam]["dx"]; Ly = cj[fam]["grid"][1] * cj[fam]["dx"]
    for c in cj[fam]["cases"]: cond_meta[c["chid"]] = (fam, c["fire_x"], c["fire_y"], Lx, Ly)
rem = {}
for s in seeds:
    for fam in FAMS:
        for f in glob.glob(str(V / "pred" / f"{A.family}_seed{s}_k{A.k0:g}_{fam}_extrap_f*.npz")):
            z = np.load(f); meta = json.loads(str(z["meta"])); G = z["G"]
            for thrk in ("2", "s10"):
                thr = runs[0]["meta"]["thresholds"][thrk]
                for i, mt in enumerate(meta):
                    if mt["floor"] != mt["firefloor"] or mt["early"]: continue
                    _, fx, fy, Lx, Ly = cond_meta[mt["cond"]]; gx, gy = G[i].shape
                    xs = (np.arange(gx) + .5) / gx * Lx; ys = (np.arange(gy) + .5) / gy * Ly; X, Y = np.meshgrid(xs, ys, indexing="ij")
                    far = np.hypot(X - fx, Y - fy) > 3.0; g = (G[i] >= thr) & far
                    if not g.any(): continue
                    for m in MODELS:
                        p = (z[m][i].astype(np.float32) >= thr); rem.setdefault(thrk, {}).setdefault(m, {}).setdefault(mt["cond"], []).append(float((p & g).sum() / g.sum()))
if rem:
    OUT["remote_recall"] = {thrk: {m: round(float(np.mean([np.mean(v) for v in d.values()])), 3) for m, d in dd.items()} for thrk, dd in rem.items()}
    OUT["remote_recall"]["n_conditions_with_remote_hazard"] = {thrk: len(next(iter(dd.values()))) for thrk, dd in rem.items()}
    print("   remote-hazard recall (>3 m from fire):", OUT["remote_recall"])

# 11. geometry-channel ablation (geo_<family>_seed<s>.json), paired by condition with the plain networks of the same seed
geo_runs = [(s, json.load(open(V / f"geo_{A.family}_seed{s}.json"))) for s in seeds if (V / f"geo_{A.family}_seed{s}.json").exists()]
if geo_runs:
    G = {}
    for s_, g in geo_runs:
        base = next(r for r in runs if r["meta"]["seed"] == s_)
        for m, mb in (("cnn_geo", "cnn"), ("unet_geo", "unet")):
            a = condmacro(g["records"], "extrap", m); b = condmacro(base["records"], "extrap", mb)
            for c in a: G.setdefault(m, {}).setdefault(c, []).append(a[c]); G.setdefault(mb, {}).setdefault(c, []).append(b[c])
    Gm = {m: {c: float(np.mean(v)) for c, v in d.items()} for m, d in G.items()}
    OUT["geo_ablation"] = {"seeds": [s_ for s_, _ in geo_runs], "condmacro": {m: round(float(np.mean(list(d.values()))), 3) for m, d in Gm.items()},
                           "unet_geo_vs_unet": paired(Gm["unet_geo"], Gm["unet"]), "cnn_geo_vs_cnn": paired(Gm["cnn_geo"], Gm["cnn"]),
                           "unet_geo_vs_unet_by_room": paired(Gm["unet_geo"], Gm["unet"], by_room=True)}
    print("   geometry ablation:", OUT["geo_ablation"]["condmacro"], "unet_geo vs unet", OUT["geo_ablation"]["unet_geo_vs_unet"]["mean_diff"], "p", OUT["geo_ablation"]["unet_geo_vs_unet"]["p_wilcoxon"])
OUT["train_s"] = {run["meta"]["seed"]: run["meta"]["fams"] for run in runs}
out = V / f"stats_{A.family}_k{A.k0:g}.json"; json.dump(OUT, open(out, "w"), indent=1); print("saved", out)
