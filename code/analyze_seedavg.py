# -*- coding: utf-8 -*-
"""Seed-averaged paired statistics (no pseudoreplication): for every physical condition the IoU is first
averaged over the training seeds, then paired Wilcoxon signed-rank tests are run over conditions only
(corpus: 23 fire conditions; BIM family: 28 fire cases, fire floor). Seed-to-seed SD is reported separately
as training variability. Output: validation/stats_seedavg.json"""
import json, numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
ROOT = Path(__file__).resolve().parent.parent; V = ROOT / "validation"; rng = np.random.default_rng(0)
MODELS = ("cnn", "unet", "cnn_ra", "nn", "hyb05", "gated")
NICE = {"cnn": "CNN", "unet": "U-Net", "cnn_ra": "RA-CNN (input)", "nn": "Retrieval", "hyb05": "Hybrid (blend)", "gated": "Gate (blend)"}
def condmacro(recs, proto, m, fams=None, firefloor=False):
    acc = {}
    for r in recs:
        if r["proto"] != proto or (fams and r["fam"] not in fams): continue
        if firefloor and r["floor"] != int(r["cond"].split("_f")[1].split("_")[0]): continue
        acc.setdefault(r["cond"], []).append(r["m"][m]["2"][2])
    return {c: float(np.mean(v)) for c, v in acc.items()}
def seed_avg(runs, proto, m, **kw):
    per = [condmacro(r["records"], proto, m, **kw) for r in runs]; keys = sorted(set.intersection(*[set(p) for p in per]))
    return {k: float(np.mean([p[k] for p in per])) for k in keys}, {k: float(np.std([p[k] for p in per])) for k in keys}
def paired(a, b):
    keys = sorted(set(a) & set(b)); d = np.array([a[k] - b[k] for k in keys])
    bs = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(4000)])
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"mean_diff": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
            "p_wilcoxon": round(p, 5), "n_conditions": len(keys), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())}
OUT = {"note": "IoU averaged over seeds within each condition before testing; n = physical conditions"}
# ---- corpus (tunnel + warehouse, 23 conditions, 3 seeds)
runs = [json.load(open(V / f"runner17_seed{s}_grid0.json")) for s in (0, 1, 2)]
OUT["corpus"] = {}
for p in ("interp", "extrap"):
    A = {m: seed_avg(runs, p, m, fams=("tunnel", "warehouse")) for m in MODELS}
    OUT["corpus"][p] = {"condmacro": {NICE[m]: {"mean": round(float(np.mean(list(A[m][0].values()))), 3), "seed_sd_mean": round(float(np.mean(list(A[m][1].values()))), 3)} for m in MODELS},
                        "paired": {NICE[ref]: {NICE[m]: paired(A[ref][0], A[m][0]) for m in MODELS if m != ref} for ref in ("unet", "hyb05", "cnn")}}
# ---- BIM family (Duplex 18 + FZK-Haus 10 cases, fire floor, 3 seeds)
runs = [json.load(open(V / f"bim_family_seed{s}.json")) for s in (0, 1, 2)]
OUT["bim_firefloor"] = {}
for p in ("interp", "extrap"):
    A = {m: seed_avg(runs, p, m, firefloor=True) for m in MODELS}
    OUT["bim_firefloor"][p] = {"condmacro": {NICE[m]: {"mean": round(float(np.mean(list(A[m][0].values()))), 3), "seed_sd_mean": round(float(np.mean(list(A[m][1].values()))), 3)} for m in MODELS},
                               "paired_vs_unet": {NICE[m]: paired(A["unet"][0], A[m][0]) for m in MODELS if m != "unet"},
                               "paired_vs_unet_by_building": {fam: {NICE[m]: paired({k: v for k, v in A["unet"][0].items() if k.startswith(pre)}, {k: v for k, v in A[m][0].items() if k.startswith(pre)}) for m in ("cnn", "nn")} for fam, pre in (("Duplex", "duplex"), ("FZK-Haus", "fzk"))}}
    # per-room winner on seed-averaged, room-averaged IoU
    rooms = {}
    for r in runs:
        for rec in r["records"]:
            if rec["proto"] == p and rec["floor"] == int(rec["cond"].split("_f")[1].split("_")[0]):
                for m in MODELS: rooms.setdefault(rec["room"], {}).setdefault(m, []).append(rec["m"][m]["2"][2])
    wins = {NICE[m]: 0 for m in MODELS}
    for rm, v in rooms.items(): mv = {m: np.mean(x) for m, x in v.items()}; wins[NICE[max(mv, key=mv.get)]] += 1
    OUT["bim_firefloor"][p]["room_wins"] = {**wins, "n_rooms": len(rooms)}
json.dump(OUT, open(V / "stats_seedavg.json", "w"), indent=1)
for blk in ("corpus", "bim_firefloor"):
    for p in ("interp", "extrap"):
        d = OUT[blk][p]; print(f"== {blk} {p} ==", "  ".join(f"{k} {v['mean']:.3f}(sd {v['seed_sd_mean']:.3f})" for k, v in d["condmacro"].items()))
        pv = d.get("paired", {}).get("U-Net") or d.get("paired_vs_unet")
        for k, v in pv.items(): print(f"   U-Net vs {k:15s} d={v['mean_diff']:+.3f} CI[{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] p={v['p_wilcoxon']:.4f} n={v['n_conditions']} W/L/T {v['wins']}/{v['losses']}/{v['ties']}")
        if blk == "corpus":
            for k, v in d["paired"]["Hybrid (blend)"].items(): print(f"   Hybrid vs {k:14s} d={v['mean_diff']:+.3f} p={v['p_wilcoxon']:.4f} W/L {v['wins']}/{v['losses']}")
        else:
            for fam, dd in d["paired_vs_unet_by_building"].items(): print(f"   [{fam}] " + "  ".join(f"U-Net vs {k}: d={v['mean_diff']:+.3f} p={v['p_wilcoxon']:.3f} n={v['n_conditions']}" for k, v in dd.items()))
            print("   room wins", d["room_wins"])
