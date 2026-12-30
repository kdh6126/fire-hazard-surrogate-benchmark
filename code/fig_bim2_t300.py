# -*- coding: utf-8 -*-
"""Run-length sensitivity (reviewer R2-3): the 26 main doors-open cases of the Duplex and FZK-Haus re-solved to 300 s
(family t300) against the 120 s runs (family open). Four diagnostics on the leave-room-out protocol (fire floor, main window
= normalized time >= 0.3, i.e. from 36 s of a 120 s run and from 90 s of a 300 s run):
  1. hazard extent: share of frames whose reference map has high-risk cells, and mean high-risk cell fraction;
  2. per-model IoU at 120 s and 300 s (condition-macro, three seeds);
  3. rank stability of the predictors between the two run lengths (Spearman over the ten predictors, top three);
  4. time-resolved IoU of the 300 s runs in 30 s bins (is the extra skill a late-window effect?).
Output: validation/bim2/stats_t300.json, docs/JBE/revision/figs/fig_bim2_t300.png
  python code/fig_bim2_t300.py --seeds 0,1,2"""
import json, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0,1,2"); A = ap.parse_args()
SEEDS = [int(s) for s in A.seeds.split(",")]
ROOT = Path(__file__).resolve().parent.parent; V = ROOT / "validation/bim2"; FIG = ROOT / "docs/JBE/revision/figs"
DT = 2.0   # s per frame in both families (120 s / 60 frames, 300 s / 150 frames)
ORDER = ["cnn", "unet", "cnn_ra", "dreg", "nn", "nn_align", "knn3", "knn3_align", "hyb05", "gated"]
NICE = {"cnn": "CNN", "unet": "U-Net", "cnn_ra": "RA-CNN", "dreg": "Coord.\nregression", "nn": "Retrieval", "nn_align": "Retrieval\n(aligned)",
        "knn3": "3-NN", "knn3_align": "3-NN\n(aligned)", "hyb05": "Hybrid\nblend", "gated": "Gate\nblend"}
COL = {"cnn": "#4C78A8", "unet": "#1F3860", "cnn_ra": "#7FA6D3", "dreg": "#59A14F", "nn": "#E15759", "nn_align": "#B2182B", "knn3": "#F28E8C",
       "knn3_align": "#D6604D", "hyb05": "#F2A541", "gated": "#C98A2B"}
FAMS = ("Duplex", "FZK-Haus")
def load(tag): return {s: json.load(open(V / f"{tag}_seed{s}_k0.3.json"))["records"] for s in SEEDS}
R120, R300 = load("open"), load("t300")
MODELS = ORDER
def sel(recs, fam=None, tlo=None, thi=None):
    for r in recs:
        if r["proto"] != "extrap" or r["floor"] != r["firefloor"] or r["early"]: continue
        if fam and r["fam"] != fam: continue
        t = r["k"] * DT
        if tlo is not None and t < tlo: continue
        if thi is not None and t >= thi: continue
        yield r
def condmacro(runs, fam=None, thr="2", tlo=None, thi=None):
    seedv = defaultdict(list); n = 0
    for s, recs in runs.items():
        pc = defaultdict(lambda: defaultdict(list))
        for r in sel(recs, fam, tlo, thi):
            for m in MODELS: pc[r["cond"]][m].append(r["m"][m][thr][2])
        n = len(pc)
        for m in MODELS: seedv[m].append(np.mean([np.mean(pc[c][m]) for c in pc]) if pc else np.nan)
    return {m: float(np.mean(seedv[m])) for m in MODELS}, {m: float(np.std(seedv[m])) for m in MODELS}, n
def extent(runs, fam=None, tlo=None, thi=None):
    recs = runs[SEEDS[0]]; per = defaultdict(list); dens = defaultdict(list)
    for r in sel(recs, fam, tlo, thi): per[r["cond"]].append(int(r["dens"]["2"] > 0)); dens[r["cond"]].append(r["dens"]["2"])
    return (float(np.mean([np.mean(v) for v in per.values()])), float(np.mean([np.mean(v) for v in dens.values()]))) if per else (float("nan"),) * 2
S = {"seeds": SEEDS, "models": MODELS, "window": {}, "bins": {}}
for fam in (None, *FAMS):
    key = fam or "pooled"
    for tag, runs in (("120", R120), ("300", R300)):
        for thr in ("2", "s10"):
            mu, sd, n = condmacro(runs, fam, thr); S["window"][f"{tag}/{key}/{thr}"] = {"iou": mu, "seed_sd": sd, "n_conditions": n}
        hf, hc = extent(runs, fam); S["window"][f"{tag}/{key}/extent"] = {"hazard_frame_share": hf, "hazard_cell_fraction": hc}
    a = S["window"][f"120/{key}/2"]["iou"]; b = S["window"][f"300/{key}/2"]["iou"]
    ra = np.argsort(np.argsort([-a[m] for m in MODELS])); rb = np.argsort(np.argsort([-b[m] for m in MODELS]))
    S["window"][f"rank/{key}"] = {"spearman": float(spearmanr(ra, rb)[0]), "top3_120": sorted(MODELS, key=lambda m: -a[m])[:3], "top3_300": sorted(MODELS, key=lambda m: -b[m])[:3],
                                  "delta": {m: round(b[m] - a[m], 3) for m in MODELS}}
# time-resolved (30 s bins); 120 s family bins from 36 s, 300 s family bins from 90 s
BINS120 = [(36, 60), (60, 90), (90, 120)]; BINS300 = [(90, 120), (120, 150), (150, 180), (180, 210), (210, 240), (240, 270), (270, 300)]
for fam in (None, *FAMS):
    key = fam or "pooled"
    for tag, runs, bins in (("120", R120, BINS120), ("300", R300, BINS300)):
        for lo, hi in bins:
            mu, sd, n = condmacro(runs, fam, "2", lo, hi); hf, hc = extent(runs, fam, lo, hi)
            S["bins"][f"{tag}/{key}/{lo}-{hi}"] = {"iou": mu, "seed_sd": sd, "hazard_frame_share": hf, "hazard_cell_fraction": hc}
json.dump(S, open(V / "stats_t300.json", "w"), indent=1)
# ---- figure: (a) IoU 120 vs 300 per predictor, pooled; (b) time-resolved IoU of the 300 s runs (and the 120 s runs) for the main predictors
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]; x = np.arange(len(ORDER)); w = 0.38
for j, (tag, alpha, lab) in enumerate((("120", 0.45, "120 s runs"), ("300", 1.0, "300 s runs"))):
    mu = S["window"][f"{tag}/pooled/2"]["iou"]; sd = S["window"][f"{tag}/pooled/2"]["seed_sd"]
    ax.bar(x + (j - 0.5) * w, [mu[m] for m in ORDER], w, yerr=[sd[m] for m in ORDER], color=[COL[m] for m in ORDER], alpha=alpha, edgecolor="k", linewidth=0.4, capsize=2, label=lab)
ax.set_xticks(x); ax.set_xticklabels([NICE[m] for m in ORDER], fontsize=7.5); ax.set_ylim(0, 1); ax.set_ylabel("leave-room-out IoU, fire floor (grade $\\geq$2)")
ax.set_title("(a) run length, Duplex + FZK-Haus pooled", fontsize=10); ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=0.3)
ax = axes[1]
for m in ("dreg", "unet", "cnn", "nn_align", "gated"):
    for tag, bins, ls in (("300", BINS300, "-"), ("120", BINS120, "--")):
        xs = [(lo + hi) / 2 for lo, hi in bins]; ys = [S["bins"][f"{tag}/pooled/{lo}-{hi}"]["iou"][m] for lo, hi in bins]
        ax.plot(xs, ys, ls, color=COL[m], marker="o" if tag == "300" else "s", ms=3.5, lw=1.4, label=NICE[m].replace("\n", " ") if tag == "300" else None)
hz = [S["bins"][f"300/pooled/{lo}-{hi}"]["hazard_cell_fraction"] for lo, hi in BINS300]
ax2 = ax.twinx(); ax2.plot([(lo + hi) / 2 for lo, hi in BINS300], hz, ":", color="0.4", lw=1.2, label="high-risk cell fraction (300 s)"); ax2.set_ylim(0, max(hz) * 2.2 if max(hz) > 0 else 1); ax2.set_ylabel("high-risk cell fraction of the reference", color="0.4", fontsize=8); ax2.tick_params(axis="y", colors="0.4", labelsize=8)
ax.axvline(120, color="k", lw=0.8, ls=":"); ax.set_xlabel("time after ignition (s)"); ax.set_ylim(0, 1); ax.set_title("(b) time-resolved (solid 300 s runs, dashed 120 s runs)", fontsize=10); ax.grid(alpha=0.3)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(FIG / "fig_bim2_t300.png", dpi=200); print("saved", FIG / "fig_bim2_t300.png")
for key in ("pooled", *FAMS):
    print(f"== {key}: 120 s extrap grade2 " + " ".join(f"{m} {S['window'][f'120/{key}/2']['iou'][m]:.3f}" for m in ORDER))
    print(f"   {key}: 300 s extrap grade2 " + " ".join(f"{m} {S['window'][f'300/{key}/2']['iou'][m]:.3f}" for m in ORDER))
    print(f"   extent 120: {S['window'][f'120/{key}/extent']}  300: {S['window'][f'300/{key}/extent']}")
    print(f"   rank: {S['window'][f'rank/{key}']}")
for lo, hi in BINS300: print(f"   300 s bin {lo}-{hi}: " + " ".join(f"{m} {S['bins'][f'300/pooled/{lo}-{hi}']['iou'][m]:.2f}" for m in ("dreg", "unet", "cnn", "nn_align", "gated")) + f" | hazard frames {S['bins'][f'300/pooled/{lo}-{hi}']['hazard_frame_share']:.2f} cells {S['bins'][f'300/pooled/{lo}-{hi}']['hazard_cell_fraction']:.3f}")
for lo, hi in BINS120: print(f"   120 s bin {lo}-{hi}: " + " ".join(f"{m} {S['bins'][f'120/pooled/{lo}-{hi}']['iou'][m]:.2f}" for m in ("dreg", "unet", "cnn", "nn_align", "gated")) + f" | hazard frames {S['bins'][f'120/pooled/{lo}-{hi}']['hazard_frame_share']:.2f} cells {S['bins'][f'120/pooled/{lo}-{hi}']['hazard_cell_fraction']:.3f}")
