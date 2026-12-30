# -*- coding: utf-8 -*-
"""Figures for the revised building results from validation/bim2/stats_<family>_k<k0>.json.
  python code/fig_bim2_results.py --family open [--k0 0.3]
(a) fig_bim2_models.png   : condition-macro fire-floor IoU of every predictor, interpolation / leave-room-out / time-block, per building
(b) fig_bim2_rooms.png    : per-room leave-room-out IoU (U-Net, CNN, fire-aligned retrieval, coordinate regression, plain retrieval)
(c) fig_bim2_thresholds.png: leave-room-out IoU versus threshold (grades 1-3 and the two tenability thresholds), with recall
(d) fig_bim2_doors.png    : open vs closed door state, if both stats files exist"""
import json, argparse
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--family", default="open"); ap.add_argument("--k0", type=float, default=0.3); A = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent; V = ROOT / "validation/bim2"; FIG = ROOT / "docs/JBE/revision/figs"; FIG.mkdir(parents=True, exist_ok=True)
S = json.load(open(V / f"stats_{A.family}_k{A.k0:g}.json"))
ORDER = ["cnn", "unet", "cnn_ra", "dreg", "nn", "nn_align", "knn3", "knn3_align", "hyb05", "gated"]
NICE = {"cnn": "CNN", "unet": "U-Net", "cnn_ra": "RA-CNN", "dreg": "Coord.\nregression", "nn": "Retrieval", "nn_align": "Retrieval\n(aligned)", "knn3": "3-NN", "knn3_align": "3-NN\n(aligned)", "hyb05": "Hybrid\nblend", "gated": "Gate\nblend"}
COL = {"cnn": "#4C78A8", "unet": "#1F3860", "cnn_ra": "#7FA6D3", "dreg": "#59A14F", "nn": "#E15759", "nn_align": "#B2182B", "knn3": "#F28E8E", "knn3_align": "#D9534F", "hyb05": "#F2A541", "gated": "#C98A2B"}
models = [m for m in ORDER if m in S["condmacro"][next(iter(S["condmacro"]))]["pooled"]]
protos = [p for p in ("interp", "extrap", "timeblock") if p in S["condmacro"]]; fams = [f for f in ("Duplex", "FZK-Haus", "Institute", "SmileyWest") if f in S["condmacro"][protos[0]]]
FAMNICE = {"SmileyWest": "Smiley West"}
# (a)
fig, axes = plt.subplots(1, len(protos), figsize=(5.2 * len(protos), 4.2), sharey=True)
axes = np.atleast_1d(axes); w = 0.38
for ax, p in zip(axes, protos):
    for j, fam in enumerate(fams):
        vals = [S["condmacro"][p][fam].get(m, {}).get("iou", np.nan) for m in models]; sds = [S["condmacro"][p][fam].get(m, {}).get("seed_sd", 0) for m in models]
        ax.bar(np.arange(len(models)) + (j - 0.5) * w, vals, w, yerr=sds, color=[COL[m] for m in models], alpha=1.0 if j == 0 else 0.55, edgecolor="k", linewidth=0.4, capsize=2, label=FAMNICE.get(fam, fam))
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels([NICE[m] for m in models], fontsize=7.5); ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.3)
    ax.set_title({"interp": "(a) within-condition interpolation", "extrap": "(b) leave-room-out", "timeblock": "(c) held-out last 30 % of every run"}[p], fontsize=10)
axes[0].set_ylabel("condition-macro IoU, fire floor (grade $\\geq$2)"); axes[0].legend(fontsize=8, title=f"dark = {FAMNICE.get(fams[0], fams[0])}, light = {FAMNICE.get(fams[1], fams[1])}" if len(fams) > 1 else None, title_fontsize=7)
fig.tight_layout(); fig.savefig(FIG / f"fig_bim2_models_{A.family}.png", dpi=250); plt.close(fig)
# (b) rooms
if "rooms" in S:
    rooms = list(S["rooms"].keys()); show = ["unet", "cnn", "dreg", "nn_align", "nn"]
    fig, ax = plt.subplots(figsize=(11, 3.8)); w = 0.16
    for j, m in enumerate(show):
        ax.bar(np.arange(len(rooms)) + (j - 2) * w, [S["rooms"][r][m] for r in rooms], w, color=COL[m], edgecolor="k", linewidth=0.3, label=NICE[m].replace("\n", " "))
    ax.set_xticks(np.arange(len(rooms))); ax.set_xticklabels([r.split("/")[1] + ("\n" + r.split("/")[0][:3]) for r in rooms], fontsize=7.5); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    ax.set_ylabel("leave-room-out IoU (grade $\\geq$2)"); ax.legend(fontsize=8, ncol=5, loc="upper left"); ax.set_xlabel("held-out fire room (mean of both heat-release rates and all seeds)")
    fig.tight_layout(); fig.savefig(FIG / f"fig_bim2_rooms_{A.family}.png", dpi=250); plt.close(fig)
# (c) thresholds
if "thresholds" in S and "extrap" in S["thresholds"]:
    keys = ["s10", "s5", "1", "2", "3"]; lab = {"s10": "vis. 10 m\n(2.9e-5)", "s5": "vis. 5 m\n(5.7e-5)", "1": "grade 1\n(5e-4)", "2": "grade 2\n(2e-3)", "3": "grade 3\n(5e-3)"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in ["unet", "cnn", "dreg", "nn_align", "nn", "hyb05"]:
        axes[0].plot(range(5), [S["thresholds"]["extrap"][k][m] for k in keys], "-o", color=COL[m], label=NICE[m].replace("\n", " "), ms=4)
        if "missed" in S: axes[1].plot([0, 3], [1 - S["missed"]["extrap"][k][m]["fn_rate"] for k in ("s10", "2")], "-o", color=COL[m], ms=4)
    axes[0].set_xticks(range(5)); axes[0].set_xticklabels([lab[k] for k in keys], fontsize=8); axes[0].set_ylabel("leave-room-out IoU"); axes[0].set_ylim(0, 1); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7.5, ncol=2)
    axes[0].set_title("(a) IoU versus soot threshold", fontsize=10)
    axes[1].set_xticks([0, 3]); axes[1].set_xticklabels([lab["s10"], lab["2"]], fontsize=8); axes[1].set_ylabel("pooled hazard-cell recall (1 $-$ FN rate)"); axes[1].set_ylim(0, 1); axes[1].grid(alpha=0.3)
    axes[1].set_title("(b) recall of reference hazard cells", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / f"fig_bim2_thresholds_{A.family}.png", dpi=250); plt.close(fig)
# (d) door states
other = {"open": "closed", "closed": "open", "open3": "closed3", "closed3": "open3"}.get(A.family)
po = V / f"stats_{other}_k{A.k0:g}.json" if other else None
if po and po.exists():
    S2 = json.load(open(po)); fig, ax = plt.subplots(figsize=(9, 3.8)); w = 0.38
    for j, (tag, st) in enumerate(((A.family, S), (other, S2))):
        vals = [st["condmacro"]["extrap"]["pooled"].get(m, {}).get("iou", np.nan) for m in models]; sds = [st["condmacro"]["extrap"]["pooled"].get(m, {}).get("seed_sd", 0) for m in models]
        ax.bar(np.arange(len(models)) + (j - 0.5) * w, vals, w, yerr=sds, color=[COL[m] for m in models], alpha=1.0 if j == 0 else 0.5, edgecolor="k", linewidth=0.4, capsize=2, label=f"interior doors {tag.rstrip('3')}")
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels([NICE[m] for m in models], fontsize=7.5); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3); ax.set_ylabel("leave-room-out IoU, fire floor (grade $\\geq$2)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / ("fig_bim2_doors.png" if A.family in ("open", "closed") else "fig_bim2_doors_v3.png"), dpi=250); plt.close(fig)
print("figures written to", FIG)
