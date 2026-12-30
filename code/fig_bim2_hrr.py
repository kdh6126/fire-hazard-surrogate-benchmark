# -*- coding: utf-8 -*-
"""Heat-release-rate extrapolation figure (reviewer R2-3): fire-floor condition-macro IoU of the predictors on the Duplex and
FZK-Haus at HRRPUA 250 and 2000 kW/m2, (a) high-risk grade, (b) 10 m-visibility threshold; filled bars = level unseen in
training (hrrx), hollow bars = level seen (hrri). Mean over three seeds. Reads validation/bim2/hrr_seed<s>.json.
Output: docs/JBE/revision/figs/fig_bim2_hrr.png and validation/bim2/stats_hrr.json"""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; V = ROOT / "validation/bim2"; FIG = ROOT / "docs/JBE/revision/figs"
ORDER = ["cnn", "unet", "cnn_ra", "dreg", "nn_align", "hyb05", "gated"]
NICE = {"cnn": "CNN", "unet": "U-Net", "cnn_ra": "RA-CNN", "dreg": "Coord.\nregression", "nn_align": "Retrieval\n(aligned)", "hyb05": "Hybrid\nblend", "gated": "Gate\nblend"}
COL = {"cnn": "#4C78A8", "unet": "#1F3860", "cnn_ra": "#7FA6D3", "dreg": "#59A14F", "nn_align": "#B2182B", "hyb05": "#F2A541", "gated": "#C98A2B"}
runs = [json.load(open(V / f"hrr_seed{s}.json"))["records"] for s in (0, 1, 2)]
MODELS = json.load(open(V / "hrr_seed0.json"))["meta"]["models"]
def condmacro(proto, level, thr, fam=None):
    per = defaultdict(lambda: defaultdict(list)); ne = defaultdict(list); seedv = defaultdict(list)
    for si, recs in enumerate(runs):
        pc = defaultdict(lambda: defaultdict(list))
        for r in recs:
            if r["proto"] != proto or r["floor"] != r["firefloor"] or r["early"] or not r["cond"].split("_h")[1].startswith(level): continue
            if fam and r["fam"] != fam: continue
            for m in MODELS: pc[r["cond"]][m].append(r["m"][m][thr][2]); per[r["cond"]][m].append(r["m"][m][thr][2])
            t = r["m"]["cnn"][thr]; ne[r["cond"]].append(int(t[4] + t[6] > 0))
        for m in MODELS: seedv[m].append(np.mean([np.mean(pc[c][m]) for c in pc]))
    return ({m: float(np.mean([np.mean(per[c][m]) for c in per])) for m in MODELS}, {m: float(np.std(seedv[m])) for m in MODELS},
            float(np.mean([np.mean(v) for v in ne.values()])), len(per))
S = {}
for proto in ("hrrx", "hrri"):
    for level in ("250", "2000"):
        for thr in ("2", "s10"):
            for fam in (None, "Duplex", "FZK-Haus"):
                mu, sd, nef, n = condmacro(proto, level, thr, fam)
                S[f"{proto}/{level}/{thr}/{fam or 'pooled'}"] = {"iou": mu, "seed_sd": sd, "frac_frames_with_hazard": nef, "n_conditions": n}
json.dump(S, open(V / "stats_hrr.json", "w"), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True); w = 0.2
for ax, thr, title in zip(axes, ("2", "s10"), ("(a) high-risk grade", "(b) 10 m-visibility threshold")):
    x = np.arange(len(ORDER))
    for j, (level, proto, hatch, alpha) in enumerate((("250", "hrrx", "", 1.0), ("250", "hrri", "//", 0.35), ("2000", "hrrx", "", 1.0), ("2000", "hrri", "//", 0.35))):
        st = S[f"{proto}/{level}/{thr}/pooled"]; vals = [st["iou"][m] for m in ORDER]; sds = [st["seed_sd"][m] for m in ORDER]
        off = (-1.5 + j) * w + (0.0 if j < 2 else 0.04)
        ax.bar(x + off, vals, w, yerr=sds, color=[COL[m] for m in ORDER], alpha=alpha, hatch=hatch, edgecolor="k", linewidth=0.4, capsize=1.5,
               label=f"{level} kW/m$^2$, level {'unseen' if proto == 'hrrx' else 'seen'}")
    ax.set_xticks(x); ax.set_xticklabels([NICE[m] for m in ORDER], fontsize=8); ax.set_ylim(0, 1.02); ax.grid(axis="y", alpha=0.3); ax.set_title(title, fontsize=10)
axes[0].set_ylabel("condition-macro IoU, fire floor")
h, l = axes[0].get_legend_handles_labels(); axes[0].legend(h, l, fontsize=7, loc="lower left", ncol=2, title="left pair 250, right pair 2000 kW/m$^2$; hatched = level seen", title_fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig_bim2_hrr.png", dpi=250); print("saved fig_bim2_hrr.png")
for k in ("hrrx/250/2/pooled", "hrrx/2000/2/pooled", "hrrx/250/s10/pooled", "hrrx/2000/s10/pooled", "hrri/250/2/pooled", "hrri/2000/2/pooled"):
    print(k, {m: round(S[k]["iou"][m], 3) for m in ORDER}, "sd", {m: round(S[k]["seed_sd"][m], 3) for m in ("cnn", "unet", "cnn_ra", "dreg")}, "hazard frac", round(S[k]["frac_frames_with_hazard"], 2))
