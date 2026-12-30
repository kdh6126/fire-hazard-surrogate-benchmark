# -*- coding: utf-8 -*-
"""Soot-yield sensitivity of the reference hazard fields (reviewer R3-M2). In FDS simple chemistry the soot mass
fraction scales with the prescribed soot yield; the thresholded hazard region at yield Ys and threshold T therefore equals
the region at yield Ys' and threshold T*Ys'/Ys up to the small radiative feedback. We verify this on re-runs at
SOOT_YIELD 0.05 and 0.2 (base 0.1): pointwise scaling ratio, and IoU between the base high-risk mask and the re-run mask
(a) at the same threshold and (b) at the yield-rescaled threshold.  python code/soot_yield_check.py"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fds_slice import read_slice
from iou_eval_all import coarsen
ROOT = Path(__file__).resolve().parent.parent
V2 = "--v2" in sys.argv
S = ROOT / ("datasets/bim_fds/sens/soot_v2" if V2 else "datasets/bim_fds/sens/soot")
CASES = {("duplex_f0_r7_h1000_open" if V2 else "duplex_f0_r7_h1000"): ("Duplex", 0, (19, 54)), ("fzkhaus_f0_r5_h1000_open" if V2 else "fzkhaus_f0_r5_h1000"): ("FZK-Haus", 0, (24, 22))}
OUT = {}
for chid, (model, floor, grid) in CASES.items():
    base = ROOT / ("datasets/bim_fds/family_v2/open" if V2 else "datasets/bim_fds/family") / model / f"{chid}_1_{3*floor+1}.sf"
    if not base.exists(): continue
    Yb = read_slice(base)["data"][:, :, :, 0]; nt = Yb.shape[0]; k0 = int(0.3 * nt); res = {}
    for sy, tag in ((0.05, "sy005"), (0.2, "sy02")):
        f = S / f"{chid}_{tag}_1_{3*floor+1}.sf"
        if not f.exists(): continue
        Ys = read_slice(f)["data"][:, :, :, 0]; n = min(len(Ys), len(Yb))
        if n < nt: print('incomplete', f.name, n, '/', nt); continue
        ratio = []; iou_same = []; iou_resc = []; frac_b = []; frac_s = []
        for k in range(k0, n):
            b = coarsen(Yb[k], *grid); s = coarsen(Ys[k], *grid); m = (b > 1e-4) & (s > 1e-4)
            if m.sum() > 5: ratio.append(np.median(s[m] / b[m]))
            Gb = b >= 2e-3; Gs = s >= 2e-3; Gr = s >= 2e-3 * (sy / 0.1)
            if (Gb | Gs).any(): iou_same.append((Gb & Gs).sum() / (Gb | Gs).sum())
            if (Gb | Gr).any(): iou_resc.append((Gb & Gr).sum() / (Gb | Gr).sum())
            frac_b.append(Gb.mean()); frac_s.append(Gs.mean())
        res[tag] = {"soot_yield": sy, "expected_ratio": sy / 0.1, "median_pointwise_ratio": round(float(np.median(ratio)), 3), "ratio_p10_p90": [round(float(np.percentile(ratio, 10)), 3), round(float(np.percentile(ratio, 90)), 3)],
                    "iou_highrisk_same_threshold": round(float(np.mean(iou_same)), 3), "iou_highrisk_rescaled_threshold": round(float(np.mean(iou_resc)), 3),
                    "highrisk_frac_base": round(float(np.mean(frac_b)), 4), "highrisk_frac_rerun_same_thr": round(float(np.mean(frac_s)), 4), "frames": len(frac_b)}
        print(chid, tag, res[tag])
    OUT[chid] = res
out = ROOT / ("validation/soot_yield_check_v2.json" if V2 else "validation/soot_yield_check.json"); json.dump(OUT, open(out, "w"), indent=1); print("saved", out)
