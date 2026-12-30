# -*- coding: utf-8 -*-
"""Grid sensitivity of the building reference hazard maps (reviewer R2-6 / R3-M3).
Representative cases of the corrected 'open' family re-run at 0.167 m (one case) and 0.125 m (four cases) with the
identical obstruction set. For every frame of the evaluation window the head-height soot slice of the fire floor is
block-averaged to the evaluation grid (as in the benchmark) and compared with the 0.25 m reference:
IoU of the high-risk mask (grade >= 2) and of the tenability mask (visibility < 10 m), hazard-area fractions, and the
pointwise relative change of the field. Output: validation/mesh_bim.json  python code/mesh_bim_check.py"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fds_slice import read_slice
from iou_eval_all import coarsen
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"; S = BIM / "sens/mesh"
C = json.load(open(BIM / "family_v2/conditions_v2.json"))["open"]; GRID = {"Duplex": (19, 54), "FZK-Haus": (24, 22)}
THR = {"grade2": 2e-3, "grade1": 5e-4, "vis10": 2.87e-5}
def fire_floor_slice(d, chid, f):
    p = d / f"{chid}_1_{3*f+1}.sf"
    if not p.exists() or not (d / f"{chid}.out").exists() or "STOP: FDS completed successfully" not in (d / f"{chid}.out").read_text(errors="ignore"): return None
    s = read_slice(p); assert "SOOT" in s["quantity"]; return s["times"], s["data"][:, :, :, 0]
OUT = {}
for model in C:
    for case in C[model]["cases"]:
        chid = case["chid"]; base = fire_floor_slice(BIM / "family_v2/open" / model, chid, case["floor"])
        if base is None: continue
        for tag, dx in (("dx0167", 0.167), ("dx0125", 0.125)):
            fine = fire_floor_slice(S, f"{chid}_{tag}", case["floor"])
            if fine is None: continue
            tb, Yb = base; tf, Yf = fine; n = min(len(tb), len(tf)); k0 = int(0.3 * n); g = GRID[model]; res = {k: [] for k in THR}; fb = {k: [] for k in THR}; ff = {k: [] for k in THR}; rel = []
            for k in range(k0, n):
                b = coarsen(Yb[k], *g); f_ = coarsen(Yf[k], *g)
                for key, thr in THR.items():
                    Gb = b >= thr; Gf = f_ >= thr; u = (Gb | Gf).sum()
                    if u: res[key].append((Gb & Gf).sum() / u)
                    fb[key].append(Gb.mean()); ff[key].append(Gf.mean())
                m = (b > 1e-5) | (f_ > 1e-5)
                if m.any(): rel.append(np.abs(f_[m] - b[m]).sum() / max(b[m].sum(), 1e-12))
            OUT[f"{chid}_{tag}"] = {"model": model, "dx_fine": dx, "frames": n - k0, **{f"iou_{k}": round(float(np.mean(v)), 3) for k, v in res.items() if v},
                                    **{f"frac_{k}_coarse": round(float(np.mean(fb[k])), 4) for k in THR}, **{f"frac_{k}_fine": round(float(np.mean(ff[k])), 4) for k in THR},
                                    "mean_rel_L1_change": round(float(np.mean(rel)), 3), "peak_soot_coarse": float(Yb.max()), "peak_soot_fine": float(Yf.max())}
            print(f"{chid} {tag}:", {k: v for k, v in OUT[f'{chid}_{tag}'].items() if k.startswith(('iou', 'frac_grade2', 'frac_vis10', 'mean'))})
json.dump(OUT, open(ROOT / "validation/mesh_bim.json", "w"), indent=1); print("saved validation/mesh_bim.json")
