# -*- coding: utf-8 -*-
"""Heat-release-rate extrapolation on the corrected Duplex / FZK-Haus family (reviewer R2-3).
Training family = v2 doors-open cases (500 and 1000 kW/m2); test family = the same 13 rooms at 250 and 2000 kW/m2
(family_v3/hrr). Two protocols: 'hrrx' (train on the two inner HRR levels, test on the outer two: HRR extrapolation),
'hrri' (train on the inner levels plus the even frames of the outer levels, test on the odd frames of the outer levels:
same rooms, HRR levels seen). The HRR descriptor is normalized by the common maximum (2000 kW/m2) in both families.
  python code/bim_family_hrr_ext.py --seed 0 --threads 4
Output: validation/bim2/hrr_seed<seed>.json (+ pred/hrr_seed<s>_<model>_<proto>_f-1.npz)"""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = [sys.argv[0], "--family", "open"] + sys.argv[1:]
import bim_family_eval2 as B
B.HMAX = 2000.0; B.TAG = f"hrr_seed{B.A.seed}"
CEXT = json.load(open(B.BIM / "family_v3/conditions_ext.json"))["hrr"]
t_all = time.time(); RECS = []; META = {"seed": B.A.seed, "family": "hrr", "k0": B.A.k0, "models": list(B.MODELS), "fams": {}}
for model in ("Duplex", "FZK-Haus"):
    inst_tr, conds_tr, L = B.build(model)
    C0, F0 = B.C, B.FAM; B.C, B.FAM = CEXT, B.BIM / "family_v3/hrr"; inst_te, conds_te, _ = B.build(model); B.C, B.FAM = C0, F0
    if not inst_tr or not inst_te: print("missing cases", model, len(inst_tr), len(inst_te)); continue
    grid = B.GRID[model]; fm = {"n_train_conditions": len(conds_tr), "n_test_conditions": len(conds_te), "train_s": {}}
    print(f"[hrr {model}] train {len(conds_tr)} conditions / {len(inst_tr)} instances; test {len(conds_te)} / {len(inst_te)}", flush=True)
    for proto in ("hrrx", "hrri"):
        if proto == "hrrx": tr = [r for r in inst_tr if r["k"] % 2 == 0]; te = inst_te
        else: tr = [r for r in inst_tr if r["k"] % 2 == 0] + [r for r in inst_te if r["k"] % 2 == 0]; te = [r for r in inst_te if r["k"] % 2 == 1]
        M, mu, sd, T = B.train_all(tr, grid, L); recs, _ = B.evaluate(te, tr, M, mu, sd, grid, L, model, proto, -1, False); RECS += recs; fm["train_s"][proto] = T
        for h in (250, 2000):
            sub = [r for r in recs if r["floor"] == r["firefloor"] and not r["early"] and r["cond"].split("_h")[1].startswith(str(h))]
            if sub: print(f"[hrr {model} {proto} HRRPUA {h} fire-floor grade>=2] N={len(sub)} " + " ".join(f"{k} {np.mean([r['m'][k]['2'][2] for r in sub]):.3f}" for k in B.MODELS), flush=True)
    META["fams"][model] = fm
META["minutes"] = round((time.time() - t_all) / 60, 1)
json.dump({"meta": META, "records": RECS}, open(B.OUTD / f"{B.TAG}.json", "w")); print("saved", B.OUTD / f"{B.TAG}.json", len(RECS))
