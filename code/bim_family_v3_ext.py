# -*- coding: utf-8 -*-
"""Heat-release-rate and duration extensions of the corrected (v2, doors open) Duplex / FZK-Haus family (reviewer R2-3).
  hrr : the 13 fire rooms of conditions_v2 with HRRPUA 250 and 2000 kW/m2 (0.56 and 4.5 MW), 120 s  -> family_v3/hrr/<model>
  t300: the 26 v2 cases (500 / 1000 kW/m2) run to 300 s                                                -> family_v3/t300/<model>
Geometry, burner footprints, slice planes and mesh are those of the v2 open-door decks. Writes family_v3/conditions_ext.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bim_family_gen as G1
from bim_family_gen import obst_lines, deck, BURN
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"; OUT = BIM / "family_v3"
C = json.load(open(BIM / "family_v2/conditions_v2.json"))["open"]
conds = {"hrr": {}, "t300": {}}
for model in ("Duplex", "FZK-Haus"):
    z = np.load(BIM / "probe" / f"{model}_occ_v2_open.npz"); occ = z["occ"]; org = z["org"]; floors = C[model]["floors"]; obst = obst_lines(occ, org)
    base = C[model]; rooms = sorted({(c["floor"], c["room"]) for c in base["cases"]})
    for ext, hrrs, tend in (("hrr", (250.0, 2000.0), 120.0), ("t300", (500.0, 1000.0), 300.0)):
        G1.TEND = tend; d = OUT / ext / model; d.mkdir(parents=True, exist_ok=True)
        conds[ext][model] = {**{k: base[k] for k in ("grid", "dx", "org", "n_obst", "floors")}, "tend": tend, "cases": []}
        for fl, rl in rooms:
            room = next(r for r in floors[fl]["rooms"] if r["label"] == rl)
            for h in hrrs:
                chid = f"{model.lower().replace('-', '')}_f{fl}_r{rl}_h{int(h)}_{ext}"
                (d / f"{chid}.fds").write_text(deck(chid, occ, org, floors, fl, room, h, obst))
                conds[ext][model]["cases"].append({"chid": chid, "floor": fl, "room": rl, "room_area": room["area_m2"], "fire_x": room["cx"], "fire_y": room["cy"], "z_slab_top": floors[fl]["z_slab_top"],
                                                   "hrrpua": h, "peak_hrr_MW": round(h * BURN * BURN / 1000, 2), "variant": "open", "ext": ext})
        print(f"{model} {ext}: {len(conds[ext][model]['cases'])} decks, T_END {tend:.0f}")
json.dump(conds, open(OUT / "conditions_ext.json", "w"), indent=1); print("saved", OUT / "conditions_ext.json")
