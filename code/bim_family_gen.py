# -*- coding: utf-8 -*-
"""Generate a BIM 'real-geometry' FDS family for the surrogate benchmark (JBE extension).
For each public IFC model (Duplex, FZK-Haus): voxelize at dx=0.25 (same as bim_to_fds.py),
detect floor slabs and rooms automatically, and write one deck per (fire room x HRRPUA):
  - burner 1.5x1.5 m at the room centroid on the slab top, HRRPUA in HRRPUAS
  - floor-plan slices (PBZ = slab top + 1.8 m) of SOOT MASS FRACTION, TEMPERATURE, VISIBILITY
    on every floor, plus one vertical TEMPERATURE slice through the fire
Outputs: datasets/bim_fds/family/<model>/<chid>.fds and family/conditions.json
Run:  python code/bim_family_gen.py            (uses datasets/bim_fds/probe/<model>_occ.npz if present)"""
import json, sys, numpy as np
from pathlib import Path
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"; OUT = BIM / "family"
DX = 0.25; HRRPUAS = (500.0, 1000.0); TEND = 120.0; BURN = 1.5; MIN_ROOM = 8.0; MAX_ROOMS_PER_FLOOR = 4

def occupancy(model):
    p = BIM / "probe" / f"{model}_occ.npz"
    if p.exists():
        z = np.load(p); return z["occ"], z["org"]
    from bim_to_fds import load_mesh
    m = load_mesh(BIM / "ifc" / f"{model}.ifc"); m.apply_translation(-m.bounds[0]); vox = m.voxelized(pitch=DX)
    return vox.matrix, vox.transform[:3, 3] - DX / 2

def floors_and_rooms(occ, org):
    """slab layers = local maxima of horizontal occupancy (>25%), separated by >=2 m; rooms = interior
    free components above the slab (air for 1.5 m), excluding the exterior component (touches the box edge)."""
    nx, ny, nz = occ.shape; frac = occ.mean(axis=(0, 1))
    cand = [k for k in range(nz - 8) if frac[k] > 0.25]
    clusters = []
    for k in cand:  # cluster candidate layers separated by < 8 layers (2 m)
        if clusters and k - clusters[-1][-1] < 8: clusters[-1].append(k)
        else: clusters.append([k])
    # the structural slab of a cluster = topmost layer with > 50 % occupancy (low partial walls above the
    # slab have ~25-30 %); if none exceeds 50 %, the topmost layer of the cluster
    slabs = [max([k for k in c if frac[k] > 0.5] or c) for c in clusters]
    floors = []
    for fi, k in enumerate(slabs):
        kk = k + 1
        free = ~occ[:, :, kk]
        for up in range(1, 7):
            if kk + up < nz: free &= ~occ[:, :, kk + up]
        lab, n = ndimage.label(free)
        edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
        rooms = []
        for i in range(1, n + 1):
            if i in edge: continue
            cells = np.argwhere(lab == i); area = len(cells) * DX * DX
            if area < MIN_ROOM: continue
            ci, cj = cells.mean(axis=0)
            # burner footprint must be free: search the free cell closest to the centroid whose 6x6 patch is free
            best = None; bd = 1e9; w = int(round(BURN / DX))
            for (i0, j0) in cells:
                if i0 + w > nx or j0 + w > ny: continue
                if (lab[i0:i0 + w, j0:j0 + w] == i).all():
                    d = (i0 + w / 2 - ci) ** 2 + (j0 + w / 2 - cj) ** 2
                    if d < bd: bd = d; best = (int(i0), int(j0))
            if best is None: continue
            rooms.append({"label": int(i), "area_m2": round(float(area), 1), "i0": best[0], "j0": best[1],
                          "cx": round(float(org[0] + (best[0] + w / 2) * DX), 2), "cy": round(float(org[1] + (best[1] + w / 2) * DX), 2)})
        rooms.sort(key=lambda r: -r["area_m2"]); rooms = rooms[:MAX_ROOMS_PER_FLOOR]
        z_top = float(org[2] + (k + 1) * DX)
        floors.append({"floor": fi, "slab_layer": int(k), "z_slab_top": round(z_top, 2), "z_head": round(z_top + 1.8, 2), "rooms": rooms})
    return floors

def obst_lines(occ, org):
    nx, ny, nz = occ.shape; L = []
    for k in range(nz):
        for j in range(ny):
            i = 0
            while i < nx:
                if occ[i, j, k]:
                    i0 = i
                    while i < nx and occ[i, j, k]: i += 1
                    L.append(f"&OBST XB={org[0]+i0*DX:.2f},{org[0]+i*DX:.2f},{org[1]+j*DX:.2f},{org[1]+(j+1)*DX:.2f},{org[2]+k*DX:.2f},{org[2]+(k+1)*DX:.2f}, SURF_ID='WALL' /")
                else: i += 1
    return L

def deck(chid, occ, org, floors, floor, room, hrrpua, obst):
    nx, ny, nz = occ.shape
    fx = org[0] + room["i0"] * DX; fy = org[1] + room["j0"] * DX; fz = floors[floor]["z_slab_top"]
    L = [f"&HEAD CHID='{chid}', TITLE='BIM family: floor {floor} room {room['label']} HRRPUA {hrrpua:.0f}' /",
         f"&MESH IJK={nx},{ny},{nz}, XB=0,{nx*DX:.2f},0,{ny*DX:.2f},0,{nz*DX:.2f} /",
         f"&TIME T_END={TEND:.0f} /", "&MISC TMPA=20. /", "&DUMP DT_SLCF=2.0, DT_HRR=2.0 /",
         "&REAC FUEL='PROPANE', SOOT_YIELD=0.1, CO_YIELD=0.02 /", "&SURF ID='WALL', RGB=200,200,200 /",
         "&VENT MB='XMIN', SURF_ID='OPEN' /", "&VENT MB='XMAX', SURF_ID='OPEN' /", "&VENT MB='YMIN', SURF_ID='OPEN' /",
         "&VENT MB='YMAX', SURF_ID='OPEN' /", "&VENT MB='ZMAX', SURF_ID='OPEN' /"] + obst + [
         f"&SURF ID='FIRE', HRRPUA={hrrpua:.0f}., COLOR='RED' /",
         f"&OBST XB={fx:.2f},{fx+BURN:.2f},{fy:.2f},{fy+BURN:.2f},{fz:.2f},{fz+0.25:.2f}, SURF_IDS='FIRE','INERT','INERT' /"]
    for f in floors:
        for q in ("QUANTITY='MASS FRACTION', SPEC_ID='SOOT'", "QUANTITY='TEMPERATURE'", "QUANTITY='VISIBILITY'"):
            L.append(f"&SLCF PBZ={f['z_head']:.2f}, {q} /")
    L.append(f"&SLCF PBY={fy+BURN/2:.2f}, QUANTITY='TEMPERATURE' /"); L.append("&TAIL /")
    return "\n".join(L) + "\n"

if __name__ == "__main__":
    conds = {}
    for model in ("Duplex", "FZK-Haus"):
        occ, org = occupancy(model); floors = floors_and_rooms(occ, org); obst = obst_lines(occ, org)
        d = OUT / model; d.mkdir(parents=True, exist_ok=True); conds[model] = {"grid": list(occ.shape), "dx": DX, "org": [float(v) for v in org], "n_obst": len(obst), "floors": floors, "cases": []}
        print(f"== {model}: grid {occ.shape} OBST {len(obst):,}")
        for f in floors: print(f"   floor {f['floor']} slab top z={f['z_slab_top']} head z={f['z_head']} rooms:", [(r['label'], r['area_m2']) for r in f['rooms']])
        n = 0
        for f in floors:
            for r in f["rooms"]:
                for h in HRRPUAS:
                    chid = f"{model.lower().replace('-', '')}_f{f['floor']}_r{r['label']}_h{int(h)}"
                    (d / f"{chid}.fds").write_text(deck(chid, occ, org, floors, f["floor"], r, h, obst))
                    conds[model]["cases"].append({"chid": chid, "floor": f["floor"], "room": r["label"], "room_area": r["area_m2"], "fire_x": r["cx"], "fire_y": r["cy"], "z_slab_top": f["z_slab_top"], "hrrpua": h, "peak_hrr_MW": round(h * BURN * BURN / 1000, 2)}); n += 1
        print(f"   -> {n} decks")
    json.dump(conds, open(OUT / "conditions.json", "w"), indent=1)
    print("saved", OUT / "conditions.json", "total cases", sum(len(v["cases"]) for v in conds.values()))
