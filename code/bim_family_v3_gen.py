# -*- coding: utf-8 -*-
"""Additional public IFC buildings for the revision (reviewer R2-1 / R2-3): generic IFC -> voxel -> FDS family generator.
Same conversion rules as the corrected v2 family (bim_family_v2_gen.py): only physical solids are voxelized, door and
window states are set explicitly from IfcRelFillsElement opening footprints (windows and envelope doors closed; interior
doors open in the 'open' variant, closed in the 'closed' variant), fire rooms are detected on the closed variant, one
1.5 x 1.5 m burner per room, HRRPUA 500 / 1000 kW/m2, 120 s.
Geometry is taken from the ifcopenshell geometry ITERATOR: for the KIT models, create_shape() of ifcopenshell 0.8.5
returned corrupted vertex arrays for a varying subset of products (|v| ~ 1e184), which the iterator does not.
`--check` re-voxelizes the Duplex and the FZK-Haus with the iterator on the v2 lattice and compares with the v2
occupancy, so the two generations are shown to agree.
  python code/bim_family_v3_gen.py --check
  python code/bim_family_v3_gen.py --models Institute,SmileyWest [--rooms-per-floor 2] [--tend 120]
Outputs: datasets/bim_fds/family_v3/<variant>/<model>/<chid>.fds, family_v3/conditions_v3.json,
         datasets/bim_fds/probe/<model>_occ_v3_<variant>.npz, validation/geom_audit_v3.json
"""
import json, sys, argparse, collections
from pathlib import Path
import numpy as np
from scipy import ndimage
import ifcopenshell, ifcopenshell.geom, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bim_family_gen as G1
from bim_family_gen import obst_lines, deck, BURN, MIN_ROOM
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"; DX = 0.25
EXCLUDE_ALWAYS = ("IfcSpace", "IfcOpeningElement", "IfcSite", "IfcAnnotation", "IfcGrid", "IfcBuilding", "IfcBuildingStorey", "IfcProject")
SLUG = {"Institute": "institute", "SmileyWest": "smiley", "Duplex": "duplex", "FZK-Haus": "fzkhaus"}
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="Institute,SmileyWest"); ap.add_argument("--check", action="store_true")
ap.add_argument("--rooms-per-floor", type=int, default=2); ap.add_argument("--tend", type=float, default=120.0)
ap.add_argument("--hrr", default="500,1000"); ap.add_argument("--out", default="family_v3"); ap.add_argument("--threads", type=int, default=8)
A = ap.parse_args(); OUT = BIM / A.out; HRRS = [float(h) for h in A.hrr.split(",")]; G1.TEND = A.tend


def iter_meshes(f):
    """(product, trimesh) for every product with geometry, world coordinates, via the geometry iterator."""
    s = ifcopenshell.geom.settings(); s.set(s.USE_WORLD_COORDS, True)
    it = ifcopenshell.geom.iterator(s, f, A.threads); out = []
    if not it.initialize(): return out
    while True:
        sh = it.get(); g = sh.geometry
        v = np.array(g.verts).reshape(-1, 3); fc = np.array(g.faces).reshape(-1, 3)
        if len(v) and len(fc):
            if not np.isfinite(v).all() or np.abs(v).max() > 1e4: print("   WARNING corrupted geometry", sh.type, sh.id)
            else: out.append((f.by_id(sh.id), trimesh.Trimesh(vertices=v, faces=fc, process=False)))
        if not it.next(): break
    return out


def vox_indices(mesh, T0, shape):
    if mesh.is_empty: return np.zeros((0, 3), int)
    vg = mesh.voxelized(pitch=DX); idx = np.rint((vg.points - T0) / DX).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1); return idx[ok]


def is_solid(prod): return prod.is_a() not in EXCLUDE_ALWAYS and not prod.is_a("IfcSpace") and not prod.is_a("IfcOpeningElement")


def build_occ(f, pm, T0, shape):
    """solid occupancy + explicit opening states (identical rules to bim_family_v2_gen.build_occ)."""
    def opening_box(idx):
        plan = np.zeros(shape[:2], bool); plan[idx[:, 0], idx[:, 1]] = True; plan = ndimage.binary_fill_holes(plan)
        return plan, int(idx[:, 2].min()), int(idx[:, 2].max())
    def set_box(occ, plan, z0, z1, value):
        ii, jj = np.where(plan)
        for k in range(z0, z1 + 1): occ[ii, jj, k] = value
    solid = np.zeros(shape, bool); per_prod = {}; kept = collections.Counter()
    for prod, m in pm:
        idx = vox_indices(m, T0, shape); per_prod[prod.id()] = idx
        if not len(idx) or not is_solid(prod) or prod.is_a("IfcDoor") or prod.is_a("IfcWindow"): continue
        solid[idx[:, 0], idx[:, 1], idx[:, 2]] = True; kept[prod.is_a()] += 1
    openings = []
    for r in f.by_type("IfcRelFillsElement"):
        op, el = r.RelatingOpeningElement, r.RelatedBuildingElement
        idx = per_prod.get(op.id(), np.zeros((0, 3), int))
        if not len(idx) or not (el.is_a("IfcDoor") or el.is_a("IfcWindow")): continue
        plan, z0, z1 = opening_box(idx)
        openings.append({"kind": "door" if el.is_a("IfcDoor") else "window", "name": (el.Name or "")[:30], "plan": plan, "z0": z0, "z1": z1, "id": el.id()})
    all_closed = solid.copy()
    for o in openings: set_box(all_closed, o["plan"], o["z0"], o["z1"], True)
    for o in openings:   # exterior door: with every opening closed, its ring touches an outdoor (edge) component AND an indoor one
        if o["kind"] != "door": o["exterior"] = None; continue
        band = slice(o["z0"] + 2, min(o["z0"] + 7, shape[2])); free = ~all_closed[:, :, band].any(axis=2); lab, n = ndimage.label(free)
        edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
        ring = ndimage.binary_dilation(o["plan"], iterations=2) & ~o["plan"]; touching = set(np.unique(lab[ring])) - {0}
        o["exterior"] = bool(touching & edge) and bool(touching - edge)
    variants = {}
    for var in ("open", "closed"):
        occ = solid.copy()
        for o in openings:
            set_box(occ, o["plan"], o["z0"], o["z1"], bool((o["kind"] == "window") or o["exterior"] or var == "closed"))
        variants[var] = occ
    doors_with_opening = {o["id"] for o in openings if o["kind"] == "door"}
    unfilled_doors = [(d.Name or "")[:30] for d in f.by_type("IfcDoor") if d.id() not in doors_with_opening]
    return variants, openings, per_prod, kept, unfilled_doors


def door_blockage(f, per_prod, occ, shape):
    fills = {r.RelatedBuildingElement.id(): r.RelatingOpeningElement for r in f.by_type("IfcRelFillsElement")}; out = []
    for d in f.by_type("IfcDoor"):
        op = fills.get(d.id())
        if op is None or not len(per_prod.get(op.id(), [])): out.append({"name": (d.Name or "")[:30], "blocked": None}); continue
        oidx = per_prod[op.id()]; z0 = oidx[:, 2].min(); band = oidx[(oidx[:, 2] >= z0 + 2) & (oidx[:, 2] <= z0 + 6)]
        if not len(band): out.append({"name": (d.Name or "")[:30], "blocked": None}); continue
        plan = np.zeros(shape[:2], bool); plan[band[:, 0], band[:, 1]] = True; plan = ndimage.binary_fill_holes(plan)
        ii, jj = np.where(plan); kk = np.arange(z0 + 2, min(z0 + 7, shape[2])); I, K = np.meshgrid(ii, kk, indexing="ij"); J, _ = np.meshgrid(jj, kk, indexing="ij")
        out.append({"name": (d.Name or "")[:30], "blocked": round(float(occ[I.ravel(), J.ravel(), K.ravel()].mean()), 3)})
    return out


def storey_floors(f, occ, org, shift):
    """one floor per IfcBuildingStorey whose elevation meets a slab (horizontal occupancy > 25 % within +-0.6 m)."""
    nz = occ.shape[2]; frac = occ.mean(axis=(0, 1)); floors = []
    for st in sorted(f.by_type("IfcBuildingStorey"), key=lambda s: float(s.Elevation or 0)):
        E = float(st.Elevation or 0) + shift[2]; kc = (E - org[2]) / DX; ks = [k for k in range(max(int(kc - 2.4), 0), min(int(kc + 2.4) + 1, nz - 8))]
        if not ks: continue
        thick = [k for k in ks if frac[k] >= 0.5]; k = max(thick) if thick else max(ks, key=lambda k: frac[k])   # topmost layer of the slab
        if frac[k] < 0.25: print(f"   storey {st.Name!r} at z={E:.2f}: no slab (max occupancy {frac[k]:.2f}) -> skipped"); continue
        z_top = float(org[2] + (k + 1) * DX)
        floors.append({"floor": len(floors), "storey": st.Name, "storey_elevation": round(E, 2), "slab_layer": int(k), "slab_occupancy": round(float(frac[k]), 3),
                       "z_slab_top": round(z_top, 2), "z_head": round(z_top + 1.8, 2), "rooms": []})
    return floors


def space_index(f, pm, shift):
    sp = []
    for prod, m in pm:
        if prod.is_a("IfcSpace"):
            b = m.bounds; sp.append(((prod.LongName or prod.Name or "")[:30], (b[0] + b[1]) / 2, b[0][2], b[1][2]))
    return sp


def detect_rooms(occ_closed, org, floors, spaces, n_per_floor):
    nx, ny, nz = occ_closed.shape; w = int(round(BURN / DX)); audit = []
    for fl in floors:
        kk = fl["slab_layer"] + 1; free = ~occ_closed[:, :, kk:min(kk + 7, nz)].any(axis=2); lab, n = ndimage.label(free)
        edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}; cand = []
        for i in range(1, n + 1):
            if i in edge: continue
            cells = np.argwhere(lab == i); area = len(cells) * DX * DX
            if area < MIN_ROOM: continue
            ci, cj = cells.mean(axis=0); best = None; bd = 1e9
            for (i0, j0) in cells:
                if i0 + w > nx or j0 + w > ny: continue
                if (lab[i0:i0 + w, j0:j0 + w] == i).all():
                    d = (i0 + w / 2 - ci) ** 2 + (j0 + w / 2 - cj) ** 2
                    if d < bd: bd = d; best = (int(i0), int(j0))
            if best is None: continue
            cx = float(org[0] + (best[0] + w / 2) * DX); cy = float(org[1] + (best[1] + w / 2) * DX); zc = fl["z_slab_top"] + 1.0
            near = [s for s in spaces if s[2] - 0.5 <= zc <= s[3] + 0.5]
            name = min(near, key=lambda s: (s[1][0] - cx) ** 2 + (s[1][1] - cy) ** 2)[0] if near else ""
            ext = cells.max(axis=0) - cells.min(axis=0) + 1; aspect = float(ext.max() / max(ext.min(), 1))
            cand.append({"label": int(i), "area_m2": round(float(area), 1), "aspect": round(aspect, 2), "i0": best[0], "j0": best[1], "cx": round(cx, 2), "cy": round(cy, 2), "space": name})
        # fixed selection rule: among non-corridor components (bounding-box aspect ratio < 3) take the largest, then repeatedly the
        # one farthest in plan from those already chosen (ties by area), up to n_per_floor
        rooms_ok = sorted([r for r in cand if r["aspect"] < 3.0], key=lambda r: -r["area_m2"]); chosen = rooms_ok[:1]
        while rooms_ok and len(chosen) < n_per_floor:
            rest = [r for r in rooms_ok if r not in chosen]
            if not rest: break
            chosen.append(max(rest, key=lambda r: (min((r["cx"] - c["cx"]) ** 2 + (r["cy"] - c["cy"]) ** 2 for c in chosen), r["area_m2"])))
        fl["rooms"] = chosen
        audit.append({"floor": fl["floor"], "storey": fl["storey"], "n_interior_components_ge8m2": len(cand), "n_non_corridor": len(rooms_ok),
                      "candidates": [(r["label"], r["area_m2"], r["aspect"], r["space"]) for r in cand], "chosen": [(r["label"], r["area_m2"], r["space"]) for r in fl["rooms"]]})
    return audit


def connectivity(floors, occ):
    rows = []
    for fl in floors:
        k = fl["slab_layer"] + 1; band = slice(k + 2, min(k + 7, occ.shape[2])); free = ~occ[:, :, band].any(axis=2); lab, n = ndimage.label(free)
        edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
        comp = {f"r{r['label']}": int(lab[r["i0"] + 3, r["j0"] + 3]) for r in fl["rooms"]}
        area = {rn: round(float((lab == ci).sum()) * DX * DX, 1) for rn, ci in comp.items()}
        rows.append({"floor": fl["floor"], "fire_room_component": comp, "component_area_m2": area, "connected_to_exterior": {rn: bool(ci in edge) for rn, ci in comp.items()},
                     "n_interior_components_ge2m2": int(sum(1 for i in range(1, n + 1) if i not in edge and (lab == i).sum() * DX * DX >= 2)),
                     "fire_rooms_mutually_connected": len(set(comp.values())) < len(comp)})
    return rows


def wall_thickness(f, pm, per_prod):
    th = []
    for prod, m in pm:
        if prod.is_a("IfcWall") or prod.is_a("IfcWallStandardCase"):
            e = np.sort(m.extents); th.append(float(e[0]))
    return {"n_walls": len(th), "min": round(min(th), 3) if th else None, "median": round(float(np.median(th)), 3) if th else None,
            "max": round(max(th), 3) if th else None, "n_thinner_than_pitch": int(sum(t < DX for t in th))}


def check_v2():
    """iterator-based re-generation of the v2 occupancy of the two submitted models."""
    for model in ("Duplex", "FZK-Haus"):
        f = ifcopenshell.open(str(BIM / "ifc" / f"{model}.ifc")); pm = iter_meshes(f)
        ref = {v: np.load(BIM / "probe" / f"{model}_occ_v2_{v}.npz") for v in ("open", "closed")}
        org = ref["open"]["org"]; shape = ref["open"]["occ"].shape; T0 = org + DX / 2
        global EXCLUDE_ALWAYS; EXCLUDE_ALWAYS = ("IfcSpace", "IfcOpeningElement")    # v2 rules: every other product (incl. the IfcSite terrain) is a solid
        allm = trimesh.util.concatenate([m for p, m in pm]); shift = -allm.bounds[0]      # v2 lattice origin = min bound of ALL products
        for _, m in pm: m.apply_translation(shift)
        variants, openings, per_prod, kept, unf = build_occ(f, pm, T0, shape)
        for v in ("open", "closed"):
            a = variants[v]; b = ref[v]["occ"].astype(bool)
            print(f"[check {model} {v}] iterator {a.sum():,} voxels vs v2 {b.sum():,}; agreement {(a == b).mean():.6f}; iterator-only {(a & ~b).sum():,}; v2-only {(b & ~a).sum():,}")
        print(f"   products with geometry: {len(pm)}; doors {sum(o['kind']=='door' for o in openings)}, windows {sum(o['kind']=='window' for o in openings)}")


def main():
    if A.check: return check_v2()
    audit = {}; conds = {"open": {}, "closed": {}}
    for model in A.models.split(","):
        f = ifcopenshell.open(str(BIM / "ifc" / f"{model}.ifc")); pm = iter_meshes(f)
        print(f"== {model}: {f.schema}, {len(pm)} products with geometry, {len(f.by_type('IfcBuildingStorey'))} storeys, {len(f.by_type('IfcSpace'))} spaces, {len(f.by_type('IfcDoor'))} doors, {len(f.by_type('IfcWindow'))} windows")
        solids = [m for p, m in pm if is_solid(p)]; allm = trimesh.util.concatenate(solids); shift = -allm.bounds[0]
        for _, m in pm: m.apply_translation(shift)
        allm = trimesh.util.concatenate([m for p, m in pm if is_solid(p)]); vg = allm.voxelized(pitch=DX)
        T0 = vg.transform[:3, 3].copy(); org = T0 - DX / 2; shape = vg.matrix.shape
        print(f"   lattice {shape} ({shape[0]*DX:.2f} x {shape[1]*DX:.2f} x {shape[2]*DX:.2f} m, {int(np.prod(shape)):,} cells), origin {np.round(org, 3)}")
        variants, openings, per_prod, kept, unfilled = build_occ(f, pm, T0, shape)
        ext = [o["name"] for o in openings if o["kind"] == "door" and o["exterior"]]; inte = [o["name"] for o in openings if o["kind"] == "door" and not o["exterior"]]
        print(f"   openings: {len(ext)+len(inte)} doors ({len(ext)} exterior, {len(inte)} interior), {sum(o['kind']=='window' for o in openings)} windows closed; doors without opening {len(unfilled)}; solids kept {dict(kept)}")
        floors = storey_floors(f, variants["closed"], org, shift); spaces = space_index(f, pm, shift)
        room_audit = detect_rooms(variants["closed"], org, floors, spaces, A.rooms_per_floor)
        for fl in floors: print(f"   floor {fl['floor']} ({fl['storey']}, slab top z={fl['z_slab_top']}, occupancy {fl['slab_occupancy']}) rooms:", [(r['label'], r['area_m2'], r['space']) for r in fl['rooms']])
        Aud = {"schema": f.schema, "grid": list(shape), "origin": [float(v) for v in org], "n_products_with_geometry": len(pm), "solids_kept": dict(kept), "exterior_doors": ext, "interior_doors": inte,
               "n_windows_closed": sum(o["kind"] == "window" for o in openings), "doors_without_opening": unfilled, "wall_thickness_m": wall_thickness(f, pm, per_prod),
               "storeys": [(s.Name, round(float(s.Elevation or 0) + shift[2], 2)) for s in f.by_type("IfcBuildingStorey")], "floors_used": [(fl["storey"], fl["z_slab_top"]) for fl in floors],
               "rooms": room_audit, "voxels": {v: int(o.sum()) for v, o in variants.items()}, "door_blockage": {}, "connectivity": {}}
        for var, occ in variants.items():
            Aud["door_blockage"][var] = door_blockage(f, per_prod, occ, shape); Aud["connectivity"][var] = connectivity(floors, occ)
            np.savez_compressed(BIM / "probe" / f"{model}_occ_v3_{var}.npz", occ=occ, org=org)
            for fl in floors:
                k = fl["slab_layer"] + 1
                for r in fl["rooms"]:
                    if occ[r["i0"]:r["i0"] + 6, r["j0"]:r["j0"] + 6, k:k + 7].any(): print("   WARNING burner footprint not free:", model, var, fl["floor"], r["label"])
            obst = obst_lines(occ, org); d = OUT / var / model; d.mkdir(parents=True, exist_ok=True)
            cg = (int(np.ceil(shape[0] / 3)), int(np.ceil(shape[1] / 3)))
            conds[var][model] = {"grid": list(shape), "dx": DX, "org": [float(v) for v in org], "n_obst": len(obst), "cgrid": list(cg), "tend": A.tend, "floors": floors, "cases": []}
            for fl in floors:
                for r in fl["rooms"]:
                    for h in HRRS:
                        chid = f"{SLUG.get(model, model.lower())}_f{fl['floor']}_r{r['label']}_h{int(h)}_{var}"
                        (d / f"{chid}.fds").write_text(deck(chid, occ, org, floors, fl["floor"], r, h, obst))
                        conds[var][model]["cases"].append({"chid": chid, "floor": fl["floor"], "room": r["label"], "room_area": r["area_m2"], "space": r["space"], "fire_x": r["cx"], "fire_y": r["cy"],
                                                           "z_slab_top": fl["z_slab_top"], "hrrpua": h, "peak_hrr_MW": round(h * BURN * BURN / 1000, 2), "variant": var})
            bl = [x["blocked"] for x in Aud["door_blockage"][var] if x["blocked"] is not None]
            print(f"   {var}: {len(obst):,} OBST lines, {len(conds[var][model]['cases'])} decks; doorway blockage mean {np.mean(bl):.2f}, fully blocked {sum(b >= 0.99 for b in bl)}/{len(bl)}, open(<0.35) {sum(b < 0.35 for b in bl)}/{len(bl)}")
            for row in Aud["connectivity"][var]: print(f"      floor {row['floor']}: comps {row['n_interior_components_ge2m2']}, fire-room comp area {row['component_area_m2']}, exterior {row['connected_to_exterior']}, mutually connected {row['fire_rooms_mutually_connected']}")
        audit[model] = Aud
    OUT.mkdir(parents=True, exist_ok=True)
    cf = OUT / "conditions_v3.json"
    if cf.exists():   # merge with previously generated models
        old = json.load(open(cf))
        for var in conds:
            for m, v in old.get(var, {}).items(): conds[var].setdefault(m, v)
    json.dump(conds, open(cf, "w"), indent=1)
    af = ROOT / "validation/geom_audit_v3.json"; old = json.load(open(af)) if af.exists() else {}; old.update(audit); json.dump(old, open(af, "w"), indent=1)
    print("saved", cf, "total decks", sum(len(v["cases"]) for var in conds.values() for v in var.values()))


if __name__ == "__main__":
    main()
