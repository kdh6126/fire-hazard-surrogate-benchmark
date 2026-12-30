# -*- coding: utf-8 -*-
"""Revised BIM family (v2): corrected IFC -> voxel conversion.
The original conversion voxelized EVERY IfcProduct with a representation, including the non-physical
IfcSpace (room volumes) and IfcOpeningElement (door/window voids). Their surface shells sealed every doorway
and the stair opening. v2 keeps only physical solids (walls, slabs, roof, beams, coverings, stairs/railings,
windows = closed glazing, furniture) and treats the door leaf explicitly:
  variant 'open'   : interior IfcDoor leaves removed (interior doorways open); exterior doors and windows stay closed
  variant 'closed' : IfcDoor leaves kept (doorways closed by the leaf)
Fire positions, floors, slice heights, mesh, HRRPUA and run time are IDENTICAL to the original family
(conditions.json), so the two variants and the original differ only in the obstruction set.
Outputs: datasets/bim_fds/family_v2/<variant>/<model>/<chid>.fds, family_v2/conditions_v2.json,
         datasets/bim_fds/probe/<model>_occ_v2_<variant>.npz, validation/geom_audit_v2.json
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
import ifcopenshell, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bim_geom_audit import product_meshes, vox_indices, CLASS, DX, BIM, ROOT, C
from bim_family_gen import deck, obst_lines
EXCLUDE_ALWAYS = ("IfcSpace", "IfcOpeningElement")
OUT = BIM / "family_v2"; SHAPE = None

def opening_box(idx):
    """filled plan footprint and z-range of an IfcOpeningElement voxel shell."""
    plan = np.zeros(SHAPE[:2], bool); plan[idx[:, 0], idx[:, 1]] = True; plan = ndimage.binary_fill_holes(plan)
    return plan, int(idx[:, 2].min()), int(idx[:, 2].max())

def set_box(occ, plan, z0, z1, value):
    ii, jj = np.where(plan)
    for k in range(z0, z1 + 1): occ[ii, jj, k] = value

def build_occ(model):
    global SHAPE
    f = ifcopenshell.open(str(BIM / "ifc" / f"{model}.ifc"))
    z = np.load(BIM / "probe" / f"{model}_occ.npz"); shape = z["occ"].shape; org = z["org"]; T0 = org + DX / 2; SHAPE = shape
    pm = product_meshes(f); allm = trimesh.util.concatenate([m for _, m in pm]); shift = -allm.bounds[0]
    for _, m in pm: m.apply_translation(shift)
    solid = np.zeros(shape, bool); other_types = {}; per_prod = {}
    for prod, m in pm:
        idx = vox_indices(m, T0, shape); per_prod[prod.id()] = idx
        if not len(idx): continue
        if prod.is_a() in EXCLUDE_ALWAYS or prod.is_a("IfcDoor") or prod.is_a("IfcWindow"): continue   # openings are set explicitly below
        solid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        if CLASS.get(prod.is_a(), "other") == "other": other_types[prod.is_a()] = other_types.get(prod.is_a(), 0) + len(idx)
    # explicit opening states from IfcRelFillsElement (opening void -> filling door / window)
    fills = [(r.RelatingOpeningElement, r.RelatedBuildingElement) for r in f.by_type("IfcRelFillsElement")]
    openings = []
    for op, el in fills:
        idx = per_prod.get(op.id(), np.zeros((0, 3), int))
        if not len(idx) or not (el.is_a("IfcDoor") or el.is_a("IfcWindow")): continue
        plan, z0, z1 = opening_box(idx); openings.append({"kind": "door" if el.is_a("IfcDoor") else "window", "name": (el.Name or "")[:30], "plan": plan, "z0": z0, "z1": z1, "id": el.id()})
    all_closed = solid.copy()
    for o in openings: set_box(all_closed, o["plan"], o["z0"], o["z1"], True)
    # exterior door = with every opening closed, the ring around its footprint touches both an outdoor (edge) component and an indoor one
    for o in openings:
        if o["kind"] != "door": o["exterior"] = None; continue
        band = slice(o["z0"] + 2, o["z0"] + 7); free = ~all_closed[:, :, band].any(axis=2); lab, n = ndimage.label(free)
        edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
        ring = ndimage.binary_dilation(o["plan"], iterations=2) & ~o["plan"]; touching = set(np.unique(lab[ring])) - {0}
        o["exterior"] = bool(touching & edge) and bool(touching - edge)
    variants = {}
    for var in ("open", "closed"):
        occ = solid.copy()
        for o in openings:
            closed = (o["kind"] == "window") or o["exterior"] or var == "closed"
            set_box(occ, o["plan"], o["z0"], o["z1"], bool(closed))
        variants[var] = occ
    exterior_names = [o["name"] for o in openings if o["kind"] == "door" and o["exterior"]]
    interior_names = [o["name"] for o in openings if o["kind"] == "door" and not o["exterior"]]
    return f, pm, per_prod, shape, org, variants, other_types, exterior_names, interior_names, openings

def door_blockage(f, per_prod, occ, shape):
    fills = {r.RelatedBuildingElement.id(): r.RelatingOpeningElement for r in f.by_type("IfcRelFillsElement")}
    out = []
    for d in f.by_type("IfcDoor"):
        op = fills.get(d.id())
        if op is None or not len(per_prod.get(op.id(), [])): out.append({"name": (d.Name or "")[:30], "blocked": None}); continue
        oidx = per_prod[op.id()]; z0 = oidx[:, 2].min(); band = oidx[(oidx[:, 2] >= z0 + 2) & (oidx[:, 2] <= z0 + 6)]
        plan = np.zeros(shape[:2], bool); plan[band[:, 0], band[:, 1]] = True; plan = ndimage.binary_fill_holes(plan)
        ii, jj = np.where(plan); kk = np.arange(z0 + 2, z0 + 7); I, K = np.meshgrid(ii, kk, indexing="ij"); J, _ = np.meshgrid(jj, kk, indexing="ij")
        out.append({"name": (d.Name or "")[:30], "blocked": round(float(occ[I.ravel(), J.ravel(), K.ravel()].mean()), 3)})
    return out

def connectivity(model, occ):
    rows = []
    for fl in C[model]["floors"]:
        k = fl["slab_layer"] + 1; band = slice(k + 2, k + 7); free = ~occ[:, :, band].any(axis=2); lab, n = ndimage.label(free)
        edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
        comp = {f"r{r['label']}": int(lab[r["i0"] + 3, r["j0"] + 3]) for r in fl["rooms"]}
        area = {rn: round(float((lab == ci).sum()) * DX * DX, 1) for rn, ci in comp.items()}
        ext = {rn: bool(ci in edge) for rn, ci in comp.items()}
        rows.append({"floor": fl["floor"], "fire_room_component": comp, "component_area_m2": area, "connected_to_exterior": ext,
                     "n_interior_components_ge2m2": int(sum(1 for i in range(1, n + 1) if i not in edge and (lab == i).sum() * DX * DX >= 2)),
                     "fire_rooms_mutually_connected": len(set(comp.values())) < len(comp)})
    return rows

def main():
    audit = {}; conds = {}
    for model in ("Duplex", "FZK-Haus"):
        f, pm, per_prod, shape, org, variants, other_types, ext_names, int_names, openings = build_occ(model)
        occ_ref = np.load(BIM / "probe" / f"{model}_occ.npz")["occ"].astype(bool); solid = variants["open"]; door = variants["closed"] & ~variants["open"]
        print(f"   openings: {sum(o['kind']=='door' for o in openings)} doors ({len(ext_names)} exterior: {ext_names}; {len(int_names)} interior: {int_names}), {sum(o['kind']=='window' for o in openings)} windows (closed)")
        A = {"grid": list(shape), "other_types_kept": other_types, "exterior_doors": ext_names, "interior_doors": int_names, "n_windows_closed": sum(o["kind"] == "window" for o in openings), "dropped_cases": [], "voxels": {"original": int(occ_ref.sum()), "open": int(solid.sum()), "closed": int((solid | door).sum()), "door_leaf": int(door.sum()),
             "removed_space_opening_shells": int((occ_ref & ~(solid | door)).sum())}}
        print(f"== {model} voxels: original {A['voxels']['original']:,} -> open {A['voxels']['open']:,} / closed {A['voxels']['closed']:,}; shells removed {A['voxels']['removed_space_opening_shells']:,}; other types {other_types}")
        A["door_blockage"] = {"original": door_blockage(f, per_prod, occ_ref, shape)}
        A["connectivity"] = {"original": connectivity(model, occ_ref)}
        for var, occ in variants.items():
            A["door_blockage"][var] = door_blockage(f, per_prod, occ, shape); A["connectivity"][var] = connectivity(model, occ)
            np.savez_compressed(BIM / "probe" / f"{model}_occ_v2_{var}.npz", occ=occ, org=org)
            # fire footprints must be free
            for fl in C[model]["floors"]:
                k = fl["slab_layer"] + 1
                for r in fl["rooms"]:
                    if occ[r["i0"]:r["i0"] + 6, r["j0"]:r["j0"] + 6, k:k + 7].any(): print("   WARNING burner footprint not free:", model, var, fl["floor"], r["label"])
            obst = obst_lines(occ, org); d = OUT / var / model; d.mkdir(parents=True, exist_ok=True)
            conds.setdefault(var, {})[model] = {"grid": list(shape), "dx": DX, "org": [float(v) for v in org], "n_obst": len(obst), "floors": C[model]["floors"], "cases": []}
            for case in C[model]["cases"]:
                if model == "Duplex" and case["floor"] == 2:   # top 'floor' of the Duplex is the roof terrace: the original 'room' was bounded only by an IfcSpace shell
                    if var == "open": A["dropped_cases"].append(case["chid"])
                    continue
                fl = C[model]["floors"][case["floor"]]; room = next(r for r in fl["rooms"] if r["label"] == case["room"])
                chid = f"{case['chid']}_{var}"
                (d / f"{chid}.fds").write_text(deck(chid, occ, org, C[model]["floors"], case["floor"], room, case["hrrpua"], obst))
                conds[var][model]["cases"].append({**case, "chid": chid, "chid_original": case["chid"], "variant": var})
            print(f"   {var}: {len(obst):,} OBST lines, {len(conds[var][model]['cases'])} decks")
        for var in ("original", "open", "closed"):
            bl = [x["blocked"] for x in A["door_blockage"][var] if x["blocked"] is not None]
            print(f"   doorway blockage [{var}]: mean {np.mean(bl):.2f}, fully blocked {sum(b >= 0.99 for b in bl)}/{len(bl)}, open(<0.35) {sum(b < 0.35 for b in bl)}/{len(bl)}")
            for row in A["connectivity"][var]: print(f"      floor {row['floor']}: comps {row['n_interior_components_ge2m2']}, fire-room comp area {row['component_area_m2']}, exterior {row['connected_to_exterior']}")
        audit[model] = A
    json.dump(conds, open(OUT / "conditions_v2.json", "w"), indent=1)
    json.dump(audit, open(ROOT / "validation/geom_audit_v2.json", "w"), indent=1)
    print("saved", OUT / "conditions_v2.json")

if __name__ == "__main__":
    main()
