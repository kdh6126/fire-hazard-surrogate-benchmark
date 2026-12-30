# -*- coding: utf-8 -*-
"""Geometry / connectivity audit of the IFC -> voxel -> FDS conversion (revision, reviewer R2-2 / R3-M3).
1. Re-voxelizes every IfcProduct separately on the SAME lattice as the original combined voxelization
   (trimesh rounds vertices to integer multiples of the pitch, so per-product grids are exactly alignable)
   and verifies that the union reproduces datasets/bim_fds/probe/<model>_occ.npz.
2. Attributes every occupied voxel to an element class (wall, slab, door, window, stair, furniture, other).
3. Door audit: for every IfcDoor, the opening it fills (IfcRelFillsElement -> IfcOpeningElement) is voxelized and
   the blocked fraction of the opening at walking height is reported for the as-built voxelization (door leaf
   present) and for the 'doors removed' variant.
4. Windows / stair openings / wall thickness statistics.
5. Free-space connectivity per floor (walking-height band) for both variants, and whether each fire room is
   connected to any other interior space.
6. Writes the 'doors open' occupancy (all products except IfcDoor) and the audit JSON + figure.
Outputs: validation/geom_audit.json, docs/JBE/revision/figs/fig_geom_audit.png, datasets/bim_fds/probe/<model>_occ_open.npz
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
import ifcopenshell, ifcopenshell.geom, trimesh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"; DX = 0.25
FIGD = ROOT / "docs/JBE/revision/figs"; FIGD.mkdir(parents=True, exist_ok=True)
C = json.load(open(BIM / "family/conditions.json"))
CLASS = {"IfcWall": "wall", "IfcWallStandardCase": "wall", "IfcSlab": "slab", "IfcDoor": "door", "IfcWindow": "window",
         "IfcStair": "stair", "IfcStairFlight": "stair", "IfcRailing": "stair", "IfcFurnishingElement": "furniture",
         "IfcRoof": "roof", "IfcBeam": "beam", "IfcColumn": "column", "IfcCovering": "covering", "IfcOpeningElement": "opening"}

def product_meshes(f):
    s = ifcopenshell.geom.settings(); s.set(s.USE_WORLD_COORDS, True); out = []
    for prod in f.by_type("IfcProduct"):
        if not prod.Representation: continue
        try:
            sh = ifcopenshell.geom.create_shape(s, prod); g = sh.geometry
            v = np.array(g.verts).reshape(-1, 3); fc = np.array(g.faces).reshape(-1, 3)
            if len(v) and len(fc): out.append((prod, trimesh.Trimesh(vertices=v, faces=fc, process=False)))
        except Exception: pass
    return out

def vox_indices(mesh, T0, shape):
    """voxel indices of a (translated) mesh on the global lattice whose voxel-0 centre is T0; returns int array (n,3)."""
    if mesh.is_empty: return np.zeros((0, 3), int)
    vg = mesh.voxelized(pitch=DX)
    centres = vg.points                      # centres, multiples of DX in the translated frame
    idx = np.rint((centres - T0) / DX).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    return idx[ok]

def main():
    audit = {}
    fig, axes = plt.subplots(2, 3, figsize=(16, 10)); axes = axes.ravel(); ai = 0
    for model in ("Duplex", "FZK-Haus"):
        f = ifcopenshell.open(str(BIM / "ifc" / f"{model}.ifc"))
        z = np.load(BIM / "probe" / f"{model}_occ.npz"); occ_ref = z["occ"].astype(bool); org = z["org"]; shape = occ_ref.shape
        T0 = org + DX / 2                                  # centre of voxel (0,0,0)
        pm = product_meshes(f); allm = trimesh.util.concatenate([m for _, m in pm]); shift = -allm.bounds[0]
        for _, m in pm: m.apply_translation(shift)
        # 1-2. per-class attribution on the common lattice
        cls_mask = {}; occ_all = np.zeros(shape, bool); per_prod = {}
        for prod, m in pm:
            if prod.is_a("IfcOpeningElement") or prod.is_a("IfcSpace"): continue   # not solids in the original conversion? (they have Representation) -> check below
            idx = vox_indices(m, T0, shape); per_prod[prod.id()] = idx
            c = CLASS.get(prod.is_a(), "other"); cm = cls_mask.setdefault(c, np.zeros(shape, bool))
            if len(idx): cm[idx[:, 0], idx[:, 1], idx[:, 2]] = True; occ_all[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        # the ORIGINAL conversion voxelized every IfcProduct with a representation, including IfcOpeningElement and IfcSpace
        occ_incl = occ_all.copy(); sp_mask = np.zeros(shape, bool); op_mask = np.zeros(shape, bool)
        for prod, m in pm:
            if prod.is_a("IfcOpeningElement") or prod.is_a("IfcSpace"):
                idx = vox_indices(m, T0, shape); per_prod[prod.id()] = idx
                if len(idx):
                    occ_incl[idx[:, 0], idx[:, 1], idx[:, 2]] = True
                    (sp_mask if prod.is_a("IfcSpace") else op_mask)[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        agree_solid = float((occ_all == occ_ref).mean()); agree_incl = float((occ_incl == occ_ref).mean())
        in_ref_only = int((occ_ref & ~occ_all).sum()); in_all_only = int((occ_all & ~occ_ref).sum())
        A = {"grid": list(shape), "n_products_with_geometry": len(pm),
             "reproduction": {"voxel_agreement_solids_only": round(agree_solid, 5), "voxel_agreement_incl_spaces_openings": round(agree_incl, 5),
                              "ref_only_voxels": in_ref_only, "solids_only_voxels_not_in_ref": in_all_only,
                              "n_IfcSpace_voxels": int(sp_mask.sum()), "n_IfcOpeningElement_voxels": int(op_mask.sum()),
                              "space_voxels_in_ref": int((sp_mask & occ_ref).sum()), "opening_voxels_in_ref": int((op_mask & occ_ref).sum())},
             "class_voxels": {k: int(v.sum()) for k, v in cls_mask.items()}, "total_ref_voxels": int(occ_ref.sum())}
        print(f"== {model}: agreement solids-only {agree_solid:.4f}, incl. spaces/openings {agree_incl:.4f}; ref-only {in_ref_only}, extra {in_all_only}; "
              f"IfcSpace voxels in ref {A['reproduction']['space_voxels_in_ref']}/{int(sp_mask.sum())}, opening voxels in ref {A['reproduction']['opening_voxels_in_ref']}/{int(op_mask.sum())}")
        print("   class voxels:", A["class_voxels"])
        # doors-open variant: start from the reference voxelization and delete door-leaf voxels (so everything else stays identical)
        door_mask = cls_mask.get("door", np.zeros(shape, bool))
        occ_open = occ_ref & ~door_mask
        # 3. door audit via the filled opening
        fills = {r.RelatedBuildingElement.id(): r.RelatingOpeningElement for r in f.by_type("IfcRelFillsElement")}
        doors = []
        for prod, m in pm:
            if not prod.is_a("IfcDoor"): continue
            op = fills.get(prod.id()); didx = per_prod.get(prod.id(), np.zeros((0, 3), int))
            rec = {"name": (prod.Name or "")[:40], "door_voxels": int(len(didx))}
            if op is not None and op.id() in per_prod and len(per_prod[op.id()]):
                oidx = per_prod[op.id()]; zs = oidx[:, 2]; z0 = zs.min()
                band = oidx[(zs >= z0 + 2) & (zs <= z0 + 6)]      # 0.5-1.75 m above sill
                # opening INTERIOR: the opening solid is voxelized as a surface shell; take its plan footprint and fill
                if len(band):
                    plan = np.zeros(shape[:2], bool); plan[band[:, 0], band[:, 1]] = True; plan = ndimage.binary_fill_holes(plan)
                    ii, jj = np.where(plan); kk = np.arange(z0 + 2, z0 + 7)
                    I, K = np.meshgrid(ii, kk, indexing="ij"); J, _ = np.meshgrid(jj, kk, indexing="ij")
                    sel = (I.ravel(), J.ravel(), K.ravel())
                    rec.update({"opening_cells_band": int(len(sel[0])), "blocked_asbuilt": round(float(occ_ref[sel].mean()), 3),
                                "blocked_doors_removed": round(float(occ_open[sel].mean()), 3),
                                "opening_size_m": [round(float((oidx[:, a].max() - oidx[:, a].min() + 1) * DX), 2) for a in range(3)]})
            doors.append(rec)
        A["doors"] = doors
        for d in doors: print("   door", d)
        # 4. windows (closed by glazing?), stair openings in slabs, wall thickness
        win = cls_mask.get("window", np.zeros(shape, bool)); A["window_voxels"] = int(win.sum())
        voids = [(r.RelatingBuildingElement, r.RelatedOpeningElement) for r in f.by_type("IfcRelVoidsElement") if r.RelatingBuildingElement.is_a("IfcSlab")]
        slab_openings = []
        for slab, op in voids:
            oidx = per_prod.get(op.id(), np.zeros((0, 3), int))
            if not len(oidx): continue
            plan = np.zeros(shape[:2], bool); plan[oidx[:, 0], oidx[:, 1]] = True; plan = ndimage.binary_fill_holes(plan)
            ii, jj = np.where(plan); kz = int(np.rint(np.median(oidx[:, 2])))
            free_frac = float((~occ_ref[ii, jj, kz]).mean())
            slab_openings.append({"slab": (slab.Name or "")[:30], "plan_cells": int(plan.sum()), "area_m2": round(float(plan.sum() * DX * DX), 1), "free_fraction_at_slab_level": round(free_frac, 3)})
        A["slab_openings"] = slab_openings
        th = []
        for w in f.by_type("IfcWall") + f.by_type("IfcWallStandardCase"):
            for a in getattr(w, "HasAssociations", []) or []:
                if a.is_a("IfcRelAssociatesMaterial"):
                    mat = a.RelatingMaterial
                    if mat.is_a("IfcMaterialLayerSetUsage"): th.append(sum(l.LayerThickness for l in mat.ForLayerSet.MaterialLayers))
                    elif mat.is_a("IfcMaterialLayerSet"): th.append(sum(l.LayerThickness for l in mat.MaterialLayers))
        if th: A["wall_thickness_m"] = {"n": len(th), "min": round(min(th), 3), "median": round(float(np.median(th)), 3), "max": round(max(th), 3), "n_below_pitch": int(sum(t < DX for t in th))}
        print("   slab openings:", slab_openings, "\n   wall thickness:", A.get("wall_thickness_m"))
        # 5. connectivity per floor, walking band 0.5-1.75 m above slab top
        conn = []
        for fl in C[model]["floors"]:
            k = fl["slab_layer"] + 1; band = slice(k + 2, k + 7); row = {"floor": fl["floor"]}
            for tag, o in (("asbuilt", occ_ref), ("doors_open", occ_open)):
                free = ~o[:, :, band].any(axis=2); lab, n = ndimage.label(free)
                edge = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
                sizes = {i: int((lab == i).sum()) for i in range(1, n + 1) if i not in edge and (lab == i).sum() * DX * DX >= 2}
                rooms = {f"r{r['label']}": int(lab[r["i0"] + 3, r["j0"] + 3]) for r in fl["rooms"]}
                largest = max(sizes.values()) * DX * DX if sizes else 0
                row[tag] = {"n_interior_components_ge2m2": len(sizes), "largest_m2": round(largest, 1),
                            "fire_room_component": rooms, "fire_rooms_sharing_component": len(set(rooms.values())) < len(rooms),
                            "fire_room_component_area_m2": {rn: round(sizes.get(ci, 0) * DX * DX, 1) for rn, ci in rooms.items()}}
                if tag == "doors_open" or ai < 6:
                    pass
            conn.append(row); print(f"   floor {fl['floor']}: asbuilt comps {row['asbuilt']['n_interior_components_ge2m2']} largest {row['asbuilt']['largest_m2']} m2 | doors_open comps {row['doors_open']['n_interior_components_ge2m2']} largest {row['doors_open']['largest_m2']} m2; fire-room comp areas {row['doors_open']['fire_room_component_area_m2']}")
        A["connectivity"] = conn
        np.savez_compressed(BIM / "probe" / f"{model}_occ_open.npz", occ=occ_open, org=org)
        A["doors_open_voxels_removed"] = int((occ_ref & ~occ_open).sum())
        audit[model] = A
        # figure: per floor, walking-band plan of walls (as-built), door-leaf voxels in red, window voxels in blue, fire rooms
        for fl in C[model]["floors"]:
            if ai >= 6: break
            ax = axes[ai]; ai += 1; k = fl["slab_layer"] + 1; band = slice(k + 2, k + 7)
            wall = occ_open[:, :, band].any(axis=2); dl = door_mask[:, :, band].any(axis=2); wn = win[:, :, band].any(axis=2)
            img = np.ones(shape[:2] + (3,)); img[wall] = (0.45, 0.45, 0.45); img[wn] = (0.3, 0.5, 0.9); img[dl] = (0.85, 0.15, 0.15)
            ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", interpolation="nearest")
            for r in fl["rooms"]:
                ax.add_patch(plt.Rectangle((r["i0"] - 0.5, r["j0"] - 0.5), 6, 6, fill=False, ec="orange", lw=1.5))
                ax.text(r["i0"] + 3, r["j0"] + 6.5, f"r{r['label']}", color="orange", fontsize=8, ha="center")
            ax.set_title(f"{model}, floor {fl['floor']} (band 0.5-1.75 m above slab)", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for j in range(ai, 6): axes[j].axis("off")
    fig.suptitle("")
    fig.tight_layout(); fig.savefig(FIGD / "fig_geom_audit.png", dpi=200)
    json.dump(audit, open(ROOT / "validation/geom_audit.json", "w"), indent=1)
    print("saved", ROOT / "validation/geom_audit.json")

if __name__ == "__main__":
    main()
