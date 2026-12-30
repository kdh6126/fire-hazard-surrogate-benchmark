# -*- coding: utf-8 -*-
"""Figure: IFC -> voxel conversion audit. For every floor of both buildings, the walking-height plan
(0.5-1.75 m above the slab) of (top) the as-submitted voxelization, in which the shells of the non-physical
IfcSpace / IfcOpeningElement products sealed every doorway, and (bottom) the corrected v2 'open' geometry
(solids only; interior door leaves removed, envelope doors and windows closed). Door openings red,
window glazing blue, burner footprints orange. Output: docs/JBE/revision/figs/fig_geom_audit.png"""
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"; DX = 0.25
C = json.load(open(BIM / "family/conditions.json")); AUD = json.load(open(ROOT / "validation/geom_audit_v2.json"))
floors = [(m, fl) for m in ("Duplex", "FZK-Haus") for fl in C[m]["floors"]]
fig, axes = plt.subplots(2, len(floors), figsize=(3.1 * len(floors), 7.6), gridspec_kw={"width_ratios": [C[m]["grid"][0] / C[m]["grid"][1] * 1.4 + 0.6 for m, _ in floors]})
for j, (model, fl) in enumerate(floors):
    occ0 = np.load(BIM / "probe" / f"{model}_occ.npz")["occ"].astype(bool); occ1 = np.load(BIM / "probe" / f"{model}_occ_v2_open.npz")["occ"].astype(bool)
    occ_c = np.load(BIM / "probe" / f"{model}_occ_v2_closed.npz")["occ"].astype(bool)
    k = fl["slab_layer"] + 1; band = slice(k + 2, k + 7)
    for i, occ in enumerate((occ0, occ1)):
        ax = axes[i, j]; wall = occ[:, :, band].any(axis=2)
        img = np.ones(wall.shape + (3,)); img[wall] = (0.42, 0.42, 0.42)
        if i == 1:
            leaf = (occ_c & ~occ1)[:, :, band].any(axis=2)             # removed interior door leaves = open doorways
            img[leaf] = (0.90, 0.20, 0.20)
        else:
            shells = (occ0 & ~occ_c)[:, :, band].any(axis=2)             # IfcSpace / opening shells that are not solids
            img[shells & ~((occ_c)[:, :, band].any(axis=2))] = (0.55, 0.35, 0.75)
        ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", interpolation="nearest")
        roof = (model == "Duplex" and fl["floor"] == 2)
        for r in fl["rooms"]:
            ax.add_patch(plt.Rectangle((r["i0"] - 0.5, r["j0"] - 0.5), 6, 6, fill=False, ec="#e58e00" if not roof else "#999999", lw=1.4, ls="-" if not roof else "--"))
        if roof and i == 1: ax.text(wall.shape[0] / 2, wall.shape[1] * 0.08, "roof terrace:\ncases dropped in v2", ha="center", fontsize=8, color="#555555")
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(f"{model}, floor {fl['floor']}", fontsize=10)
axes[0, 0].set_ylabel("as submitted\n(space/opening shells seal doorways)", fontsize=9); axes[1, 0].set_ylabel("corrected v2, doors open\n(solids only; leaves removed)", fontsize=9)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=(0.42, 0.42, 0.42), label="solid (wall, slab, glazing, furniture)"), Patch(color=(0.55, 0.35, 0.75), label="non-physical shell (IfcSpace / IfcOpeningElement)"),
                    Patch(color=(0.90, 0.20, 0.20), label="interior doorway opened (door leaf removed)"), Patch(fc="none", ec="#e58e00", label="burner footprint of a fire case")],
           loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(ROOT / "docs/JBE/revision/figs/fig_geom_audit.png", dpi=250); print("saved fig_geom_audit.png")
