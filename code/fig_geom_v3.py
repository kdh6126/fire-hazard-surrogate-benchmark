# -*- coding: utf-8 -*-
"""Floor plans of the two additional IFC buildings (revision, reviewer R2-1): walking-height band (0.5-1.75 m above
each slab) of every floor that carries fire cases. Grey: solids of the doors-open variant; red: interior door leaves that
are added in the doors-closed variant; blue squares: burner footprints of the selected fire rooms (IfcSpace names).
Output: docs/JBE/revision/figs/fig_geom_v3.png"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
ROOT = Path(__file__).resolve().parent.parent; BIM = ROOT / "datasets/bim_fds"; DX = 0.25
C = json.load(open(BIM / "family_v3/conditions_v3.json"))["open"]
cmap = ListedColormap(["#ffffff", "#4d4d4d", "#d62728", "#1f77b4"])
def plan(m, fl):
    occ_c = np.load(BIM / "probe" / f"{m}_occ_v3_closed.npz")["occ"]; occ_o = np.load(BIM / "probe" / f"{m}_occ_v3_open.npz")["occ"]
    k = fl["slab_layer"] + 1; band = slice(k + 2, k + 7)
    wall = occ_o[:, :, band].any(axis=2); door = occ_c[:, :, band].any(axis=2) & ~wall
    img = np.zeros(wall.shape, int); img[wall] = 1; img[door] = 2
    for r in fl["rooms"]: img[r["i0"]:r["i0"] + 6, r["j0"]:r["j0"] + 6] = 3
    return img
def floors_with_cases(m):
    used = sorted({c["floor"] for c in C[m]["cases"]}); return [f for f in C[m]["floors"] if f["floor"] in used]
fig = plt.figure(figsize=(7.2, 5.6)); gs = GridSpec(4, 2, figure=fig, height_ratios=[0.62, 0.62, 1.0, 1.0], hspace=0.5, wspace=0.08)
panels = []
for fi, fl in enumerate(floors_with_cases("SmileyWest")): panels.append((fig.add_subplot(gs[fi // 2, fi % 2]), "SmileyWest", fl))
for fi, fl in enumerate(floors_with_cases("Institute")): panels.append((fig.add_subplot(gs[2 + fi // 2, fi % 2]), "Institute", fl))
letters = "abcdefgh"
for pi, (ax, m, fl) in enumerate(panels):
    img = plan(m, fl); org = C[m]["org"]
    ax.imshow(img.T, cmap=cmap, vmin=0, vmax=3, origin="lower", interpolation="nearest", extent=[0, img.shape[0] * DX, 0, img.shape[1] * DX])
    for ri, r in enumerate(fl["rooms"]):
        x, y = r["cx"] - org[0], r["cy"] - org[1]
        ax.text(x, y, str(ri + 1), fontsize=5.5, color="white", ha="center", va="center", fontweight="bold")
    key = "    ".join(f"{ri + 1}: {r['space']} ({r['area_m2']:.0f} m$^2$)" for ri, r in enumerate(fl["rooms"]))
    ax.text(0, -3.4, key, fontsize=5.0, color="#1f77b4", ha="left", va="center")
    name = "Smiley West" if m == "SmileyWest" else "Institute"
    ax.set_title(f"({letters[pi]}) {name}, {fl['storey']} (floor {fl['floor']}), head height {fl['z_head']:.2f} m", fontsize=7, loc="left", pad=2)
    ax.set_ylim(-4.6 if m == "Institute" else -5.2, img.shape[1] * DX)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.5)
    ax.plot([1, 11], [-1.3, -1.3], color="k", lw=1.2, solid_capstyle="butt", clip_on=False); ax.text(12, -1.3, "10 m", fontsize=5.5, ha="left", va="center")
fig.savefig(ROOT / "docs/JBE/revision/figs/fig_geom_v3.png", dpi=250, bbox_inches="tight"); print("saved fig_geom_v3.png")
