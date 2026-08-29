# -*- coding: utf-8 -*-
"""Regenerate BIM->FDS figure with ENGLISH labels from bim_case slices."""
import sys, numpy as np, os
sys.path.insert(0,"code")
from fds_slice import read_slice
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
D="datasets/bim_fds/fds_decks/"
OUT="docs/EACFM_Temp/figs/fig_bim.png"
T=read_slice(D+"bim_case_1_1.sf")   # TEMPERATURE
S=read_slice(D+"bim_case_1_2.sf")   # SOOT MASS FRACTION
V=read_slice(D+"bim_case_1_3.sf")   # SOOT VISIBILITY
def last(sl): 
    d=sl["data"][-1]; return np.squeeze(d)   # drop singleton slice axis
tmax=float(T["data"].max())
fig,ax=plt.subplots(1,3,figsize=(15,4.4))
# panel 1: temperature vertical slice
a=last(T); im=ax[0].imshow(a.T,origin="lower",cmap="inferno",aspect="auto",vmin=20,vmax=600)
ax[0].set_title(f"Temperature vertical slice (t={T['times'][-1]:.0f} s, max {tmax:.0f} °C)",fontsize=10,fontweight="bold")
plt.colorbar(im,ax=ax[0],label="°C",fraction=.046)
# panel 2: soot vertical slice
b=last(S); im=ax[1].imshow(b.T,origin="lower",cmap="Greys",aspect="auto")
ax[1].set_title("Soot mass fraction vertical slice (smoke spread)",fontsize=10,fontweight="bold")
plt.colorbar(im,ax=ax[1],label="soot Y",fraction=.046)
# panel 3: visibility plan
c=last(V); im=ax[2].imshow(c.T,origin="lower",cmap="viridis",aspect="auto",vmin=0,vmax=30)
ax[2].set_title("Visibility plan @1.8 m (room-by-room egress)",fontsize=10,fontweight="bold")
plt.colorbar(im,ax=ax[2],label="visibility (m)",fraction=.046)
for a_ in ax: a_.set_xticks([]); a_.set_yticks([])
fig.suptitle("BIM/IFC → FDS: sustained fire on a real public building (174,838 cells); smoke fills fire room & corridor vs clean rooms",
             fontsize=12.5,fontweight="bold")
fig.tight_layout(); fig.savefig(OUT,dpi=140)
print(f"saved {OUT}  (Tmax={tmax:.0f} C, frames={len(T['times'])}, tend={T['times'][-1]:.0f}s)")
