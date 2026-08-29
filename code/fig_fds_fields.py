# -*- coding: utf-8 -*-
"""Real corpus FDS tunnel fields (sound-barrier tunnel): ventilation shapes smoke."""
import sys,numpy as np; sys.path.insert(0,"code")
from fds_slice import read_slice
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
D="datasets/tunnel_soundbarrier_fds/fds_decks/"
OUT="docs/EACFM_Temp/figs/fig_fds_fields.png"
CASES=[("sgi_soundtunnel_w00","no ventilation (0 m/s)"),
       ("sgi_soundtunnel_w25","2.5 m/s"),
       ("sgi_soundtunnel_w50","5.0 m/s")]
L=140.0; H=8.0
fig,axes=plt.subplots(2,3,figsize=(15,4.8))
for j,(cid,cond) in enumerate(CASES):
    T=read_slice(D+f"{cid}_1_1.sf"); S=read_slice(D+f"{cid}_1_2.sf")
    a=np.squeeze(T["data"][-1]); b=np.squeeze(S["data"][-1])  # (x,z)
    ext=[0,L,0,H]
    im0=axes[0,j].imshow(a.T,origin="lower",cmap="inferno",aspect="auto",extent=ext,vmin=20,vmax=600)
    axes[0,j].set_title(f"{cond}",fontsize=11,fontweight="bold")
    im1=axes[1,j].imshow(b.T,origin="lower",cmap="Greys",aspect="auto",extent=ext,vmin=0,vmax=max(b.max()*0.9,1e-6))
    for a_ in (axes[0,j],axes[1,j]):
        a_.set_xlabel("tunnel length x (m)",fontsize=8); a_.set_ylabel("z (m)",fontsize=8); a_.tick_params(labelsize=7)
    plt.colorbar(im0,ax=axes[0,j],label="T (°C)",fraction=.035,pad=.01)
    plt.colorbar(im1,ax=axes[1,j],label="soot Y",fraction=.035,pad=.01)
axes[0,0].text(-0.30,0.5,"Temperature",transform=axes[0,0].transAxes,rotation=90,va="center",fontsize=12,fontweight="bold")
axes[1,0].text(-0.30,0.5,"Soot / smoke",transform=axes[1,0].transAxes,rotation=90,va="center",fontsize=12,fontweight="bold")
fig.suptitle("Corpus FDS tunnel fields (longitudinal section, t=180 s): the ventilation condition controls smoke back-layering and ceiling temperature",
             fontsize=12,fontweight="bold")
fig.tight_layout(); fig.savefig(OUT,dpi=140); print("saved",OUT)
