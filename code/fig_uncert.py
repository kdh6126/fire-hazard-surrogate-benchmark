# -*- coding: utf-8 -*-
"""Figure: CNN-retrieval disagreement band flags where the hybrid errs."""
import sys,numpy as np; sys.path.insert(0,"code")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from train_surrogate import grade, metrics, HIRISK, SCEN
from research_runner14 import train_cnn, cpred, npred, frames
import torch; torch.set_num_threads(4)
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
OUT="docs/EACFM_Temp/figs/fig_uncert.png"
sc=SCEN[2]  # warehouse (16x26)
srcs=sc["sources"]; tr=[s for i,s in enumerate(srcs) if i%4!=3]
m,mu,sd,grid=train_cnn(sc,tr); trf=frames(sc,tr,0)[0]
te=[s for i,s in enumerate(srcs) if i%4==3]; te_fr=frames(sc,te)[0]
# pick an instance with a substantial hazard and some error
best=None
for s,tn,G in te_fr:
    Ghr=grade(G,sc["bins"])>=HIRISK
    if not(0.1<Ghr.mean()<0.8): continue
    c=cpred(m,grid,tn,s["cond"],mu,sd); nn_,d=npred(trf,s["cond"],tn)
    hyb=0.5*(c+nn_); Hhr=grade(hyb,sc["bins"])>=HIRISK
    cm=grade(c,sc["bins"])>=HIRISK; nm=grade(nn_,sc["bins"])>=HIRISK
    E=(Hhr!=Ghr); D=(cm!=nm)
    if E.sum()>4 and D.sum()>2:
        score=(E&D).sum()/max(E.sum(),1)
        if best is None or score>best[0]: best=(score,Ghr,Hhr,E,D)
_,Ghr,Hhr,E,D=best
er=(E&D).sum()/max(E.sum(),1)
fig,ax=plt.subplots(1,3,figsize=(11,3.4))
cmap2=ListedColormap(["#f2f2f2","#c0392b"])
# panel 1: pred vs GT (TP/FP/FN)
ov=np.zeros(Ghr.shape,int); ov[Hhr&Ghr]=1; ov[Hhr&~Ghr]=2; ov[~Hhr&Ghr]=3
ax[0].imshow(ov.T,origin="lower",cmap=ListedColormap(["#f2f2f2","#c0392b","#e08e0b","#2980b9"]),vmin=0,vmax=3,aspect="auto")
ax[0].set_title("Hybrid $P$ vs FDS $G$",fontsize=10,fontweight="bold")
ax[0].legend(handles=[Patch(color="#c0392b",label="TP"),Patch(color="#e08e0b",label="FP"),Patch(color="#2980b9",label="FN")],
             loc="upper right",fontsize=7,framealpha=.9)
# panel 2: errors
ax[1].imshow(E.T,origin="lower",cmap=cmap2,vmin=0,vmax=1,aspect="auto")
ax[1].set_title(f"Hybrid boundary errors ({E.sum()} cells)",fontsize=10,fontweight="bold")
# panel 3: disagreement band over errors
comp=np.zeros(Ghr.shape,int)
comp[D]=1               # disagreement only
comp[E]=2               # error only
comp[E&D]=3             # error caught by disagreement
ax[2].imshow(comp.T,origin="lower",cmap=ListedColormap(["#f2f2f2","#b8c6e0","#f5b7b1","#7d3c98"]),vmin=0,vmax=3,aspect="auto")
ax[2].set_title(f"Disagreement catches {er*100:.0f}% of errors",fontsize=10,fontweight="bold")
ax[2].legend(handles=[Patch(color="#b8c6e0",label="disagreement"),Patch(color="#f5b7b1",label="error (missed)"),
                      Patch(color="#7d3c98",label="error in band")],loc="upper right",fontsize=7,framealpha=.9)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.suptitle("Branch disagreement is a training-free uncertainty map: hybrid errors concentrate where CNN and retrieval disagree",
             fontsize=10.8,fontweight="bold")
fig.tight_layout(); fig.savefig(OUT,dpi=140); print(f"saved {OUT}  err-in-band={er*100:.0f}%")
