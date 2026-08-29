# -*- coding: utf-8 -*-
"""Qualitative: real hybrid (CNN+retrieval) hazard-map prediction vs FDS GT, TP/FP/FN + IoU."""
import sys,numpy as np; sys.path.insert(0,"code")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from train_surrogate import grade, metrics, HIRISK, SCEN
from research_runner8 import train_cnn, cpred, npred, frames
import torch; torch.set_num_threads(4)
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
OUT="docs/EACFM_Temp/figs/fig_qualitative.png"
PICK=[(1,"Tunnel fire"),(2,"Warehouse fire")]   # SCEN index, label
fig,axes=plt.subplots(len(PICK),3,figsize=(11,3.0*len(PICK)))
if len(PICK)==1: axes=axes[None,:]
tpcmap=ListedColormap(["#f2f2f2","#c0392b","#e08e0b","#2980b9"])  # none,TP,FP,FN
for r,(si,lab) in enumerate(PICK):
    sc=SCEN[si]; srcs=sc["sources"]
    tr=[s for i,s in enumerate(srcs) if i%3!=2]; 
    m,mu,sd,grid=train_cnn(sc,tr); trf=frames(sc,tr,0)[0]
    te=frames(sc,srcs,1)[0]  # odd frames (time-interp held-out)
    # pick a frame with a substantial hazard region
    best=None
    for s,tn,G in te:
        Ghr=grade(G,sc["bins"])>=HIRISK
        if best is None or Ghr.sum()>best[0]: 
            if 0.1<Ghr.mean()<0.8: best=(Ghr.sum(),s,tn,G)
    _,s,tn,G=best if best else (0,)+te[len(te)//2]
    Ghr=grade(G,sc["bins"])>=HIRISK
    c=cpred(m,grid,tn,s["cond"],mu,sd); nn_=npred(trf,s["cond"],tn); hyb=0.5*(c+nn_)
    Phr=grade(hyb,sc["bins"])>=HIRISK
    TP=int((Phr&Ghr).sum()); FP=int((Phr&~Ghr).sum()); FN=int((~Phr&Ghr).sum())
    iou=TP/(TP+FP+FN) if TP+FP+FN else 1.0; prec=TP/(TP+FP) if TP+FP else 1.0
    ov=np.zeros(Ghr.shape,int); ov[Phr&Ghr]=1; ov[Phr&~Ghr]=2; ov[~Phr&Ghr]=3
    for c_,(img,ttl,cmap,vm) in enumerate([
        (Ghr.astype(int),"FDS ground truth $G$","Reds",1),
        (Phr.astype(int),"Hybrid prediction $P$","Blues",1),
        (ov,f"overlap: IoU={iou:.2f}, Prec={prec:.2f}",tpcmap,3)]):
        ax=axes[r,c_]; ax.imshow(img.T,origin="lower",cmap=cmap,vmin=0,vmax=vm,aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        if c_==0: ax.set_ylabel(lab,fontsize=11,fontweight="bold")
        ax.set_title(ttl,fontsize=10,fontweight="bold")
    print(f"{lab}: IoU {iou:.3f} Prec {prec:.3f} TP{TP} FP{FP} FN{FN}")
# legend
from matplotlib.patches import Patch
axes[0,2].legend(handles=[Patch(color="#c0392b",label="TP"),Patch(color="#e08e0b",label="FP"),
                          Patch(color="#2980b9",label="FN")],loc="upper right",fontsize=8,framealpha=.9)
fig.suptitle("Qualitative hazard-map prediction: real hybrid (CNN+retrieval) vs FDS ground truth on held-out frames",
             fontsize=12.5,fontweight="bold")
fig.tight_layout(); fig.savefig(OUT,dpi=140); print("saved",OUT)
