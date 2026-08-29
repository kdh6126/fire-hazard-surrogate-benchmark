# -*- coding: utf-8 -*-
"""Regenerate EACFM manuscript figures with ENGLISH labels (no Korean font)."""
import json, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False,
                     "font.size":11,"axes.titlesize":12,"axes.titleweight":"bold"})
OUT="/mnt/c/ubuntu/PINN_CODEX/Simulater_v1.0/docs/EACFM_Temp/figs/"
os.makedirs(OUT, exist_ok=True)
C={"cnn":"#3b6ea5","nn":"#6aa84f","hyb":"#c0392b","gated":"#8e7cc3"}

# ---- Fig 1: model comparison (Precision / IoU, two protocols) ----
def fig_model():
    models=["CNN","Retrieval","RA-CNN\n(gated)","Hybrid"]
    ti_p=[0.882,0.887,np.nan,0.902]; ti_i=[0.804,0.810,0.811,0.832]
    ce_p=[0.842,0.737,np.nan,0.808]; ce_i=[0.604,0.622,0.640,0.663]
    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    x=np.arange(len(models)); w=0.38
    for a,(P,I,ttl) in zip(ax,[(ti_p,ti_i,"Time interpolation"),(ce_p,ce_i,"Condition extrapolation")]):
        a.bar(x-w/2,P,w,label="Precision",color="#9fb8d4",edgecolor="k",lw=.5)
        a.bar(x+w/2,I,w,label="IoU",color="#e0a3a0",edgecolor="k",lw=.5)
        for xi,(p,i) in enumerate(zip(P,I)):
            if not np.isnan(p): a.text(xi-w/2,p+.01,f"{p:.3f}",ha="center",fontsize=8)
            a.text(xi+w/2,i+.01,f"{i:.3f}",ha="center",fontsize=8)
        a.set_xticks(x); a.set_xticklabels(models); a.set_ylim(0,1.0)
        a.set_ylabel("score"); a.set_title(ttl); a.grid(axis="y",alpha=.3); a.legend(loc="lower left",fontsize=9)
        a.axvspan(len(models)-1-.5,len(models)-1+.5,color="#f7e9e8",alpha=.5,zorder=0)
    fig.suptitle("Spatial hazard-map accuracy: Hybrid (CNN+Retrieval) is most robust; gating adds no gain",
                 fontsize=12.5,fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT+"fig_model_compare.png",dpi=140); plt.close(fig)

# ---- Fig 2: ML density sweep (IoU vs held-out fraction) ----
def fig_density():
    frac=["1/8","1/4","1/3","1/2"]
    cnn=[0.73,0.62,0.61,0.52]; nn=[0.63,0.62,0.53,0.55]; hyb=[0.72,0.65,0.61,0.58]
    x=np.arange(len(frac))
    fig,ax=plt.subplots(figsize=(7.2,4.6))
    ax.plot(x,cnn,"-o",color=C["cnn"],lw=2,label="CNN (grid)")
    ax.plot(x,nn,"-s",color=C["nn"],lw=2,label="Retrieval (NN)")
    ax.plot(x,hyb,"-D",color=C["hyb"],lw=2.4,label="Hybrid (hero)")
    for xi,v in zip(x,hyb): ax.text(xi,v+.008,f"{v:.2f}",ha="center",fontsize=8,color=C["hyb"])
    ax.set_xticks(x); ax.set_xticklabels(frac)
    ax.set_xlabel("Held-out condition fraction (data scarcity →)")
    ax.set_ylabel("IoU"); ax.set_ylim(0.45,0.8); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Data-density sweep: Hybrid best/tied in 3 of 4 settings")
    fig.tight_layout(); fig.savefig(OUT+"fig_ml_density.png",dpi=140); plt.close(fig)

# ---- Fig 3: classification per-class (balanced vs SMOTE) ----
def fig_classify():
    d=json.load(open("/mnt/c/ubuntu/PINN_CODEX/Simulater_v1.0/validation/classify_cv.json"))
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    for ax,hz,ttl in zip(axes,["fire","flood"],
                         ["Fire (3 classes, n=2000)","Flood (4 classes, n=1000)"]):
        b=d[hz]["balanced"]["per_class"]; s=d[hz]["smote"]["per_class"]
        cls=sorted(int(c) for c in b); x=np.arange(len(cls)); w=0.38
        bf=[b[str(c)]["f1"] for c in cls]; sf=[s[str(c)]["f1"] for c in cls]
        ax.bar(x-w/2,bf,w,label="Balanced",color="#9fb8d4",edgecolor="k",lw=.5)
        ax.bar(x+w/2,sf,w,label="SMOTE",color="#e0a3a0",edgecolor="k",lw=.5)
        for xi,(v1,v2) in enumerate(zip(bf,sf)):
            ax.text(xi-w/2,v1+.01,f"{v1:.2f}",ha="center",fontsize=7.5)
            ax.text(xi+w/2,v2+.01,f"{v2:.2f}",ha="center",fontsize=7.5)
        dist=d[hz]["balanced"]["class_dist"]
        ax.set_xticks(x); ax.set_xticklabels([f"grade {c}\n(n={dist[str(c)]})" for c in cls],fontsize=9)
        ax.set_ylim(0,1.05); ax.set_ylabel("per-class F1"); ax.set_title(ttl)
        ax.grid(axis="y",alpha=.3); ax.legend(loc="upper right",fontsize=9)
        mb=d[hz]["balanced"]["macro_f1"]; ms=d[hz]["smote"]["macro_f1"]
        ax.text(0.02,0.96,f"macro-F1: {mb} → {ms}",transform=ax.transAxes,
                fontsize=9,va="top",bbox=dict(boxstyle="round",fc="#fffbe6",ec="#ccc"))
    fig.suptitle("Damage-grade classification (repeated stratified 5×5 CV): SMOTE recovers sparse classes to a label-support ceiling",
                 fontsize=12,fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT+"fig_classify.png",dpi=140); plt.close(fig)

if __name__=="__main__":
    fig_model(); fig_density(); fig_classify()
    print("Saved English figures to", OUT)
