# -*- coding: utf-8 -*-
"""High-quality schematic diagrams for the EACFM manuscript:
(1) surrogate architecture, (2) evaluation protocol, (3) condition->FDS setup."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D
import numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
OUT="docs/EACFM_Temp/figs/"
C={"cnn":"#2f6db0","ret":"#3f8f4f","hyb":"#c0392b","gate":"#7d5ba6",
   "fds":"#d9822b","ink":"#2b3440","slate":"#34495e",
   "bg":"#f6f7f9","edge":"#c9d0d8","gt":"#8e44ad"}

def box(ax,x,y,w,h,text,fc,ec=None,fs=10,tc="white",bold=True,r=0.02,alpha=1.0,lw=1.4):
    ec=ec or fc
    p=FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0.008,rounding_size={r}",
                     fc=fc,ec=ec,lw=lw,alpha=alpha,mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,color=tc,
            fontweight="bold" if bold else "normal",zorder=5)
    return (x+w/2,y+h/2)

def arrow(ax,p0,p1,c="#34495e",lw=2.0,style="-|>",rad=0.0,ls="-"):
    a=FancyArrowPatch(p0,p1,arrowstyle=style,mutation_scale=16,lw=lw,color=c,
                      connectionstyle=f"arc3,rad={rad}",ls=ls,zorder=1)
    ax.add_patch(a)

# ---------------------------------------------------------------- (1) architecture
def fig_arch():
    fig,ax=plt.subplots(figsize=(13,6.4)); ax.set_xlim(0,13); ax.set_ylim(0,6.4); ax.axis("off")
    ax.add_patch(Rectangle((0,0),13,6.4,fc=C["bg"],ec="none",zorder=0))
    ax.text(0.2,6.05,"Spatial hazard-field surrogate: parallel CNN and retrieval branches, fused by fixed weight or a distance gate",
            fontsize=12.5,fontweight="bold",color=C["slate"])
    # inputs
    box(ax,0.3,3.9,2.0,0.7,"Condition vector\n$c$ (HRR, vent, geom.)",C["slate"],fs=9)
    box(ax,0.3,2.7,2.0,0.7,"Grid coords $(x,y)$\n+ time $t_n$",C["slate"],fs=9)
    box(ax,0.3,1.5,2.0,0.7,"Corpus of solved\nFDS fields",C["fds"],fs=9)
    # CNN branch
    cx=3.2
    box(ax,cx,3.55,0.55,1.2,"",C["cnn"],fs=8,r=0.02)          # encoder block
    box(ax,cx+0.72,3.55,0.5,1.2,"",C["cnn"],alpha=.85)
    box(ax,cx+1.4,3.55,0.55,1.2,"",C["cnn"])
    ax.text(cx+1.0,4.95,"Fully-convolutional CNN (Conv2d $\\times$3+out, width 128)",fontsize=8.6,
            ha="center",color=C["cnn"],fontweight="bold")
    ax.text(cx+1.0,3.35,"coords $(x,y)$, time $\\oplus$ condition $c$",fontsize=8,ha="center",color=C["cnn"])
    cnn_out=(cx+1.95,4.15)
    # retrieval branch
    box(ax,cx,1.5,1.95,0.95,"Nearest-condition retrieval\n$\\arg\\min_j \\|c-c_j\\|^2+(t-t_j)^2$",C["ret"],fs=8.5)
    ret_out=(cx+1.95,1.97)
    # arrows inputs->branches
    arrow(ax,(2.3,4.25),(cx,4.15),c=C["cnn"])
    arrow(ax,(2.3,3.0),(cx,4.0),c=C["cnn"],rad=-0.15)
    arrow(ax,(2.3,1.85),(cx,1.97),c=C["ret"])
    arrow(ax,(2.3,2.9),(cx,2.1),c=C["ret"],rad=0.15)
    # fields
    box(ax,5.6,3.7,1.4,0.9,"$\\hat y_{\\mathrm{CNN}}$\n(smooth field)",C["cnn"],fs=9)
    box(ax,5.6,1.55,1.4,0.9,"$\\hat y_{\\mathrm{ret}}$\n(sharp exemplar)",C["ret"],fs=9)
    arrow(ax,cnn_out,(5.6,4.15),c=C["cnn"]); arrow(ax,ret_out,(5.6,2.0),c=C["ret"])
    # fusion
    box(ax,7.5,3.35,2.1,0.85,"Fixed hybrid (hero)\n$\\frac{1}{2}\\hat y_{\\mathrm{CNN}}+\\frac{1}{2}\\hat y_{\\mathrm{ret}}$",C["hyb"],fs=8.6)
    box(ax,7.5,2.05,2.1,0.9,"Distance gate\n$\\alpha(d)\\hat y_{\\mathrm{CNN}}+(1{-}\\alpha)\\hat y_{\\mathrm{ret}}$\n$\\alpha(d)=d/(d{+}d_0)$",C["gate"],fs=8.2)
    arrow(ax,(7.0,4.15),(7.5,3.9),c=C["cnn"]); arrow(ax,(7.0,2.0),(7.5,2.5),c=C["ret"])
    arrow(ax,(7.0,4.15),(7.5,2.7),c=C["cnn"],rad=-0.2); arrow(ax,(7.0,2.0),(7.5,3.7),c=C["ret"],rad=0.2)
    # output -> threshold -> IoU
    box(ax,9.9,2.75,1.3,0.95,"Predicted\nhazard field",C["slate"],fs=9)
    arrow(ax,(9.6,3.75),(9.9,3.35),c=C["hyb"]); arrow(ax,(9.6,2.5),(9.9,3.1),c=C["gate"])
    box(ax,11.4,2.75,1.4,0.95,"Threshold →\nbinary mask $P$",C["slate"],fs=9)
    arrow(ax,(11.2,3.22),(11.4,3.22))
    box(ax,11.4,1.35,1.4,0.8,"FDS mask $G$",C["gt"],fs=9)
    ax.annotate("IoU$(P,G)$",xy=(12.1,2.75),xytext=(12.1,2.3),ha="center",fontsize=9.5,
                color=C["ink"],fontweight="bold")
    arrow(ax,(12.1,2.15),(12.1,2.75),c=C["gt"],rad=0)
    # legend of families
    handles=[Line2D([0],[0],color=C["cnn"],lw=6,label="CNN (learned interpolation)"),
             Line2D([0],[0],color=C["ret"],lw=6,label="Retrieval (corpus lookup)"),
             Line2D([0],[0],color=C["hyb"],lw=6,label="Fixed hybrid (hero)"),
             Line2D([0],[0],color=C["gate"],lw=6,label="Distance gate (RA-CNN)")]
    ax.legend(handles=handles,loc="lower left",bbox_to_anchor=(0.005,0.005),ncol=4,
              fontsize=8.5,frameon=True,facecolor="white",edgecolor=C["edge"])
    fig.savefig(OUT+"fig_arch.png",dpi=150,bbox_inches="tight"); plt.close(fig); print("saved fig_arch.png")

# ---------------------------------------------------------------- (2) eval protocol
def fig_protocol():
    fig,ax=plt.subplots(figsize=(13,5.6)); ax.set_xlim(0,13); ax.set_ylim(0,5.6); ax.axis("off")
    ax.add_patch(Rectangle((0,0),13,5.6,fc=C["bg"],ec="none",zorder=0))
    ax.text(0.2,5.25,"Two evaluation protocols on the FDS hazard-field corpus (per scenario family)",
            fontsize=12.5,fontweight="bold",color=C["slate"])
    # protocol A: temporal interpolation
    ax.text(0.3,4.7,"(a) Within-condition temporal interpolation",fontsize=11,fontweight="bold",color=C["cnn"])
    ax.text(0.3,4.42,"adjacent simulated frames of the same condition",fontsize=8.5,color=C["slate"])
    fy=3.7
    for i in range(10):
        col=C["cnn"] if i%2==0 else "#e0a3a0"
        box(ax,0.4+i*0.62,fy,0.5,0.5,"",col if i%2==0 else "white",ec=col,tc="black",fs=8,r=0.01,lw=1.6)
        ax.text(0.4+i*0.62+0.25,fy+0.25,f"{i}",ha="center",va="center",fontsize=8,
                color="white" if i%2==0 else col,fontweight="bold")
    ax.text(6.9,fy+0.25,"even → train,  odd → test",fontsize=9,va="center",color=C["slate"])
    ax.text(0.4,fy-0.35,"frame index (time)",fontsize=8,color=C["slate"])
    # protocol B: leave-condition-out
    ax.text(0.3,2.9,"(b) Condition extrapolation — 4-fold leave-condition-out",
            fontsize=11,fontweight="bold",color=C["ret"])
    conds=["c1","c2","c3","c4","c5","c6","c7","c8"]
    fy2=1.9
    for f in range(4):
        y=fy2-f*0.42
        ax.text(0.4,y+0.14,f"fold {f+1}",fontsize=8,color=C["slate"])
        for i,c in enumerate(conds):
            test = (i%4==f)
            col=C["ret"] if test else "white"
            box(ax,1.3+i*0.62,y,0.5,0.32,c,col,ec=C["ret"],tc="white" if test else C["ret"],fs=7.5,r=0.01,lw=1.2)
    ax.text(6.5,fy2-0.6,"green = held-out condition (test);  white = train",fontsize=8.5,color=C["slate"])
    # metric pipeline on the right
    box(ax,9.35,3.2,3.45,0.55,"threshold field → binary mask",C["slate"],fs=8.5)
    box(ax,9.35,2.5,3.45,0.55,"Precision, Recall, IoU$(P,G)$",C["ink"],fs=9)
    box(ax,9.35,1.8,3.45,0.55,"condition-macro IoU (mean $\\pm$ SD)",C["hyb"],fs=8.0)
    arrow(ax,(11.07,3.2),(11.07,3.05)); arrow(ax,(11.07,2.5),(11.07,2.35))
    ax.text(9.35,4.05,"Metric (binary high-risk mask)",fontsize=9.5,fontweight="bold",color=C["slate"])
    fig.savefig(OUT+"fig_protocol.png",dpi=150,bbox_inches="tight"); plt.close(fig); print("saved fig_protocol.png")

if __name__=="__main__":
    fig_arch(); fig_protocol()

# ---------------------------------------------------------------- (3) corpus conditions -> FDS
def fig_setup():
    fig=plt.figure(figsize=(13.5,6.2)); ax=fig.add_axes([0.02,0.02,0.96,0.90]); ax.axis("off")
    ax.set_xlim(0,12); ax.set_ylim(0,10)
    fig.text(0.5,0.955,"Benchmark corpus: actual condition variables of each FDS family and their namelist mapping",
             ha="center",fontsize=13,fontweight="bold",color=C["slate"])
    fams=[("Tunnel fire  (sound-barrier tunnel, 140$\\times$10$\\times$8 m, 12 conditions)",C["cnn"],
           [("Longitudinal ventilation","direction $\\times$ 0–5 m/s","&SURF VEL, &VENT MB"),
            ("Distributed fire (PMMA)","HRRPUA 300, $t^2$ ramp","&SURF HRRPUA, &MATL, &RAMP")]),
          ("Warehouse fire  (logistics centre, fixed geometry, 11 conditions)",C["fds"],
           [("Sprinkler / suppression","on / reduced (0.35$\\times$)","&DEVC SPRINKLER, &SURF"),
            ("Thermal insulation","present / absent","&MATL, &SURF"),
            ("Storage load factor","0.5 – 1.0","&OBST (commodity)")]),
          ("Gas leak  (bridge duct, 31 conditions)",C["ret"],
           [("Leak mass-flow rate","0.4 – 3.5 kg/s","&SURF MASS_FLUX"),
            ("Cross-wind speed","0 – 6 m/s","&WIND / &VENT VEL"),
            ("Fuel gas (LEL)","methane / propane / hydrogen","&REAC, &SPEC")])]
    y=9.2
    ax.text(0.35,9.75,"condition variable",fontsize=9,fontweight="bold",color=C["slate"])
    ax.text(5.2,9.75,"sampled range",fontsize=9,fontweight="bold",color=C["slate"])
    ax.text(8.2,9.75,"FDS namelist",fontsize=9,fontweight="bold",color=C["slate"])
    for title,col,rows in fams:
        ax.add_patch(FancyBboxPatch((0.15,y-0.05),11.7,0.5,boxstyle="round,pad=0.01,rounding_size=0.03",
                     fc=col,ec="none",alpha=.90))
        ax.text(0.35,y+0.2,title,fontsize=9.5,fontweight="bold",color="white",va="center")
        y-=0.72
        for name,rng,nml in rows:
            ax.add_patch(FancyBboxPatch((0.2,y-0.12),11.6,0.62,boxstyle="round,pad=0.005,rounding_size=0.03",
                         fc=col,ec="none",alpha=.07))
            ax.add_patch(Rectangle((0.2,y-0.12),0.1,0.62,color=col))
            ax.text(0.45,y+0.19,name,fontsize=9,va="center",color=C["ink"])
            ax.text(5.2,y+0.19,rng,fontsize=9,va="center",color=C["ink"])
            ax.text(8.2,y+0.19,nml,fontsize=8.3,va="center",family="monospace",color=col)
            y-=0.72
        y-=0.18
    ax.text(0.35,y+0.35,"Each condition yields many time frames (the evaluation instances); "
            "the two fire families (23 conditions) are the paper's focus, gas is a cross-hazard supplement.",
            fontsize=8.3,style="italic",color=C["slate"])
    fig.savefig(OUT+"fig_fds_setup.png",dpi=150,bbox_inches="tight"); plt.close(fig); print("saved fig_fds_setup.png (corpus-accurate)")

if __name__=="__main__":
    fig_setup()
