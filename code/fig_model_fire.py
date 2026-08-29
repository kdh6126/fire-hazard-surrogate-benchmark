# -*- coding: utf-8 -*-
"""Fire model comparison per family, CONDITION-MACRO (mean+/-SD across conditions)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False,
                     "font.size":11,"axes.titlesize":11.5,"axes.titleweight":"bold"})
OUT="docs/EACFM_Temp/figs/fig_model_compare.png"
d=json.load(open("validation/hero_condmacro.json"))["families"]
order=["cnn","nn","gated","hyb05"]; olab=["CNN","Retrieval","RA-CNN\n(gated)","Hybrid"]
def val(fam,proto,m): return d[fam]["condmacro"][proto][m][0]
def err(fam,proto,m): return d[fam]["condmacro"][proto][m][1]
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
x=np.arange(len(order)); w=0.38
for ax,proto,ttl in zip(axes,("interp","extrap"),
        ("Interpolation","Condition extrapolation")):
    tv=[val("tunnel",proto,m) for m in order]; wv=[val("warehouse",proto,m) for m in order]
    te=[err("tunnel",proto,m) for m in order]; we=[err("warehouse",proto,m) for m in order]
    ax.bar(x-w/2,tv,w,yerr=te,capsize=3,label="Tunnel (12 cond.)",color="#9fb8d4",edgecolor="k",lw=.5)
    ax.bar(x+w/2,wv,w,yerr=we,capsize=3,label="Warehouse (11 cond.)",color="#e0a3a0",edgecolor="k",lw=.5)
    for xi,(a,b) in enumerate(zip(tv,wv)):
        ax.text(xi-w/2,a+.015,f"{a:.2f}",ha="center",fontsize=7.5)
        ax.text(xi+w/2,b+.015,f"{b:.2f}",ha="center",fontsize=7.5)
    ax.axvspan(len(order)-1-.5,len(order)-1+.5,color="#f7e9e8",alpha=.5,zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(olab); ax.set_ylim(0,1.05)
    ax.set_ylabel("condition-level IoU (mean $\\pm$ SD)"); ax.set_title(ttl)
    ax.grid(axis="y",alpha=.3); ax.legend(loc="upper right",fontsize=8.5)
fig.suptitle("Fire per-family accuracy (condition-macro): the fixed hybrid is highest in both families, both protocols",
             fontsize=12,fontweight="bold")
fig.tight_layout(); fig.savefig(OUT,dpi=140)
print("saved",OUT)
