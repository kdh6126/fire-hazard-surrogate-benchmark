# -*- coding: utf-8 -*-
"""Fire-only data-density sweep figure (English) from density_fire.json."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False,
                     "font.size":11,"axes.titlesize":12,"axes.titleweight":"bold"})
OUT="docs/EACFM_Temp/figs/fig_ml_density.png"
d=json.load(open("validation/density_fire.json"))
fr=["1/8","1/4","1/3","1/2"]; x=np.arange(len(fr))
cnn=[d[f]["cnn"] for f in fr]; nn=[d[f]["nn"] for f in fr]; hyb=[d[f]["hyb"] for f in fr]
N=[d[f]["N"] for f in fr]
C={"cnn":"#3b6ea5","nn":"#6aa84f","hyb":"#c0392b"}
fig,ax=plt.subplots(figsize=(7.6,4.7))
ax.plot(x,cnn,"-o",color=C["cnn"],lw=2,label="CNN (grid)")
ax.plot(x,nn,"-s",color=C["nn"],lw=2,label="Retrieval (NN)")
ax.plot(x,hyb,"-D",color=C["hyb"],lw=2.4,label="Fixed hybrid (hero)")
for xi,v in zip(x,hyb): ax.text(xi,v+.012,f"{v:.2f}",ha="center",fontsize=8,color=C["hyb"])
TC={"1/8":2,"1/4":5,"1/3":7,"1/2":11}
ax.set_xticks(x); ax.set_xticklabels([f"{f}\n{TC[f]} cond.\n(N={n})" for f,n in zip(fr,N)])
ax.set_xlabel("Held-out condition fraction  (larger = fewer training conditions →)")
ax.set_ylabel("mean instance-level IoU"); ax.set_ylim(0.35,0.80); ax.grid(alpha=.3); ax.legend()
ax.set_title("Fire-only data-density sweep (tunnel + warehouse):\nfixed hybrid is best or a close second at every density")
fig.tight_layout(); fig.savefig(OUT,dpi=140); print("saved",OUT)
