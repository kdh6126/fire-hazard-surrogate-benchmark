# -*- coding: utf-8 -*-
"""How scenario condition variables map to FDS namelist inputs (infographic)."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.patches as mp
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
OUT="docs/EACFM_Temp/figs/fig_fds_setup.png"
fig=plt.figure(figsize=(15,6.2))
gsL=fig.add_axes([0.03,0.06,0.44,0.84]); gsR=fig.add_axes([0.52,0.06,0.45,0.84])

# ---------- LEFT: annotated compartment schematic ----------
ax=gsL; ax.set_xlim(0,10); ax.set_ylim(0,7); ax.axis("off")
ax.set_title("(a) Scenario geometry and where each condition enters FDS",fontsize=12,fontweight="bold",loc="left")
# building outline (multi-room, multi-floor)
for fy in (0.7,3.0):  # two floors
    ax.add_patch(mp.Rectangle((1,fy),7,2.0,fill=False,ec="#333",lw=2))
    for wx in (3.3,5.6):
        ax.plot([wx,wx],[fy,fy+2.0],color="#333",lw=1.3)
# fire room burner
ax.add_patch(mp.Rectangle((1.15,0.75),2.0,0.35,color="#c0392b"))
ax.text(2.1,0.5,"burner (HRRPUA)",ha="center",fontsize=8,color="#c0392b")
# openings
for ox in (1.0,4.4):
    ax.add_patch(mp.Rectangle((ox-0.06,0.7),0.12,1.0,color="#2980b9"))
ax.annotate("opening ratio\n(&VENT OPEN)",xy=(1.0,1.2),xytext=(0.2,2.4),fontsize=8,color="#2980b9",
            arrowprops=dict(arrowstyle="->",color="#2980b9"))
# ventilation arrow
ax.annotate("",xy=(1.0,5.6),xytext=(-0.2,5.6),arrowprops=dict(arrowstyle="-|>",color="#27ae60",lw=2.5))
ax.text(-0.2,6.0,"ventilation velocity\n(&SURF VEL)",fontsize=8,color="#27ae60")
# floors label
ax.annotate("floors 2–8\ncomps/floor 2–4",xy=(8,3.7),xytext=(8.4,5.2),fontsize=8,color="#333",
            arrowprops=dict(arrowstyle="->",color="#333"))
# mesh
ax.add_patch(mp.Rectangle((1,0.7),7,4.3,fill=False,ec="#999",ls=":",lw=1))
ax.text(4.5,5.15,"&MESH  (cell 0.1–0.6 m,  $D^*/\\delta x$ 4–16)",ha="center",fontsize=8,color="#777")
# smoke plume illustration
ax.add_patch(mp.Polygon([[2.1,1.1],[1.6,2.7],[2.6,2.7]],color="#888",alpha=.35))

# ---------- RIGHT: condition -> namelist mapping table ----------
ax=gsR; ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")
ax.set_title("(b) Condition variable  →  FDS namelist parameter (real ranges)",fontsize=12,fontweight="bold",loc="left")
rows=[
 ("Peak heat-release rate","0.32 – 16 MW","&SURF HRRPUA + &RAMP Q","#c0392b"),
 ("Fuel / soot yield","PROPANE, Y_s 0.02–0.1","&REAC SOOT_YIELD, CO_YIELD","#8e44ad"),
 ("Opening ratio","0.04 – 0.25","&VENT SURF_ID='OPEN'","#2980b9"),
 ("Ventilation velocity","0.5 – 4 m/s","&SURF VEL (&VENT MB)","#27ae60"),
 ("Floor area / storeys","300–1200 m² / 2–8","&OBST, &MESH XB","#d35400"),
 ("Fire growth (t²)","rise 90 s, decay","&RAMP T,F","#16a085"),
 ("Wall/ceiling material","gypsum / concrete","&MATL, &SURF THICKNESS","#7f8c8d"),
]
y=9.2; dh=1.25
ax.text(0.1,9.9,"condition",fontsize=9,fontweight="bold")
ax.text(3.6,9.9,"range",fontsize=9,fontweight="bold")
ax.text(6.2,9.9,"FDS namelist",fontsize=9,fontweight="bold")
for name,rng,nml,c in rows:
    ax.add_patch(mp.Rectangle((0.05,y-0.5),9.9,1.05,color=c,alpha=.08))
    ax.add_patch(mp.Rectangle((0.05,y-0.5),0.12,1.05,color=c))
    ax.text(0.3,y,name,fontsize=8.5,va="center")
    ax.text(3.6,y,rng,fontsize=8.5,va="center")
    ax.text(6.2,y,nml,fontsize=8,va="center",family="monospace",color=c)
    y-=dh
fig.suptitle("Mapping disaster-scenario conditions to FDS (CFD) inputs — 2,000 fire + 20 tunnel + gas scenarios",
             fontsize=13,fontweight="bold")
fig.savefig(OUT,dpi=140); print("saved",OUT)
