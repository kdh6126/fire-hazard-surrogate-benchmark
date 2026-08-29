# -*- coding: utf-8 -*-
"""FSRI-FDS external experimental benchmark -- matched 0-180s window, quadrant
mean, MAE/RMSE/peak/plateau error. ENGLISH labels. Honest framing: this is a
bias/uncertainty quantification, not a validation claim."""
import csv,numpy as np,json,os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
FIG="/mnt/c/ubuntu/PINN_CODEX/Simulater_v1.0/docs/EACFM_Temp/figs/fig_fsri.png"
TWIN=180.0; PLAT=(60,150)
def fsri_series(chid):
    r=list(csv.reader(open(f"datasets/ext_real_fsri/{chid}_1.csv")))
    hdr=r[0]; ti=hdr.index("Time") if "Time" in hdr else 0
    qi=[i for i,h in enumerate(hdr) if "25 mm Below Ceiling" in h]
    T=[];V=[]
    for row in r[1:]:
        try:
            t=float(row[ti]); v=np.mean([float(row[i]) for i in qi])
            if 0<=t<=TWIN: T.append(t); V.append(v-20)
        except: pass
    return np.array(T),np.array(V)
def fds_series(chid):
    p=f"datasets/fsri_val/fds_decks/{chid}_devc.csv"
    if not os.path.exists(p): return None,None
    r=list(csv.reader(open(p))); n=[x.strip().strip('"') for x in r[1]]
    d=np.array([[float(v) for v in row] for row in r[2:]])
    ti=n.index("Time"); qi=[n.index(q) for q in ("T_QA","T_QB","T_QC","T_QD") if q in n]
    T=d[:,ti]; V=d[:,qi].mean(1)-20; m=(T>=0)&(T<=TWIN); return T[m],V[m]
def metrics(chid_f,chid_s):
    Tf,Vf=fsri_series(chid_f); Ts,Vs=fds_series(chid_s)
    if Ts is None or len(Ts)<3: return None
    grid=np.arange(0,TWIN+1,2.0)
    ef=np.interp(grid,Tf,Vf); es=np.interp(grid,Ts,Vs)
    mae=np.mean(np.abs(es-ef)); rmse=np.sqrt(np.mean((es-ef)**2))
    pw=(grid>=PLAT[0])&(grid<=PLAT[1])
    plat_f=ef[pw].mean(); plat_s=es[pw].mean()
    return dict(mae=round(float(mae),1),rmse=round(float(rmse),1),
                plateau_fsri=round(float(plat_f),1),plateau_fds=round(float(plat_s),1),
                plateau_err_pct=round(100*(plat_s-plat_f)/plat_f,1),
                peak_fsri=round(float(ef.max()),1),peak_fds=round(float(es.max()),1),
                peak_err_pct=round(100*(es.max()-ef.max())/ef.max(),1),
                series=(grid.tolist(),ef.tolist(),es.tolist()))
def main():
    res={}; fig,axes=plt.subplots(1,3,figsize=(15,4.4))
    for ax,h in zip(axes,(100,250,500)):
        m=metrics(f"{h}kW_Open_Center",f"fsri_{h}")
        if not m: ax.set_title(f"{h} kW (FDS incomplete)"); continue
        g,ef,es=m.pop("series"); res[h]=m
        ax.axvspan(PLAT[0],PLAT[1],color="#f0efe6",alpha=.7,zorder=0,label="plateau window")
        ax.plot(g,ef,lw=2,color="#c0392b",label="FSRI experiment")
        ax.plot(g,es,lw=2,ls="--",color="#1f3860",label="FDS (CFD)")
        if h==500:
            ax.annotate("FDS under-ventilated\nextinction (excluded)",xy=(168,330),xytext=(110,200),
                        fontsize=8,color="#555",ha="center",
                        arrowprops=dict(arrowstyle="->",color="#888",lw=1))
        ax.set_title(f"{h} kW - plateau err {m['plateau_err_pct']:+.0f}%, RMSE {m['rmse']:.0f} °C",
                     fontsize=10,fontweight="bold")
        ax.set_xlabel("time after ignition (s)"); ax.set_ylabel("ceiling ΔT @25 mm (°C)")
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle("FSRI external experimental benchmark - matched 0-180 s window, quadrant mean "
                 "(bias/uncertainty quantification, not a validation claim)",fontsize=12,fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG,dpi=140)
    if res:
        pe=np.mean([abs(res[h]["plateau_err_pct"]) for h in res])
        agg={"per_hrr":res,"mean_abs_plateau_err_pct":round(float(pe),1),
             "note":"external experimental benchmark; systematic bias quantified (not a validation claim)",
             "config":"gypsum walls/ceiling + concrete floor, door-only opening, matched 0-180s"}
        json.dump(agg,open("validation/fsri_fds_validation.json","w"),ensure_ascii=False,indent=2)
        print("=== FSRI-FDS (matched 0-180s, quadrant mean, gypsum walls) ===")
        for h in res:
            r=res[h]
            print(f"  {h}kW: FDS {r['plateau_fds']} vs FSRI {r['plateau_fsri']} C "
                  f"({r['plateau_err_pct']:+.0f}%) RMSE {r['rmse']} MAE {r['mae']} peak_err {r['peak_err_pct']:+.0f}%")
        print(f"  mean |plateau err| {pe:.0f}%  -> {FIG}")
        # LaTeX table rows
        print("\n--- LaTeX rows for tab:fsri ---")
        for h in res:
            r=res[h]; print(f"{h} & {r['plateau_fds']:.0f} & {r['plateau_fsri']:.0f} & {r['plateau_err_pct']:+.0f} & {r['rmse']:.0f}\\\\")
if __name__=="__main__": main()
