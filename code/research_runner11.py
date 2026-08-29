# -*- coding: utf-8 -*-
"""Fire-focused, per-family hero re-run with statistical rigor.
Per scenario family (gas/tunnel/warehouse) and per model (CNN/retrieval/
fixed-hybrid/distance-gate): time-interpolation (adjacent-frame) and
condition-extrapolation via 4-fold leave-condition-out (mean±std across folds).
Reports per-family + FIRE aggregate (tunnel+warehouse). Single source for the
main IoU table and the appendix full-metric table."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
torch.set_num_threads(4)
FAM={"gas":0,"tunnel":1,"warehouse":2}
D0=0.05
def frames(sc,srcs,par=None):
    grid=sc["grids"][0];out=[]
    for src in srcs:
        data,times,cv=load_src(src);nt=len(times);k0=int(0.3*nt)
        for k in range(k0,nt):
            if par is not None and k%2!=par: continue
            out.append((src,times[k]/times[-1],cv(k,grid)))
    return out,grid
def train_cnn(sc,srcs):
    fr,grid=frames(sc,srcs,0)
    X=np.stack([make_input(grid,tn,s["cond"]) for s,tn,G in fr]).astype(np.float32)
    Y=np.stack([np.log1p(np.clip(G,0,None))[None] for s,tn,G in fr]).astype(np.float32)
    mu=float(Y.mean());sd=float(Y.std())+1e-8;m=make_cnn(X.shape[1],128,3,False)
    opt=torch.optim.Adam(m.parameters(),2e-3);lf=nn.MSELoss()
    Xt=torch.tensor(X);Yt=torch.tensor((Y-mu)/sd);n=len(fr);bs=64
    for ep in range(250):
        idx=torch.randperm(n)
        for b in range(0,n,bs):
            j=idx[b:b+bs];opt.zero_grad();lf(m(Xt[j]),Yt[j]).backward();opt.step()
    return m,mu,sd,grid
def cpred(m,grid,tn,cond,mu,sd):
    with torch.no_grad(): pr=m(torch.tensor(make_input(grid,tn,cond))[None]).numpy()[0,0]
    return np.clip(np.expm1(pr*sd+mu),0,None)
def npred(trf,cond,tn):
    best=None;bd=1e9
    for s,t,G in trf:
        d=np.sum((np.array(s["cond"])-np.array(cond))**2)+(t-tn)**2
        if d<bd:bd=d;best=G
    return best,bd
def evalall(sc,te_fr,m,mu,sd,grid,trf):
    R={k:{"p":[],"r":[],"io":[]} for k in ("cnn","nn","hyb05","gated")}
    for s,tn,G in te_fr:
        Ghr=grade(G,sc["bins"])>=HIRISK
        c=cpred(m,grid,tn,s["cond"],mu,sd);nn_,dist=npred(trf,s["cond"],tn)
        a=dist/(dist+D0)
        preds={"cnn":c,"nn":nn_,"hyb05":0.5*(c+nn_),"gated":a*c+(1-a)*nn_}
        for k,Pp in preds.items():
            Phr=grade(Pp,sc["bins"])>=HIRISK
            _,_,_,p,r,io=metrics(Phr,Ghr)
            R[k]["p"].append(p);R[k]["r"].append(r);R[k]["io"].append(io)
    return R
def mean_std(v): return [round(float(np.nanmean(v)),3),round(float(np.nanstd(v)),3)] if len(v) else [None,None]
t0=time.time(); OUT={}
for fam,idx in FAM.items():
    sc=SCEN[idx]; srcs=sc["sources"]; nC=len(srcs)
    # --- time interpolation (adjacent-frame) ---
    tr=srcs; te_fr=frames(sc,srcs,1)[0]; trf=frames(sc,srcs,0)[0]
    m,mu,sd,grid=train_cnn(sc,tr); Ri=evalall(sc,te_fr,m,mu,sd,grid,trf)
    interp={k:{q:mean_std(Ri[k][q]) for q in ("p","r","io")} for k in Ri}; Ninterp=len(te_fr)
    # --- condition extrapolation: 4-fold leave-condition-out ---
    fold_io={k:[] for k in ("cnn","nn","hyb05","gated")}
    extr_inst={k:{"p":[],"r":[],"io":[]} for k in ("cnn","nn","hyb05","gated")}; Nextr=0
    for f in range(4):
        te=[s for i,s in enumerate(srcs) if i%4==f]; trc=[s for i,s in enumerate(srcs) if i%4!=f]
        if not te or len(trc)<3: continue
        te_fr=frames(sc,te)[0]; trf=frames(sc,trc,0)[0]
        m,mu,sd,grid=train_cnn(sc,trc); R=evalall(sc,te_fr,m,mu,sd,grid,trf)
        for k in fold_io:
            fold_io[k].append(float(np.nanmean(R[k]["io"])))
            for q in ("p","r","io"): extr_inst[k][q]+=R[k][q]
        Nextr+=len(te_fr)
    extrap={k:{"io_fold":mean_std(fold_io[k]),"p":mean_std(extr_inst[k]["p"]),
               "r":mean_std(extr_inst[k]["r"]),"io_inst":mean_std(extr_inst[k]["io"])} for k in fold_io}
    OUT[fam]={"n_conditions":nC,"grid":list(grid),"N_interp":Ninterp,"N_extrap":Nextr,
              "interp":interp,"extrap":extrap,
              "_raw_extr_inst":{k:extr_inst[k]["io"] for k in extr_inst},
              "_raw_interp_io":{k:Ri[k]["io"] for k in Ri},
              "_fold_io":fold_io}
    print(f"[{fam}] nC={nC} interp N={Ninterp} extrap N={Nextr}  hyb interpIoU={interp['hyb05']['io']} extrapIoU(fold)={extrap['hyb05']['io_fold']}",flush=True)
# FIRE aggregate = tunnel + warehouse (pool instances)
fire={}
for proto,key in [("interp","_raw_interp_io"),("extrap","_raw_extr_inst")]:
    fire[proto]={}
    for k in ("cnn","nn","hyb05","gated"):
        pool=OUT["tunnel"][key][k]+OUT["warehouse"][key][k]
        fire[proto][k]=mean_std(pool)
fire["n_conditions"]=OUT["tunnel"]["n_conditions"]+OUT["warehouse"]["n_conditions"]
fire["N_interp"]=OUT["tunnel"]["N_interp"]+OUT["warehouse"]["N_interp"]
fire["N_extrap"]=OUT["tunnel"]["N_extrap"]+OUT["warehouse"]["N_extrap"]
# strip raw
for fam in FAM:
    for kk in ("_raw_extr_inst","_raw_interp_io","_fold_io"): OUT[fam].pop(kk,None)
OUT["FIRE"]=fire
OUT["meta"]={"threshold":"grade>=HIRISK binary high-risk mask",
             "averaging":"per-instance (scenario x held-out frame) binary IoU, arithmetic mean = mean scenario-level IoU; extrapolation io_fold = mean+/-std across 4 leave-condition-out folds",
             "d0":D0,"epochs":250,"minutes":round((time.time()-t0)/60,1)}
json.dump(OUT,open("validation/hero_metrics_fire.json","w"),ensure_ascii=False,indent=2)
print("FIRE interp hyb",fire["interp"]["hyb05"],"extrap hyb",fire["extrap"]["hyb05"],"in",OUT["meta"]["minutes"],"min")
print("saved validation/hero_metrics_fire.json")
