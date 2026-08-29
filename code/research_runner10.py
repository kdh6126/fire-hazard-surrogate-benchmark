# -*- coding: utf-8 -*-
"""Consistent hero-table run: per-model precision/recall/IoU (mean±std, N) for
both protocols, 4 models (CNN/retrieval/fixed-hybrid/distance-gate). Single run
so main IoU table and appendix full-metric table share one source."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
torch.set_num_threads(4)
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
D0=0.05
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
def agg_stats(d):
    return {m:{k:[round(float(np.nanmean(v)),3),round(float(np.nanstd(v)),3)] for k,v in d[m].items()} for m in d}
out={}
t0=time.time()
for proto in ("interp","extrap"):
    A={k:{"p":[],"r":[],"io":[]} for k in ("cnn","nn","hyb05","gated")}
    N=0
    for sc in SCEN:
        srcs=sc["sources"]
        if proto=="interp":
            te_fr=frames(sc,srcs,1)[0];trf=frames(sc,srcs,0)[0];tr=srcs
        else:
            te=[s for i,s in enumerate(srcs) if i%4==3];tr=[s for i,s in enumerate(srcs) if i%4!=3]
            te_fr=frames(sc,te)[0];trf=frames(sc,tr,0)[0]
        m,mu,sd,grid=train_cnn(sc,tr);R=evalall(sc,te_fr,m,mu,sd,grid,trf)
        for k in A:
            for q in ("p","r","io"): A[k][q]+=R[k][q]
        N+=len(te_fr)
    out[proto]={"stats":agg_stats(A),"N":N}
    print(f"[{proto}] N={N}  " + "  ".join(f"{k} IoU={np.nanmean(A[k]['io']):.3f}±{np.nanstd(A[k]['io']):.3f}" for k in A))
out["meta"]={"threshold":"grade >= HIRISK (high-risk hazard region, binary mask)",
             "averaging":"per-instance binary IoU (scenario x held-out frame), then arithmetic mean = mean scenario-level IoU",
             "d0":D0,"minutes":round((time.time()-t0)/60,1)}
json.dump(out,open("validation/hero_metrics.json","w"),ensure_ascii=False,indent=2)
print("saved validation/hero_metrics.json in",out["meta"]["minutes"],"min")
