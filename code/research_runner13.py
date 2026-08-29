# -*- coding: utf-8 -*-
"""Condition-macro hero metrics: aggregate IoU PER CONDITION (equal weight),
then mean+/-std over conditions -- identical unit for both protocols, no
fold-size bias. Also keeps instance-pooled P/R/IoU per family for the appendix."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
torch.set_num_threads(4)
FAM={"gas":0,"tunnel":1,"warehouse":2}; D0=0.05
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
MODELS=("cnn","nn","hyb05","gated")
def eval_group(sc,te_fr,m,mu,sd,grid,trf):
    """returns per-source dict: sid -> {model -> [io...]}, and instance-level p/r/io."""
    per={}; inst={k:{"p":[],"r":[],"io":[]} for k in MODELS}
    for s,tn,G in te_fr:
        sid=s["id"]; per.setdefault(sid,{k:[] for k in MODELS})
        Ghr=grade(G,sc["bins"])>=HIRISK
        c=cpred(m,grid,tn,s["cond"],mu,sd);nn_,dist=npred(trf,s["cond"],tn)
        a=dist/(dist+D0)
        preds={"cnn":c,"nn":nn_,"hyb05":0.5*(c+nn_),"gated":a*c+(1-a)*nn_}
        for k,Pp in preds.items():
            Phr=grade(Pp,sc["bins"])>=HIRISK
            _,_,_,p,r,io=metrics(Phr,Ghr)
            per[sid][k].append(io); inst[k]["p"].append(p);inst[k]["r"].append(r);inst[k]["io"].append(io)
    return per,inst
def ms(v): return [round(float(np.nanmean(v)),3),round(float(np.nanstd(v)),3)] if len(v) else [None,None]
t0=time.time(); FAMOUT={}
# per-condition IoU accumulators, per family
famcond={fam:{"interp":{k:[] for k in MODELS},"extrap":{k:[] for k in MODELS}} for fam in FAM}
faminst={fam:{"interp":{k:{"p":[],"r":[],"io":[]} for k in MODELS},
              "extrap":{k:{"p":[],"r":[],"io":[]} for k in MODELS}} for fam in FAM}
famN={fam:{} for fam in FAM}
for fam,idx in FAM.items():
    sc=SCEN[idx]; srcs=sc["sources"]
    # interpolation: train on even frames of all conds, test odd; per-source mean IoU
    m,mu,sd,grid=train_cnn(sc,srcs); trf=frames(sc,srcs,0)[0]; te_fr=frames(sc,srcs,1)[0]
    per,inst=eval_group(sc,te_fr,m,mu,sd,grid,trf)
    for sid,md in per.items():
        for k in MODELS: famcond[fam]["interp"][k].append(float(np.nanmean(md[k])))
    for k in MODELS:
        for q in ("p","r","io"): faminst[fam]["interp"][k][q]+=inst[k][q]
    famN[fam]["interp"]=len(te_fr)
    # extrapolation: 4-fold LCO; per held-out source mean IoU
    Nex=0
    for f in range(4):
        te=[s for i,s in enumerate(srcs) if i%4==f]; trc=[s for i,s in enumerate(srcs) if i%4!=f]
        if not te or len(trc)<3: continue
        m,mu,sd,grid=train_cnn(sc,trc); trf=frames(sc,trc,0)[0]; te_fr=frames(sc,te)[0]
        per,inst=eval_group(sc,te_fr,m,mu,sd,grid,trf)
        for sid,md in per.items():
            for k in MODELS: famcond[fam]["extrap"][k].append(float(np.nanmean(md[k])))
        for k in MODELS:
            for q in ("p","r","io"): faminst[fam]["extrap"][k][q]+=inst[k][q]
        Nex+=len(te_fr)
    famN[fam]["extrap"]=Nex
    print(f"[{fam}] conds={len(famcond[fam]['interp']['cnn'])} interpN={famN[fam]['interp']} extrapN={Nex} "
          f"hyb interp={ms(famcond[fam]['interp']['hyb05'])} extrap={ms(famcond[fam]['extrap']['hyb05'])}",flush=True)
# fire = tunnel+warehouse condition-macro (pool per-condition values, equal weight per condition)
def combine(fams,proto,k): 
    v=[]; 
    for fam in fams: v+=famcond[fam][proto][k]
    return ms(v)
OUT={"unit":"condition-macro: per-condition mean IoU, then mean+/-std over conditions (equal weight per condition)",
     "families":{fam:{"n_conditions":len(famcond[fam]["interp"]["cnn"]),
                      "N_interp":famN[fam]["interp"],"N_extrap":famN[fam]["extrap"],
                      "condmacro":{p:{k:ms(famcond[fam][p][k]) for k in MODELS} for p in("interp","extrap")},
                      "instpooled":{p:{k:{q:ms(faminst[fam][p][k][q]) for q in("p","r","io")} for k in MODELS} for p in("interp","extrap")}}
                 for fam in FAM}}
OUT["FIRE"]={"n_conditions":len(famcond["tunnel"]["interp"]["cnn"])+len(famcond["warehouse"]["interp"]["cnn"]),
             "condmacro":{p:{k:combine(["tunnel","warehouse"],p,k) for k in MODELS} for p in("interp","extrap")}}
OUT["meta"]={"minutes":round((time.time()-t0)/60,1),"epochs":250,"d0":D0}
json.dump(OUT,open("validation/hero_condmacro.json","w"),ensure_ascii=False,indent=2)
print("FIRE condmacro interp hyb",OUT["FIRE"]["condmacro"]["interp"]["hyb05"],
      "extrap hyb",OUT["FIRE"]["condmacro"]["extrap"]["hyb05"],"in",OUT["meta"]["minutes"],"min")
print("saved validation/hero_condmacro.json")
