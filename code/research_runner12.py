# -*- coding: utf-8 -*-
"""Fire-only data-density sweep (tunnel+warehouse). Held-out condition fraction
{1/8,1/4,1/3,1/2}; per-model instance-IoU aggregated over the two fire families."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
torch.set_num_threads(4)
FIRE=[1,2]  # tunnel, warehouse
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
    return best
OUT={}; t0=time.time()
for frac,mod in [("1/8",8),("1/4",4),("1/3",3),("1/2",2)]:
    agg={"cnn":[],"nn":[],"hyb":[]}
    for idx in FIRE:
        sc=SCEN[idx];srcs=sc["sources"]
        te=[s for i,s in enumerate(srcs) if i%mod==mod-1];tr=[s for i,s in enumerate(srcs) if i%mod!=mod-1]
        if len(tr)<3 or not te: continue
        m,mu,sd,grid=train_cnn(sc,tr);te_fr=frames(sc,te)[0];trf=frames(sc,tr,0)[0]
        for s,tn,G in te_fr:
            Ghr=grade(G,sc["bins"])>=HIRISK
            c=cpred(m,grid,tn,s["cond"],mu,sd);nn_=npred(trf,s["cond"],tn)
            for k,P in {"cnn":c,"nn":nn_,"hyb":0.5*(c+nn_)}.items():
                _,_,_,p,r,io=metrics(grade(P,sc["bins"])>=HIRISK,Ghr); agg[k].append(io)
    OUT[frac]={k:round(float(np.nanmean(v)),3) for k,v in agg.items()}
    OUT[frac]["N"]=len(agg["cnn"])
    print(f"[{frac}] cnn{OUT[frac]['cnn']} nn{OUT[frac]['nn']} hyb{OUT[frac]['hyb']} N={OUT[frac]['N']}",flush=True)
OUT["meta"]={"families":"tunnel+warehouse (fire)","minutes":round((time.time()-t0)/60,1)}
json.dump(OUT,open("validation/density_fire.json","w"),ensure_ascii=False,indent=2)
print("saved validation/density_fire.json")
