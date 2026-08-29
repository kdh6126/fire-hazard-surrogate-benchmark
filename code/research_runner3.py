# -*- coding: utf-8 -*-
"""배치3 — 조건-외삽(leave-condition-out) 앙상블: 단일 CNN vs 3모델 앙상블이 미학습 조건서 개선되나."""
import sys, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, miou, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn, build, log, now
torch.set_num_threads(4)

def train_on(sc, srcs, w, d, u, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    grid=sc["grids"][0]; X=[];Y=[]
    for src in srcs:
        data,times,cv=load_src(src); nt=len(times); k0=int(0.3*nt)
        for k in range(k0,nt):
            if k%2!=0: continue
            G=cv(k,grid); X.append(make_input(grid,times[k]/times[-1],src["cond"])); Y.append(np.log1p(np.clip(G,0,None))[None])
    X=np.stack(X).astype(np.float32); Y=np.stack(Y).astype(np.float32); mu=float(Y.mean()); sd=float(Y.std())+1e-8
    m=make_cnn(X.shape[1],w,d,u); opt=torch.optim.Adam(m.parameters(),2e-3); lf=nn.MSELoss()
    Xt=torch.tensor(X); Yt=torch.tensor((Y-mu)/sd); n=len(X); bs=64
    for ep in range(250):
        idx=torch.randperm(n)
        for b in range(0,n,bs):
            j=idx[b:b+bs]; opt.zero_grad(); lf(m(Xt[j]),Yt[j]).backward(); opt.step()
    return m,mu,sd
def pred(m,grid,tn,cond,mu,sd):
    xin=torch.tensor(make_input(grid,tn,cond))[None]
    with torch.no_grad(): pr=m(xin).numpy()[0,0]
    return np.clip(np.expm1(pr*sd+mu),0,None)
def evalc(models,sc,srcs):
    P=[];I=[]
    grid=sc["grids"][0]
    for src in srcs:
        data,times,cv=load_src(src); nt=len(times); k0=int(0.3*nt)
        for k in range(k0,nt):
            G=cv(k,grid); Gg=grade(G,sc["bins"]); Ghr=Gg>=HIRISK
            Pp=np.mean([pred(m,grid,times[k]/times[-1],src["cond"],mu,sd) for m,mu,sd in models],0)
            Pg=grade(Pp,sc["bins"]); Phr=Pg>=HIRISK
            _,_,_,p,r,io=metrics(Phr,Ghr); P.append(p); I.append(io)
    return P,I
t0=time.time()
log({"time":now(),"exp":"START3","cfg":"외삽앙상블","precision":"","iou":"","mIoU":"","note":"조건외삽"})
CFGS=[(128,3,False),(64,5,False),(48,0,True)]
res={"single":{"P":[],"I":[]},"ens":{"P":[],"I":[]}}
for sc in SCEN:
    srcs=sc["sources"]; te=[s for i,s in enumerate(srcs) if i%4==3]; tr=[s for i,s in enumerate(srcs) if i%4!=3]
    models=[train_on(sc,tr,w,d,u) for (w,d,u) in CFGS]
    Ps,Is=evalc([models[0]],sc,te); res["single"]["P"]+=Ps; res["single"]["I"]+=Is
    Pe,Ie=evalc(models,sc,te); res["ens"]["P"]+=Pe; res["ens"]["I"]+=Ie
    log({"time":now(),"exp":f"외삽-{sc['scn']}","cfg":"single/ens","precision":f"{np.nanmean(Ps):.2f}/{np.nanmean(Pe):.2f}","iou":f"{np.nanmean(Is):.2f}/{np.nanmean(Ie):.2f}","mIoU":"","note":f"{(time.time()-t0)/60:.0f}min"})
log({"time":now(),"exp":"외삽종합","cfg":"single","precision":round(float(np.nanmean(res['single']['P'])),3),"iou":round(float(np.nanmean(res['single']['I'])),3),"mIoU":"","note":"미학습조건"})
log({"time":now(),"exp":"외삽종합","cfg":"ensemble","precision":round(float(np.nanmean(res['ens']['P'])),3),"iou":round(float(np.nanmean(res['ens']['I'])),3),"mIoU":"","note":"미학습조건"})
log({"time":now(),"exp":"DONE3","cfg":f"{(time.time()-t0)/60:.0f}min","precision":"","iou":"","mIoU":"","note":"배치3 완료"})
