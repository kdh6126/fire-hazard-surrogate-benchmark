# -*- coding: utf-8 -*-
"""배치8 — ML vs retrieval 조건밀도: held-out 비율↑(조건 희소)일수록 CNN 보간 우위 vs retrieval 열화."""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn, log, now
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
    X=np.stack([make_input(grid,tn,s["cond"]) for s,tn,G in fr]).astype(np.float32);Y=np.stack([np.log1p(np.clip(G,0,None))[None] for s,tn,G in fr]).astype(np.float32)
    mu=float(Y.mean());sd=float(Y.std())+1e-8;m=make_cnn(X.shape[1],128,3,False);opt=torch.optim.Adam(m.parameters(),2e-3);lf=nn.MSELoss()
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
def ev(sc,te_fr,m,mu,sd,grid,trf,mode):
    P=[];I=[]
    for s,tn,G in te_fr:
        Gg=grade(G,sc["bins"]);Ghr=Gg>=HIRISK
        c=cpred(m,grid,tn,s["cond"],mu,sd);nn_=npred(trf,s["cond"],tn)
        Pp={"cnn":c,"nn":nn_,"hybrid":0.5*(c+nn_)}[mode]
        Pg=grade(Pp,sc["bins"]);Phr=Pg>=HIRISK
        _,_,_,p,r,io=metrics(Phr,Ghr);P.append(p);I.append(io)
    return P,I
t0=time.time();log({"time":now(),"exp":"START8","cfg":"ML우위","precision":"","iou":"","mIoU":"","note":""})
for frac,mod in [("1/8",8),("1/4",4),("1/3",3),("1/2",2)]:
    agg={"cnn":[],"nn":[],"hybrid":[]}
    for sc in SCEN:
        srcs=sc["sources"];te=[s for i,s in enumerate(srcs) if i%mod==mod-1];tr=[s for i,s in enumerate(srcs) if i%mod!=mod-1]
        if len(tr)<3 or not te: continue
        m,mu,sd,grid=train_cnn(sc,tr);te_fr=frames(sc,te)[0];trf=frames(sc,tr,0)[0]
        for mode in agg: 
            _,I=ev(sc,te_fr,m,mu,sd,grid,trf,mode);agg[mode]+=I
    log({"time":now(),"exp":"ML우위","cfg":f"holdout_{frac}","precision":round(float(np.nanmean(agg['nn'])),3),
         "iou":f"cnn{np.nanmean(agg['cnn']):.2f}/nn{np.nanmean(agg['nn']):.2f}/hyb{np.nanmean(agg['hybrid']):.2f}","mIoU":"","note":f"{(time.time()-t0)/60:.0f}min"})
log({"time":now(),"exp":"DONE8","cfg":f"{(time.time()-t0)/60:.0f}min","precision":"","iou":"","mIoU":"","note":"배치8 완료"})
