# -*- coding: utf-8 -*-
"""배치9 — 제안 hero 모델 정식화: 거리-게이팅 검색증강 CNN(RA-CNN).
P = α(d)·CNN + (1-α(d))·retrieval, α(d)=d/(d+d0): 가까우면 retrieval, 멀면 CNN. vs 고정0.5·CNN·retrieval."""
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
def npred(trf,cond,tn):  # 반환: (필드, 최근접거리)
    best=None;bd=1e9
    for s,t,G in trf:
        d=np.sum((np.array(s["cond"])-np.array(cond))**2)+(t-tn)**2
        if d<bd:bd=d;best=G
    return best,bd
def evalall(sc,te_fr,m,mu,sd,grid,trf,d0):
    R={"cnn":[],"nn":[],"hyb05":[],"gated":[]}
    for s,tn,G in te_fr:
        Gg=grade(G,sc["bins"]);Ghr=Gg>=HIRISK
        c=cpred(m,grid,tn,s["cond"],mu,sd);nn_,dist=npred(trf,s["cond"],tn)
        a=dist/(dist+d0)   # 멀면 α→1(CNN), 가까우면 α→0(retrieval)
        preds={"cnn":c,"nn":nn_,"hyb05":0.5*(c+nn_),"gated":a*c+(1-a)*nn_}
        for k,Pp in preds.items():
            Pg=grade(Pp,sc["bins"]);Phr=Pg>=HIRISK
            _,_,_,p,r,io=metrics(Phr,Ghr);R[k].append(io)
    return R
t0=time.time();log({"time":now(),"exp":"START9","cfg":"RA-CNN","precision":"","iou":"","mIoU":"","note":"거리게이팅"})
D0=0.05  # 게이팅 스케일(조건 정규화 거리^2)
for proto,split in [("시간보간","time"),("조건외삽","cond")]:
    agg={"cnn":[],"nn":[],"hyb05":[],"gated":[]}
    for sc in SCEN:
        srcs=sc["sources"]
        if split=="time": tr=srcs;te_fr=frames(sc,srcs,1)[0];trf=frames(sc,srcs,0)[0]
        else: te=[s for i,s in enumerate(srcs) if i%4==3];tr=[s for i,s in enumerate(srcs) if i%4!=3];te_fr=frames(sc,te)[0];trf=frames(sc,tr,0)[0]
        m,mu,sd,grid=train_cnn(sc,tr);R=evalall(sc,te_fr,m,mu,sd,grid,trf,D0)
        for k in agg: agg[k]+=R[k]
    row={k:round(float(np.nanmean(v)),3) for k,v in agg.items()}
    log({"time":now(),"exp":f"RA-{proto}","cfg":"IoU","precision":"","iou":f"cnn{row['cnn']}/nn{row['nn']}/hyb{row['hyb05']}/gated{row['gated']}","mIoU":"","note":f"{(time.time()-t0)/60:.0f}min"})
log({"time":now(),"exp":"DONE9","cfg":f"{(time.time()-t0)/60:.0f}min","precision":"","iou":"","mIoU":"","note":"배치9 완료"})
