# -*- coding: utf-8 -*-
"""배치4 — 베이스라인 비교: CNN vs 최근접조건(NN) vs 평균장. 조건-외삽·시간보간 모두."""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, miou, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn, log, now
torch.set_num_threads(4)

def frames(sc, srcs, parity=None):
    grid=sc["grids"][0]; out=[]
    for src in srcs:
        data,times,cv=load_src(src); nt=len(times); k0=int(0.3*nt)
        for k in range(k0,nt):
            if parity is not None and k%2!=parity: continue
            out.append((src, times[k]/times[-1], cv(k,grid)))
    return out, grid

def train_cnn_on(sc, srcs):
    grid=sc["grids"][0]; X=[];Y=[]
    for src,tn,G in frames(sc,srcs,0)[0]:
        X.append(make_input(grid,tn,src["cond"])); Y.append(np.log1p(np.clip(G,0,None))[None])
    X=np.stack(X).astype(np.float32); Y=np.stack(Y).astype(np.float32); mu=float(Y.mean()); sd=float(Y.std())+1e-8
    m=make_cnn(X.shape[1],128,3,False); opt=torch.optim.Adam(m.parameters(),2e-3); lf=nn.MSELoss()
    Xt=torch.tensor(X); Yt=torch.tensor((Y-mu)/sd); n=len(X); bs=64
    for ep in range(250):
        idx=torch.randperm(n)
        for b in range(0,n,bs):
            j=idx[b:b+bs]; opt.zero_grad(); lf(m(Xt[j]),Yt[j]).backward(); opt.step()
    return m,mu,sd,grid

def cnn_pred(m,grid,tn,cond,mu,sd):
    with torch.no_grad(): pr=m(torch.tensor(make_input(grid,tn,cond))[None]).numpy()[0,0]
    return np.clip(np.expm1(pr*sd+mu),0,None)

def nn_pred(train_frames, cond, tn):    # 최근접 조건+시간 필드 재사용
    best=None; bd=1e9
    for src,t,G in train_frames:
        dc=np.sum((np.array(src["cond"])-np.array(cond))**2)+ (t-tn)**2
        if dc<bd: bd=dc; best=G
    return best

def evalset(sc, test_frames, mode, m=None, mu=0, sd=0, grid=None, train_frames=None, meanG=None):
    P=[];I=[]
    for src,tn,G in test_frames:
        Gg=grade(G,sc["bins"]); Ghr=Gg>=HIRISK
        if mode=="cnn": Pp=cnn_pred(m,grid,tn,src["cond"],mu,sd)
        elif mode=="nn": Pp=nn_pred(train_frames,src["cond"],tn)
        else: Pp=meanG
        Pg=grade(Pp,sc["bins"]); Phr=Pg>=HIRISK
        _,_,_,p,r,io=metrics(Phr,Ghr); P.append(p); I.append(io)
    return np.nanmean(P),np.nanmean(I)

t0=time.time()
log({"time":now(),"exp":"START4","cfg":"베이스라인","precision":"","iou":"","mIoU":"","note":"CNN vs NN vs 평균"})
for proto,split in [("시간보간","time"),("조건외삽","cond")]:
    agg={"cnn":[[],[]],"nn":[[],[]],"mean":[[],[]]}
    for sc in SCEN:
        srcs=sc["sources"]
        if split=="time":
            tr=srcs; te_frames=frames(sc,srcs,1)[0]; tr_frames=frames(sc,srcs,0)[0]
        else:
            te=[s for i,s in enumerate(srcs) if i%4==3]; tr=[s for i,s in enumerate(srcs) if i%4!=3]
            te_frames=frames(sc,te)[0]; tr_frames=frames(sc,tr,0)[0]
        m,mu,sd,grid=train_cnn_on(sc,tr)
        meanG=np.mean([G for _,_,G in tr_frames],0)
        for mode in ("cnn","nn","mean"):
            p,i=evalset(sc,te_frames,mode,m,mu,sd,grid,tr_frames,meanG)
            agg[mode][0].append(p); agg[mode][1].append(i)
    for mode in ("cnn","nn","mean"):
        log({"time":now(),"exp":f"BL-{proto}","cfg":mode,"precision":round(float(np.nanmean(agg[mode][0])),3),
             "iou":round(float(np.nanmean(agg[mode][1])),3),"mIoU":"","note":f"{(time.time()-t0)/60:.0f}min"})
log({"time":now(),"exp":"DONE4","cfg":f"{(time.time()-t0)/60:.0f}min","precision":"","iou":"","mIoU":"","note":"배치4 완료"})
