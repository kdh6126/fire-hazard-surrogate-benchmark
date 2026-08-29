# -*- coding: utf-8 -*-
"""배치5 — log-space CD-PICNN 공정 재검증: CNN(λ=0) vs CD-PICNN(물리항, log출력) 시간보간·조건외삽."""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import log, now
torch.set_num_threads(4); DT=0.03

class Net(nn.Module):
    def __init__(self, cin, ncond, hid=64):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv2d(cin,hid,3,padding=1),nn.ReLU(),nn.Conv2d(hid,hid,3,padding=1),nn.ReLU(),
                               nn.Conv2d(hid,hid,3,padding=1),nn.ReLU(),nn.Conv2d(hid,1,3,padding=1))
        self.hy=nn.Sequential(nn.Linear(ncond,32),nn.Tanh(),nn.Linear(32,3))
    def forward(self,x): return self.cnn(x)     # log-space raw
    def coef(self,cond): o=self.hy(cond); return o[:,0:1],o[:,1:2],o[:,2:3]

def fd(c):
    cx=torch.zeros_like(c);cy=torch.zeros_like(c);cxx=torch.zeros_like(c);cyy=torch.zeros_like(c)
    cx[:,:,1:-1,:]=(c[:,:,2:,:]-c[:,:,:-2,:])/2; cy[:,:,:,1:-1]=(c[:,:,:,2:]-c[:,:,:,:-2])/2
    cxx[:,:,1:-1,:]=c[:,:,2:,:]-2*c[:,:,1:-1,:]+c[:,:,:-2,:]; cyy[:,:,:,1:-1]=c[:,:,:,2:]-2*c[:,:,:,1:-1]+c[:,:,:,:-2]
    return cx,cy,cxx,cyy

def frames(sc,srcs,parity):
    grid=sc["grids"][0]; out=[]
    for src in srcs:
        data,times,cv=load_src(src);nt=len(times);k0=int(0.3*nt)
        for k in range(k0,nt):
            if parity is not None and k%2!=parity: continue
            out.append((src,times[k]/times[-1],cv(k,grid)))
    return out,grid

def train(sc,srcs,lam):
    fr,grid=frames(sc,srcs,0)
    X=torch.tensor(np.stack([make_input(grid,tn,s["cond"]) for s,tn,G in fr]).astype(np.float32))
    Yr=np.stack([np.log1p(np.clip(G,0,None))[None] for s,tn,G in fr]).astype(np.float32)
    mu=float(Yr.mean());sd=float(Yr.std())+1e-8; Y=torch.tensor((Yr-mu)/sd)
    C=torch.tensor(np.stack([s["cond"] for s,tn,G in fr]).astype(np.float32))
    m=Net(X.shape[1],C.shape[1]); opt=torch.optim.Adam(m.parameters(),2e-3);mse=nn.MSELoss();n=len(fr);bs=64
    for ep in range(250):
        idx=torch.randperm(n)
        for b in range(0,n,bs):
            j=idx[b:b+bs];opt.zero_grad();pred=m(X[j]);ld=mse(pred,Y[j]);loss=ld
            if lam>0:
                Xj=X[j].clone();ti=Xj[:,2:3]
                c1=torch.expm1(m(Xj)*sd+mu).clamp(min=0)
                Xj2=Xj.clone();Xj2[:,2:3]=ti+DT;c2=torch.expm1(m(Xj2)*sd+mu).clamp(min=0)
                ct=(c2-c1)/DT;cx,cy,cxx,cyy=fd(c1);u,v,lD=m.coef(C[j]);Dc=torch.exp(lD)
                res=ct+u[:,:,None,None]*cx+v[:,:,None,None]*cy-Dc[:,:,None,None]*(cxx+cyy)
                loss=ld+lam*(res[:,:,1:-1,1:-1]**2).mean()
            loss.backward();opt.step()
    return m,mu,sd,grid

def ev(m,mu,sd,sc,te):
    grid=sc["grids"][0];P=[];I=[]
    for src in te:
        data,times,cv=load_src(src);nt=len(times);k0=int(0.3*nt)
        for k in range(k0,nt):
            G=cv(k,grid);Gg=grade(G,sc["bins"]);Ghr=Gg>=HIRISK
            with torch.no_grad(): pr=m(torch.tensor(make_input(grid,times[k]/times[-1],src["cond"]))[None]).numpy()[0,0]
            Pp=np.clip(np.expm1(pr*sd+mu),0,None);Pg=grade(Pp,sc["bins"]);Phr=Pg>=HIRISK
            _,_,_,p,r,io=metrics(Phr,Ghr);P.append(p);I.append(io)
    return P,I

t0=time.time();log({"time":now(),"exp":"START5","cfg":"log-CDPICNN","precision":"","iou":"","mIoU":"","note":"공정 물리"})
for proto,split in [("시간보간","time"),("조건외삽","cond")]:
    for lam,name in [(0.0,"CNN"),(0.1,"CD-PICNN")]:
        aP=[];aI=[]
        for sc in SCEN:
            srcs=sc["sources"]
            if split=="time": tr=srcs; te=srcs; par=1
            else: te=[s for i,s in enumerate(srcs) if i%4==3]; tr=[s for i,s in enumerate(srcs) if i%4!=3]; par=None
            m,mu,sd,grid=train(sc,tr,lam)
            if split=="time":
                fr,_=frames(sc,te,1); te_srcs=None
                P=[];I=[]
                for src,tn,G in fr:
                    Gg=grade(G,sc["bins"]);Ghr=Gg>=HIRISK
                    with torch.no_grad(): pr=m(torch.tensor(make_input(grid,tn,src["cond"]))[None]).numpy()[0,0]
                    Pp=np.clip(np.expm1(pr*sd+mu),0,None);Pg=grade(Pp,sc["bins"]);Phr=Pg>=HIRISK
                    _,_,_,p,r,io=metrics(Phr,Ghr);P.append(p);I.append(io)
            else:
                P,I=ev(m,mu,sd,sc,te)
            aP+=P;aI+=I
        log({"time":now(),"exp":f"물리{proto}","cfg":name,"precision":round(float(np.nanmean(aP)),3),"iou":round(float(np.nanmean(aI)),3),"mIoU":"","note":f"{(time.time()-t0)/60:.0f}min"})
log({"time":now(),"exp":"DONE5","cfg":f"{(time.time()-t0)/60:.0f}min","precision":"","iou":"","mIoU":"","note":"배치5 완료"})
