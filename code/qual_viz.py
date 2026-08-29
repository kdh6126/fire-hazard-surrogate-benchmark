# -*- coding: utf-8 -*-
"""정성적 결과 — held-out 조건의 정답 G vs 하이브리드 예측 P vs 매칭 (시나리오별)."""
import os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm, colors
from matplotlib.patches import Patch
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p): _fm.fontManager.addfont(_p); plt.rcParams["font.family"]=_fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
sys.path.insert(0,"code")
from train_surrogate import grade, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
B=Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
GCMAP=colors.ListedColormap(["#e9eef5","#f7d774","#e8833a","#b5223a"]); GN=colors.BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
GNAMES=["안전","주의","위험","심각"]
def frames(sc,srcs,par):
    grid=sc["grids"][0];out=[]
    for src in srcs:
        data,times,cv=load_src(src);nt=len(times);k0=int(0.3*nt)
        for k in range(k0,nt):
            if par is not None and k%2!=par:continue
            out.append((src,times[k]/times[-1],cv(k,grid)))
    return out,grid
def train(sc,srcs):
    fr,grid=frames(sc,srcs,0)
    X=np.stack([make_input(grid,tn,s["cond"]) for s,tn,G in fr]).astype(np.float32); Y=np.stack([np.log1p(np.clip(G,0,None))[None] for s,tn,G in fr]).astype(np.float32)
    mu=float(Y.mean());sd=float(Y.std())+1e-8; m=make_cnn(X.shape[1],128,3,False);opt=torch.optim.Adam(m.parameters(),2e-3);lf=nn.MSELoss()
    Xt=torch.tensor(X);Yt=torch.tensor((Y-mu)/sd);n=len(fr);bs=64
    for ep in range(250):
        idx=torch.randperm(n)
        for b in range(0,n,bs):
            j=idx[b:b+bs];opt.zero_grad();lf(m(Xt[j]),Yt[j]).backward();opt.step()
    return m,mu,sd,grid,fr
fig,axes=plt.subplots(3,3,figsize=(11,9.6),gridspec_kw={"hspace":0.32,"wspace":0.12})
ocm=colors.ListedColormap(["#eef1f5","#2e8b57","#c0392b","#e0a41a"]); on=colors.BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
for row,sc in zip(axes,SCEN):
    srcs=sc["sources"]; hi=len(srcs)//2; te=srcs[hi]; tr=[s for i,s in enumerate(srcs) if i!=hi]
    m,mu,sd,grid,trf=train(sc,tr)
    data,times,cv=load_src(te);nt=len(times);k=int(0.7*nt); tn=times[k]/times[-1]; G=cv(k,grid)
    with torch.no_grad(): pr=m(torch.tensor(make_input(grid,tn,te["cond"]))[None]).numpy()[0,0]
    cnnP=np.clip(np.expm1(pr*sd+mu),0,None)
    best=None;bd=1e9
    for s,t,Gt in trf:
        dc=np.sum((np.array(s["cond"])-np.array(te["cond"]))**2)+(t-tn)**2
        if dc<bd:bd=dc;best=Gt
    P=0.5*(cnnP+best)
    Gg=grade(G,sc["bins"]);Pg=grade(P,sc["bins"]);Ghr=Gg>=HIRISK;Phr=Pg>=HIRISK
    ov=np.zeros_like(Gg);ov[Phr&Ghr]=1;ov[Phr&~Ghr]=2;ov[~Phr&Ghr]=3
    for ax,dat,cm,nm,ttl in [(row[0],Gg,GCMAP,GN,"정답 G(FDS)"),(row[1],Pg,GCMAP,GN,"예측 P(하이브리드)"),(row[2],ov,ocm,on,"매칭 TP·FP·FN")]:
        ax.imshow(dat.T,origin="lower",cmap=cm,norm=nm,aspect="auto");ax.set_xticks([]);ax.set_yticks([])
        if ax is row[0]: ax.set_ylabel(te["id"].split("-")[0],fontsize=12,fontweight="bold")
        ax.set_title(ttl,fontsize=9.5)
axes[0,0].legend(handles=[Patch(color=GCMAP.colors[k],label=GNAMES[k]) for k in range(4)],loc="upper center",bbox_to_anchor=(0.5,1.5),ncol=4,fontsize=8,frameon=False)
fig.suptitle("정성적 결과 — 미학습 조건의 하이브리드 예측 (시나리오별 held-out)",fontsize=13.5,fontweight="bold",y=0.99)
fig.savefig(B/"qualitative.png",dpi=130,bbox_inches="tight");print("saved qualitative.png")
