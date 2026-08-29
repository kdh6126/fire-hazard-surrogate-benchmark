# -*- coding: utf-8 -*-
"""CO 독성 확장 — CO 위험등급(ppm) 지도 + CNN CO 예측 벤치마크(시간 held-out)."""
import os, sys, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm, colors
from matplotlib.patches import Patch
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p): _fm.fontManager.addfont(_p); plt.rcParams["font.family"]=_fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
sys.path.insert(0,"code")
from fds_slice import read_slice
from train_cnn import make_input
from research_runner import make_cnn
DKt=Path("datasets/tunnel_soundbarrier_fds/fds_decks"); DKc=Path("datasets/coupang_icheon_fds/fds_decks")
OUT=Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
# CO 독성 등급 (vol fraction; ppm=vf*1e6): 안전<200 / 주의200-800 / 위험800-3000 / 심각>3000 ppm
CO_BINS=[200e-6, 800e-6, 3000e-6]; GNAMES=["안전","주의","위험","심각"]
GCMAP=colors.ListedColormap(["#e9eef5","#f7d774","#e8833a","#b5223a"]); GN=colors.BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
# CO 슬라이스 = _1_6 (둘 다 x-z 단면)
TUN=[("w00","제연실패·0"),("w25","제연실패·2.5"),("w50","제연실패·5"),("e00","제연작동·0"),("e25","제연작동·2.5"),("e50","제연작동·5")]
WH=[("d_base","기준"),("d_supp","진화성공"),("d_noins","단열재無"),("d_low","저밀도"),("d_best","복합최선")]
GRID={"터널":(32,8),"창고":(12,20)}
def cofile(scn,cid): return (DKt/f"sgi_soundtunnel_{cid}_1_6.sf") if scn=="터널" else (DKc/f"coupang_icheon_{cid}_1_6.sf")
def coarsen(f,gx,gy):
    xs=np.array_split(np.arange(f.shape[0]),gx);ys=np.array_split(np.arange(f.shape[1]),gy)
    return np.array([[f[np.ix_(xi,yj)].mean() for yj in ys] for xi in xs])
def grade(v,bins):
    g=np.zeros_like(v,dtype=int)
    for b in bins: g+=(v>=b).astype(int)
    return g
def field(scn,cid,k):
    d=read_slice(cofile(scn,cid))["data"]; return d[:,:,0,:] if d.shape[2]==1 else d[:,:,:,0], read_slice(cofile(scn,cid))["times"]
def load_all(scn,conds):
    out=[]
    for cid,lab in conds:
        p=cofile(scn,cid)
        if not p.exists(): continue
        s=read_slice(p); D=s["data"][:,:,0,:] if s["data"].shape[2]==1 else s["data"][:,:,:,0]; ts=s["times"]
        out.append((cid,lab,D,ts))
    return out
def maxppm(D): return float(D.max())*1e6
# 1) CO 위험지도 (터널 w00, 창고 d_base 대표)
def hazmap():
    fig,axes=plt.subplots(2,1,figsize=(11,6),gridspec_kw={"hspace":0.4})
    for ax,(scn,cid,lab) in zip(axes,[("터널","w00","제연실패·무풍"),("창고","d_base","기준")]):
        p=cofile(scn,cid)
        if not p.exists(): ax.set_axis_off(); continue
        s=read_slice(p);D=(s["data"][:,:,0,:] if s["data"].shape[2]==1 else s["data"][:,:,:,0]);ts=s["times"]
        k=int(0.85*len(ts)); F=D[k].transpose(1,0)*1e6  # ppm, (nz,nx)
        g=np.zeros_like(F,dtype=int)
        for b in [200,800,3000]: g+=(F>=b).astype(int)
        ax.imshow(g,origin="lower",cmap=GCMAP,norm=GN,aspect="auto")
        ax.set_title(f"{scn} {lab} — CO 독성 등급 (t={ts[k]:.0f}s, 최대 {F.max():.0f} ppm)",fontsize=11,fontweight="bold")
        ax.set_xticks([]);ax.set_yticks([])
    axes[0].legend(handles=[Patch(color=GCMAP.colors[i],label=f"{GNAMES[i]}") for i in range(4)],loc="upper center",bbox_to_anchor=(0.5,1.5),ncol=4,fontsize=9,frameon=False)
    fig.suptitle("CO 독성 위험지도 — 화재의 실제 주 사망요인 (안전<200 / 주의 / 위험 / 심각>3000 ppm)",fontsize=13,fontweight="bold")
    fig.savefig(OUT/"co_hazmap.png",dpi=130,bbox_inches="tight");print("saved co_hazmap.png")
# 2) CNN CO 예측 벤치마크
def bench():
    from train_surrogate import metrics as MET, miou as MIOU
    res={}
    for scn,conds in [("터널",TUN),("창고",WH)]:
        data=load_all(scn,conds); gx,gy=GRID[scn]
        if len(data)<2: continue
        # 학습 frame(짝수)·조건특징 없음→시각만; 조건은 인덱스 원핫 대체(간단히 조건평균 CO 예측)
        X=[];Y=[]
        for ci,(cid,lab,D,ts) in enumerate(data):
            k0=int(0.3*len(ts))
            for k in range(k0,len(ts)):
                if k%2!=0: continue
                G=coarsen(D[k],gx,gy)
                cond=[ci/len(data)]  # 조건 인덱스 특징
                X.append(make_input((gx,gy),ts[k]/ts[-1],cond)); Y.append(np.log1p(np.clip(G,0,None)*1e6)[None])
        X=np.stack(X).astype(np.float32);Y=np.stack(Y).astype(np.float32);mu=float(Y.mean());sd=float(Y.std())+1e-8
        m=make_cnn(X.shape[1],64,4,False);opt=torch.optim.Adam(m.parameters(),2e-3);lf=nn.MSELoss()
        Xt=torch.tensor(X);Yt=torch.tensor((Y-mu)/sd);n=len(X);bs=64
        for ep in range(250):
            idx=torch.randperm(n)
            for b in range(0,n,bs):
                j=idx[b:b+bs];opt.zero_grad();lf(m(Xt[j]),Yt[j]).backward();opt.step()
        P=[];I=[]
        for ci,(cid,lab,D,ts) in enumerate(data):
            k0=int(0.3*len(ts))
            for k in range(k0,len(ts)):
                if k%2!=1: continue
                G=coarsen(D[k],gx,gy);Gg=grade(G,CO_BINS);Ghr=Gg>=2
                with torch.no_grad(): pr=m(torch.tensor(make_input((gx,gy),ts[k]/ts[-1],[ci/len(data)]))[None]).numpy()[0,0]
                Pp=np.clip(np.expm1(pr*sd+mu),0,None)/1e6;Pg=grade(Pp,CO_BINS);Phr=Pg>=2
                _,_,_,p,r,io=MET(Phr,Ghr);P.append(p);I.append(io)
        res[scn]={"n":len(I),"precision":round(float(np.nanmean(P)),3),"iou":round(float(np.nanmean(I)),3),
                  "max_ppm":round(max(maxppm(D) for _,_,D,_ in data),0)}
    json.dump(res,open(OUT/"co_summary.json","w"),ensure_ascii=False,indent=2)
    print("CO 벤치마크:",json.dumps(res,ensure_ascii=False))
if __name__=="__main__":
    hazmap(); bench()
