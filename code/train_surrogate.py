# -*- coding: utf-8 -*-
"""CD-PINN 계열 좌표망 대체모델(공간 확장) — FDS 데이터로 실제 학습 후 예측을 P로 사용.
저장소 cdpinn.py(시간 t->T 좌표망)를 (x,y,t,조건)->위험량 공간 좌표망으로 확장.
시나리오별 surrogate 학습 → 조밀 시간스냅샷 × 다중 격자해상도로 수천 (P,G) 샘플 평가."""
from __future__ import annotations
import sys, csv, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iou_eval_all import coarsen, grade, metrics, miou, HIRISK
from fds_slice import read_slice

torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parent.parent
DKg = ROOT/"datasets/gasleak_bridge_fds/fds_decks"; DKt = ROOT/"datasets/tunnel_soundbarrier_fds/fds_decks"
DKc = ROOT/"datasets/coupang_icheon_fds/fds_decks"
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋"); OUT.mkdir(parents=True, exist_ok=True)
GAS_BINS=[10,50,100]; SMK_BINS=[0.5e-3,2e-3,5e-3]

# ---- 소스: (id, 파일, axis, 위험량변환, 등급, 조건특징(정규화)) ----
def gas_src():
    S=[]
    for i,mf in zip((1,2,3,4),(0.4,1.0,2.0,3.5)):
        for w in (0,2,4,6):
            S.append(dict(id=f"가스-파단{i}풍{w}", file=DKg/f"gasleak_bridge_f{i}_w{w}_1_1.sf",
                          conv=("lel",0.05), cond=[mf/3.5, w/6, 0.05/0.05]))
    for gid,lel,lab in [("gasleak_bridge",0.05,"메탄"),("gasleak_bridge_g_propane",0.021,"프로판"),("gasleak_bridge_g_hydrogen",0.04,"수소")]:
        S.append(dict(id=f"가스-{lab}", file=DKg/f"{gid}_1_1.sf", conv=("lel",lel), cond=[1.5/3.5,0.0,lel/0.05]))
    for mf,tag in [(0.7,"m07"),(2.7,"m27"),(1.3,"m13"),(2.4,"m24")]:      # 신규 중간 조건(격자 빈틈 보강)
        for w in (1,3,5):
            f=DKg/f"gasleak_bridge_{tag}_w{w}_1_1.sf"
            if f.exists(): S.append(dict(id=f"가스-{tag}w{w}", file=f, conv=("lel",0.05), cond=[mf/3.5,w/6,1.0]))
    return dict(scn="가스", sources=S, bins=GAS_BINS, grids=[(24,12),(32,16)])
def tun_src():
    S=[]
    base=[("w00",0,0),("w25",0,2.5),("w50",0,5),("e00",1,0),("e25",1,2.5),("e50",1,5)]
    new=[("w125",0,1.25),("w375",0,3.75),("e125",1,1.25),("e375",1,3.75),("w05",0,0.5),("e05",1,0.5)]   # 신규 중간 풍속
    for tid,ex,w in base+new:
        f=DKt/f"sgi_soundtunnel_{tid}_1_2.sf"
        if f.exists(): S.append(dict(id=f"터널-{tid}", file=f, conv=("id",1.0), cond=[ex,w/5]))
    return dict(scn="터널", sources=S, bins=SMK_BINS, grids=[(32,8),(40,10)])
def wh_src():
    S=[]
    combos=[("d_base",1,1,1),("d_supp",0.35,1,1),("d_noins",1,0,1),("d_low",1,1,0.5),("d_best",0.35,0,0.5),
            ("d_f6",0.35,0,1),("d_f7",0.35,1,0.5),("d_f8",1,0,0.5),
            ("d_l75a",1,1,0.75),("d_l75b",0.35,1,0.75),("d_l75c",1,0,0.75)]   # 2^3 팩토리얼 + 중간 적재
    for cid,su,ins,lo in combos:
        f=DKc/f"coupang_icheon_{cid}_1_2.sf"
        if f.exists(): S.append(dict(id=f"창고-{cid}", file=f, conv=("id",1.0), cond=[su,ins,lo]))
    return dict(scn="창고", sources=S, bins=SMK_BINS, grids=[(12,20),(16,26)])
SCEN=[gas_src(), tun_src(), wh_src()]


NFREQ = 6   # Fourier feature 주파수 수 (좌표망 고주파 표현력 향상)
_FREQS = (2.0 ** np.arange(NFREQ)) * np.pi


def encode(X):
    """raw [x,y,t,cond...] -> [x,y,t, sin/cos(2^k π·coord)×NFREQ, cond...]."""
    coords = X[:, :3]; cond = X[:, 3:]
    parts = [coords]
    for f in _FREQS:
        parts.append(np.sin(f * coords)); parts.append(np.cos(f * coords))
    parts.append(cond)
    return np.concatenate(parts, axis=1).astype(np.float32)


class PINN(nn.Module):   # 좌표망(Fourier feature): 인코딩입력 -> 위험량(표준화 log)
    def __init__(self, nin, hid=128, depth=5):
        super().__init__()
        L=[nn.Linear(nin,hid), nn.Tanh()]
        for _ in range(depth-1): L+=[nn.Linear(hid,hid), nn.Tanh()]
        L+=[nn.Linear(hid,1)]
        self.net=nn.Sequential(*L)
    def forward(self,x): return self.net(x)


def field_at(data, k):
    return data[k,:,0,:]   # 모든 소스 axis=xz


def load_src(src):
    d=read_slice(src["file"]); data=d["data"]; times=np.array(d["times"])
    kind,p=src["conv"]
    def coarse_val(k, grid):
        F=field_at(data,k); V=F/p*100.0 if kind=="lel" else F
        return coarsen(V,*grid)
    return data, times, coarse_val


def build_train(sc):
    """학습 frame(짝수 인덱스)에서 (x,y,t,cond)->log위험량 샘플 수집. base_grid 사용."""
    grid=sc["grids"][0]; X=[]; Y=[]
    meta=[]
    for src in sc["sources"]:
        data,times,cv=load_src(src); nt=len(times)
        k0=int(0.3*nt); ks=[k for k in range(k0,nt) if k%2==0]     # 학습=짝수 frame
        for k in ks:
            G=cv(k,grid)
            gx,gy=grid; xs=(np.arange(gx)+.5)/gx; ys=(np.arange(gy)+.5)/gy
            xx,yy=np.meshgrid(xs,ys,indexing="ij")
            tn=times[k]/times[-1]
            feat=np.stack([xx.ravel(),yy.ravel(),np.full(gx*gy,tn)],1)
            feat=np.concatenate([feat, np.tile(src["cond"],(gx*gy,1))],1)
            X.append(feat); Y.append(np.log1p(np.clip(G.ravel(),0,None)))
        meta.append(src)
    X=encode(np.concatenate(X)); Y=np.concatenate(Y)
    mu,sd=Y.mean(),Y.std()+1e-8
    return X.astype(np.float32),((Y-mu)/sd).astype(np.float32),mu,sd


def train_model(X,Y,nin,epochs=200):
    m=PINN(nin); opt=torch.optim.Adam(m.parameters(),1e-3); lossf=nn.MSELoss()
    Xt=torch.tensor(X); Yt=torch.tensor(Y).unsqueeze(1); n=len(X); bs=8192
    for ep in range(epochs):
        idx=torch.randperm(n)
        for b in range(0,n,bs):
            j=idx[b:b+bs]; opt.zero_grad(); l=lossf(m(Xt[j]),Yt[j]); l.backward(); opt.step()
    return m


def predict_field(m, grid, tn, cond, mu, sd):
    gx,gy=grid; xs=(np.arange(gx)+.5)/gx; ys=(np.arange(gy)+.5)/gy
    xx,yy=np.meshgrid(xs,ys,indexing="ij")
    feat=np.stack([xx.ravel(),yy.ravel(),np.full(gx*gy,tn)],1)
    feat=encode(np.concatenate([feat,np.tile(cond,(gx*gy,1))],1))
    with torch.no_grad(): pr=m(torch.tensor(feat)).numpy().ravel()
    val=np.expm1(pr*sd+mu); return np.clip(val,0,None).reshape(gx,gy)


def main():
    manifest=[["sample_id","scenario","source","timestep_s","grid","split","precision","recall","iou","mIoU","TP","FP","FN"]]
    store={s["scn"]:{"G":[],"P":[]} for s in SCEN}; sid=0; t0=time.time()
    for sc in SCEN:
        Xtr,Ytr,mu,sd=build_train(sc); nin=Xtr.shape[1]
        print(f"[{sc['scn']}] 학습샘플 {len(Xtr):,} · 입력차원 {nin}(Fourier) … 학습중", flush=True)
        m=train_model(Xtr,Ytr,nin)
        # 평가: 조밀 frame(전체) × 다중 격자, 홀수=held-out
        for src in sc["sources"]:
            data,times,cv=load_src(src); nt=len(times); k0=int(0.3*nt)
            for k in range(k0,nt):
                split="test" if k%2==1 else "train"
                for grid in sc["grids"]:
                    G=cv(k,grid); Gg=grade(G,sc["bins"]); G_hr=Gg>=HIRISK
                    P=predict_field(m,grid,times[k]/times[-1],src["cond"],mu,sd)
                    Pg=grade(P,sc["bins"]); P_hr=Pg>=HIRISK
                    TP,FP,FN,pr,rc,io=metrics(P_hr,G_hr); mi,_=miou(Pg,Gg)
                    manifest.append([sid,sc["scn"],src["id"],f"{times[k]:.0f}",f"{grid[0]}x{grid[1]}",split,
                                     round(pr,4),round(rc,4),round(io,4),round(mi,4),TP,FP,FN])
                    if grid==sc["grids"][0] and len(store[sc["scn"]]["G"])<60:
                        store[sc["scn"]]["G"].append(Gg.astype(np.int8)); store[sc["scn"]]["P"].append(Pg.astype(np.int8))
                    sid+=1
        print(f"  누적 샘플 {sid:,} · {time.time()-t0:.0f}s", flush=True)
    with open(OUT/"manifest_pinn.csv","w",newline="") as f: csv.writer(f).writerows(manifest)
    npz={}
    for s in store:
        if store[s]["G"]:
            npz[f"{s}_G"]=np.stack(store[s]["G"]); npz[f"{s}_P"]=np.stack(store[s]["P"])
    np.savez_compressed(OUT/"grids_pinn.npz",**npz)
    # 집계 (test split 기준 + 전체)
    rows=manifest[1:]; H=manifest[0]
    def arr(name,mask=None):
        v=np.array([r[H.index(name)] for r in rows],float) if name in ("precision","recall","iou","mIoU") else np.array([r[H.index(name)] for r in rows])
        return v
    scn=np.array([r[H.index("scenario")] for r in rows]); split=np.array([r[H.index("split")] for r in rows])
    iou=arr("iou"); prec=arr("precision"); mio=arr("mIoU")
    def agg(mask):
        return dict(n=int(mask.sum()),precision=round(float(np.nanmean(prec[mask])),4),
                    iou=round(float(np.nanmean(iou[mask])),4),iou_std=round(float(np.nanstd(iou[mask])),4),
                    mIoU=round(float(np.nanmean(mio[mask])),4))
    te=split=="test"
    summary=dict(n_samples=len(rows), model="CD-PINN 계열 좌표망 대체모델(공간, torch)",
                 overall=agg(np.ones(len(rows),bool)), test_only=agg(te),
                 per_scenario_test={s:agg((scn==s)&te) for s in ("가스","터널","창고")},
                 per_scenario_all={s:agg(scn==s) for s in ("가스","터널","창고")})
    json.dump(summary,open(OUT/"dataset_pinn_summary.json","w"),ensure_ascii=False,indent=2)
    print("총 샘플",len(rows),"| test-only:",summary["test_only"])
    print("per-scenario(test):",json.dumps(summary["per_scenario_test"],ensure_ascii=False))
    print("저장: manifest_pinn.csv, grids_pinn.npz, dataset_pinn_summary.json")
    return summary


if __name__=="__main__":
    main()
