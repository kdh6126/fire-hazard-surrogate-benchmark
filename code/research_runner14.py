# -*- coding: utf-8 -*-
"""Adds two contribution items on the SAME corpus/protocols:
(1) per-condition win-rate (which model has the highest IoU, over 23 fire conds);
(2) CNN-retrieval DISAGREEMENT as a free spatial-uncertainty map: do the hybrid's
    boundary errors concentrate where the two branches disagree?
Saves per-condition IoU arrays too. No new experiments -- same models/splits."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surrogate import grade, metrics, HIRISK, load_src, SCEN
from train_cnn import make_input
from research_runner import make_cnn
torch.set_num_threads(4)
FAM={"tunnel":1,"warehouse":2}; D0=0.05; MODELS=("cnn","nn","hyb05","gated")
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
def run(sc,te_fr,m,mu,sd,grid,trf):
    per={}; unc=[]   # unc: per-instance (err_recall_by_disagree, disagree_precision, base_rate, ecount)
    for s,tn,G in te_fr:
        sid=s["id"]; per.setdefault(sid,{k:[] for k in MODELS})
        Ghr=grade(G,sc["bins"])>=HIRISK
        c=cpred(m,grid,tn,s["cond"],mu,sd);nn_,dist=npred(trf,s["cond"],tn)
        a=dist/(dist+D0)
        cm=grade(c,sc["bins"])>=HIRISK; nm=grade(nn_,sc["bins"])>=HIRISK
        preds={"cnn":c,"nn":nn_,"hyb05":0.5*(c+nn_),"gated":a*c+(1-a)*nn_}
        for k,Pp in preds.items():
            Phr=grade(Pp,sc["bins"])>=HIRISK
            _,_,_,p,r,io=metrics(Phr,Ghr); per[sid][k].append(io)
        # uncertainty: disagreement of the two branches vs hybrid error
        hm=grade(preds["hyb05"],sc["bins"])>=HIRISK
        Dmask=(cm!=nm); Emask=(hm!=Ghr)
        ec=int(Emask.sum()); dc=int(Dmask.sum()); tot=Emask.size
        if ec>0:
            rec=float((Emask&Dmask).sum())/ec           # errors caught by disagreement
            prec=float((Emask&Dmask).sum())/dc if dc>0 else 0.0
            base=ec/tot                                   # random flag rate
            unc.append((rec,prec,base,ec,dc/tot))
    return per,unc
OUT={"per_condition":{},"winrate":{},"uncertainty":{}}
t0=time.time()
allcond={p:{k:[] for k in MODELS} for p in ("interp","extrap")}   # (condname)->iou per model
condrows={p:[] for p in ("interp","extrap")}   # list of (condid, {model:iou})
UNC={p:[] for p in ("interp","extrap")}
for fam,idx in FAM.items():
    sc=SCEN[idx]; srcs=sc["sources"]
    # interp
    m,mu,sd,grid=train_cnn(sc,srcs); trf=frames(sc,srcs,0)[0]; te_fr=frames(sc,srcs,1)[0]
    per,unc=run(sc,te_fr,m,mu,sd,grid,trf)
    for sid,md in per.items():
        row={k:float(np.nanmean(md[k])) for k in MODELS}; condrows["interp"].append((sid,row))
        for k in MODELS: allcond["interp"][k].append(row[k])
    UNC["interp"]+=unc
    # extrap 4-fold
    for f in range(4):
        te=[s for i,s in enumerate(srcs) if i%4==f]; trc=[s for i,s in enumerate(srcs) if i%4!=f]
        if not te or len(trc)<3: continue
        m,mu,sd,grid=train_cnn(sc,trc); trf=frames(sc,trc,0)[0]; te_fr=frames(sc,te)[0]
        per,unc=run(sc,te_fr,m,mu,sd,grid,trf)
        for sid,md in per.items():
            row={k:float(np.nanmean(md[k])) for k in MODELS}; condrows["extrap"].append((sid,row))
            for k in MODELS: allcond["extrap"][k].append(row[k])
        UNC["extrap"]+=unc
    print(f"[{fam}] done",flush=True)
# win-rate: per condition, argmax model
NICE={"cnn":"CNN","nn":"Retrieval","hyb05":"Hybrid","gated":"Gated"}
for p in ("interp","extrap"):
    wins={k:0 for k in MODELS}; ties=0; nc=len(condrows[p])
    hyb_top=0  # hybrid is (strictly or tied) the max
    for sid,row in condrows[p]:
        mx=max(row.values()); winners=[k for k in MODELS if abs(row[k]-mx)<1e-9]
        for k in winners: wins[k]+=1.0/len(winners)
        if "hyb05" in winners: hyb_top+=1
    OUT["winrate"][p]={"n_conditions":nc,"hybrid_is_top_count":hyb_top,
                       "hybrid_top_frac":round(hyb_top/nc,3),
                       "share":{NICE[k]:round(wins[k],2) for k in MODELS}}
    # uncertainty aggregate
    U=np.array(UNC[p])  # rec,prec,base,ec,drate
    OUT["uncertainty"][p]={"n_instances_with_error":len(U),
        "err_recall_by_disagreement":[round(float(U[:,0].mean()),3),round(float(U[:,0].std()),3)],
        "disagreement_precision":[round(float(U[:,1].mean()),3),round(float(U[:,1].std()),3)],
        "random_flag_rate":round(float(U[:,2].mean()),3),
        "disagreement_area_frac":round(float(U[:,4].mean()),3),
        "lift_over_random":round(float((U[:,1].mean())/max(U[:,2].mean(),1e-9)),2)}
OUT["per_condition"]=condrows
OUT["meta"]={"minutes":round((time.time()-t0)/60,1)}
json.dump(OUT,open("validation/contrib_winrate_uncert.json","w"),ensure_ascii=False,indent=2)
for p in ("interp","extrap"):
    w=OUT["winrate"][p]; u=OUT["uncertainty"][p]
    print(f"[{p}] hybrid top in {w['hybrid_is_top_count']}/{w['n_conditions']} conds ({w['hybrid_top_frac']*100:.0f}%); "
          f"disagreement catches {u['err_recall_by_disagreement'][0]*100:.0f}% of hybrid errors, "
          f"precision {u['disagreement_precision'][0]:.2f} vs random {u['random_flag_rate']:.2f} (lift {u['lift_over_random']}x)")
print("saved validation/contrib_winrate_uncert.json in",OUT["meta"]["minutes"],"min")
