# -*- coding: utf-8 -*-
"""최종 방법 비교 — 보간/외삽 전 방법 + 외삽 held-out 비율 곡선. 논문 헤드라인."""
import os, json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p): _fm.fontManager.addfont(_p); plt.rcParams["font.family"]=_fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
B=Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
R=[json.loads(l) for l in open(B/"research_log.jsonl")]
def g(exp,cfg,key):
    for r in R:
        if r.get("exp")==exp and r.get("cfg")==cfg:
            try: return float(r.get(key))
            except: return np.nan
    return np.nan
M=[("평균장","BL-시간보간","mean","BL-조건외삽","mean"),
   ("최근접\n(retrieval)","BL-시간보간","nn","BL-조건외삽","nn"),
   ("CD-PICNN\n(물리)","물리시간보간","CD-PICNN","물리조건외삽","CD-PICNN"),
   ("격자 CNN","BL-시간보간","cnn","BL-조건외삽","cnn"),
   ("하이브리드\n(CNN+검색)★","HYB-시간보간","hybrid","HYB-조건외삽","hybrid")]
cols=["#b9c0cc","#6f8fb0","#1f8a9e","#c0392b","#1f3860"]
fig=plt.figure(figsize=(15,5.2)); gs=fig.add_gridspec(1,3,width_ratios=[1.1,1.1,0.8],wspace=0.28)
for gi,(ie,pe,title) in enumerate([(1,2,"시간보간 (미학습 시각)"),(3,4,"조건 외삽 (미학습 조건)")]):
    ax=fig.add_subplot(gs[0,gi]); x=np.arange(len(M))
    ious=[g(m[1] if gi==0 else m[3], m[2] if gi==0 else m[4],"iou") for m in M]
    precs=[g(m[1] if gi==0 else m[3], m[2] if gi==0 else m[4],"precision") for m in M]
    ax.bar(x,ious,0.62,color=cols)
    for xi,(io,pr) in enumerate(zip(ious,precs)):
        ax.text(xi,io+0.015,f"{io:.2f}",ha="center",fontsize=9.5,fontweight="bold")
        if not np.isnan(pr): ax.text(xi,0.03,f"P{pr:.2f}",ha="center",fontsize=7.5,color="#fff" if io>0.12 else "#333")
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in M],fontsize=8); ax.set_ylim(0,1); ax.set_ylabel("IoU")
    ax.grid(alpha=.3,axis="y"); ax.set_title(title,fontsize=12,fontweight="bold")
# 외삽 held-out 비율 곡선
ax=fig.add_subplot(gs[0,2])
fr=[("1/8",g("외삽비율","holdout_1/8","iou")),("1/4",g("외삽비율","holdout_1/4","iou")),("1/2",g("외삽비율","holdout_1/2","iou"))]
xs=[12.5,25,50]; ys=[f[1] for f in fr]
ax.plot(xs,ys,"-o",lw=2.4,ms=9,color="#c0392b")
for x,y in zip(xs,ys): ax.text(x,y+0.02,f"{y:.2f}",ha="center",fontsize=9.5,fontweight="bold")
ax.set_xlabel("held-out 조건 비율 (%)"); ax.set_ylabel("외삽 IoU"); ax.set_ylim(0.3,0.8); ax.grid(alpha=.3)
ax.set_title("외삽 vs 조건 밀도",fontsize=12,fontweight="bold")
fig.suptitle("복합재난 위험도장 예측 — 방법 비교 & 조건밀도 (동일 벤치마크·held-out)",fontsize=13.5,fontweight="bold")
fig.savefig(B/"methods_final.png",dpi=130,bbox_inches="tight"); print("saved methods_final.png")
