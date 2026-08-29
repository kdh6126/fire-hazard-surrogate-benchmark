# -*- coding: utf-8 -*-
"""학습 대체모델(CD-PINN 계열) 결과 시각화: 일반화(train vs test)·분포·자리표시자 대비."""
import os, csv, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
rows = list(csv.reader(open(OUT/"manifest_pinn.csv"))); H = rows[0]; D = rows[1:]
def c(n): return np.array([r[H.index(n)] for r in D])
scn = c("scenario"); split = c("split"); iou = c("iou").astype(float); prec = c("precision").astype(float)
v1 = json.load(open(OUT/"dataset_pinn_summary_v1.json"))          # 기본 좌표망(30)
v2 = json.load(open(OUT/"dataset_pinn_summary_v2_30cond.json"))   # +Fourier(30)
pn = json.load(open(OUT/"dataset_pinn_summary.json"))             # +FDS확장(43)
col = {"가스":"#1f8a9e","터널":"#c0392b","창고":"#dd7b1a"}; scns = ["가스","터널","창고"]

fig = plt.figure(figsize=(14, 8.4)); gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.24)
# (1) train vs test IoU per scenario (일반화)
a = fig.add_subplot(gs[0, 0]); x = np.arange(len(scns)); wd = 0.35
tr = [np.nanmean(iou[(scn==s)&(split=="train")]) for s in scns]
te = [np.nanmean(iou[(scn==s)&(split=="test")]) for s in scns]
a.bar(x-wd/2, tr, wd, label="train frame", color=[col[s] for s in scns], alpha=0.5)
a.bar(x+wd/2, te, wd, label="test(held-out)", color=[col[s] for s in scns])
for xi,(t1,t2) in enumerate(zip(tr,te)):
    a.text(xi-wd/2,t1+.02,f"{t1:.2f}",ha="center",fontsize=8.5); a.text(xi+wd/2,t2+.02,f"{t2:.2f}",ha="center",fontsize=8.5,fontweight="bold")
a.set_xticks(x); a.set_xticklabels(scns); a.set_ylim(0,1); a.set_ylabel("IoU"); a.legend(fontsize=9); a.grid(alpha=.3,axis="y")
a.set_title("일반화 — 학습 frame vs held-out frame IoU", fontsize=12, fontweight="bold")
# (2) test IoU 분포(바이올린)
a = fig.add_subplot(gs[0, 1]); groups=[iou[(scn==s)&(split=="test")] for s in scns]+[iou[split=="test"]]
vp=a.violinplot(groups,showmeans=True)
for i,b in enumerate(vp["bodies"]): b.set_facecolor(list(col.values())[i] if i<3 else "#1f3860"); b.set_alpha(.6)
a.set_xticks(range(1,5)); a.set_xticklabels(["가스","터널","창고","전체"]); a.set_ylim(0,1.05); a.set_ylabel("IoU (test)")
for i,g in enumerate(groups,1): a.text(i,np.nanmean(g)+.03,f"{np.nanmean(g):.2f}",ha="center",fontsize=9.5,fontweight="bold")
a.grid(alpha=.3,axis="y"); a.set_title("학습모델 held-out IoU 분포 (n=1,530)", fontsize=12, fontweight="bold")
# (3) 개선 경로 (기본30 → Fourier30 → FDS확장43), held-out IoU/mIoU
a = fig.add_subplot(gs[1, 0]); stages=["기본\n좌표망(30)","+Fourier\n(30)","+FDS확장\n(43)"]; xx=np.arange(3)
iouv=[v1["test_only"]["iou"],v2["test_only"]["iou"],pn["test_only"]["iou"]]
miov=[v1["test_only"]["mIoU"],v2["test_only"]["mIoU"],pn["test_only"]["mIoU"]]
a.plot(xx,iouv,"-o",color="#2e8b57",lw=2.2,label="IoU"); a.plot(xx,miov,"-s",color="#7a5ea5",lw=2,label="mIoU")
for xi,(a1,a2) in enumerate(zip(iouv,miov)):
    a.text(xi,a1+.03,f"{a1:.2f}",ha="center",fontsize=9.5,fontweight="bold",color="#2e8b57")
    a.text(xi,a2-.05,f"{a2:.2f}",ha="center",fontsize=8.5,color="#7a5ea5")
a.set_xticks(xx); a.set_xticklabels(stages,fontsize=9); a.set_ylim(0.3,0.75); a.legend(fontsize=9); a.grid(alpha=.3,axis="y")
a.set_title("개선 경로 — 표현력(Fourier) → 데이터(FDS확장)", fontsize=12, fontweight="bold")
# (4) 격자해상도별 IoU (test)
a = fig.add_subplot(gs[1, 1]); grid=c("grid")
gu=sorted(set(grid[split=="test"]), key=lambda g:int(g.split("x")[0]))
gi=[np.nanmean(iou[(grid==g)&(split=="test")]) for g in gu]
a.bar(range(len(gu)),gi,color="#4a5a86",alpha=.85)
for i,v in enumerate(gi): a.text(i,v+.02,f"{v:.2f}",ha="center",fontsize=8.5)
a.set_xticks(range(len(gu))); a.set_xticklabels(gu,rotation=30,ha="right",fontsize=8); a.set_ylim(0,1); a.set_ylabel("IoU(test)")
a.grid(alpha=.3,axis="y"); a.set_title("격자 해상도별 IoU (해상도 민감도)", fontsize=12, fontweight="bold")
fig.suptitle("CD-PINN 계열 학습 대체모델 — 실제 예측 성능 (3,108 샘플: 30조건 × 조밀 시간 × 2 해상도)",
             fontsize=13.5, fontweight="bold")
fig.savefig(OUT/"pinn_result.png", dpi=130, bbox_inches="tight")
print("saved", OUT/"pinn_result.png")
