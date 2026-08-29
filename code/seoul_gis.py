# -*- coding: utf-8 -*-
"""실제 GIS 서울 복합재난 상황판 — 근사 서울 경계·한강·실제 구 위치에 재난 배치."""
import os, sys, json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm, colors
from matplotlib.patches import Patch, Polygon as MPoly
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p): _fm.fontManager.addfont(_p); plt.rcParams["font.family"]=_fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
sys.path.insert(0,"code"); from fds_slice import read_slice
DKg=Path("datasets/gasleak_bridge_fds/fds_decks"); DKt=Path("datasets/tunnel_soundbarrier_fds/fds_decks"); DKc=Path("datasets/coupang_icheon_fds/fds_decks")
OUT=Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
GCMAP=colors.ListedColormap(["#eef3f8","#f7d774","#e8833a","#b5223a"]); GN=colors.BoundaryNorm([-.5,.5,1.5,2.5,3.5],4); GNAMES=["안전","주의","위험","심각"]
# 근사 서울 경계(위경도 대략 → 정규화), 한강 경로
SEOUL=[(126.76,37.55),(126.83,37.58),(126.90,37.60),(126.97,37.63),(127.05,37.69),(127.14,37.66),(127.18,37.58),(127.15,37.50),(127.08,37.45),(126.98,37.44),(126.88,37.46),(126.80,37.48),(126.76,37.55)]
HAN=[(126.78,37.57),(126.88,37.55),(126.96,37.52),(127.02,37.53),(127.10,37.52),(127.17,37.55)]
# 실제 구/위치에 재난 배치 (라벨, 위경도, 시나리오, 조건파일, 슬라이스)
SPOTS=[("가스누출 A · 마포(도심)",126.90,37.55,"가스",DKg/"gasleak_bridge_1_1.sf","xz",0.05),
       ("가스누출 B · 강남",127.05,37.50,"가스",DKg/"gasleak_bridge_g_propane_1_1.sf","xz",0.021),
       ("터널화재 · 외곽순환(북부)",127.06,37.66,"터널",DKt/"sgi_soundtunnel_w00_1_2.sf","xz",None),
       ("물류창고 · 김포방면(서부)",126.81,37.52,"창고",DKc/"coupang_icheon_d_base_1_2.sf","xz",None)]
def lonlat(lon,lat,W,H):
    xs=[p[0] for p in SEOUL]; ys=[p[1] for p in SEOUL]
    x=(lon-min(xs))/(max(xs)-min(xs))*(W-6)+3; y=(lat-min(ys))/(max(ys)-min(ys))*(H-6)+3
    return x,y
def blob(path,axis,lel):
    if not path.exists(): return None
    s=read_slice(path); D=s["data"][:,:,0,:] if s["data"].shape[2]==1 else s["data"][:,:,:,0]; F=D[int(0.8*len(D))]
    from scipy.ndimage import zoom
    if lel: V=F/lel*100; bins=[10,50,100]
    else: V=F; bins=[0.5e-3,2e-3,5e-3]
    g=np.zeros_like(V,dtype=int)
    for b in bins: g+=(V>=b).astype(int)
    z=zoom(g.astype(float),(7/g.shape[0],7/g.shape[1]),order=0)
    return np.clip(np.round(z),0,3).astype(int)
W,H=48,42
fig,ax=plt.subplots(figsize=(12,10.5))
# 경계·한강
poly=[lonlat(lo,la,W,H) for lo,la in SEOUL]; ax.add_patch(MPoly(poly,closed=True,fc="#f4f7fb",ec="#5a6b85",lw=2))
hx=[lonlat(lo,la,W,H) for lo,la in HAN]; ax.plot([p[0] for p in hx],[p[1] for p in hx],color="#3b7fd4",lw=6,alpha=0.55,solid_capstyle="round")
ax.text(hx[2][0],hx[2][1]-1.6,"한강",fontsize=12,color="#2a6cc0",style="italic",fontweight="bold")
col={"가스":"#1f8a9e","터널":"#c0392b","창고":"#dd7b1a"}
for lab,lo,la,scn,path,axis,lel in SPOTS:
    cx,cy=lonlat(lo,la,W,H); b=blob(path,axis,lel)
    if b is not None:
        sh,sw=b.shape
        ax.imshow(b,origin="lower",cmap=GCMAP,norm=GN,extent=[cx-sw/2,cx+sw/2,cy-sh/2,cy+sh/2],alpha=0.92,zorder=3)
    ax.plot(cx,cy,"o",ms=9,color=col[scn],mec="#111",mew=1.2,zorder=4)
    ax.annotate(lab,(cx,cy),xytext=(cx,cy+5),fontsize=10,fontweight="bold",ha="center",color="#111",
                bbox=dict(boxstyle="round,pad=0.25",fc="#fff",ec=col[scn],alpha=0.9),zorder=5)
ax.legend(handles=[Patch(color=GCMAP.colors[i],label=GNAMES[i]) for i in range(4)],loc="lower center",bbox_to_anchor=(0.5,-0.06),ncol=4,fontsize=11,frameon=False)
ax.set_xlim(0,W);ax.set_ylim(0,H);ax.set_xticks([]);ax.set_yticks([]);ax.set_aspect("equal")
ax.set_title("서울시 복합재난 위험 상황판 — GIS 격자 위 재난 위험도장 표출\n(근사 서울 경계·한강, 실제 구 위치 배치)",fontsize=14,fontweight="bold")
fig.savefig(OUT/"seoul_gis.png",dpi=130,bbox_inches="tight");print("saved seoul_gis.png")
