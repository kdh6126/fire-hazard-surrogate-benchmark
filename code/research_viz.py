# -*- coding: utf-8 -*-
"""자동 연구 결과 종합 그림 — 구조 스윕·학습곡선·해상도·모델요약."""
import os, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _p in ("/mnt/c/Windows/Fonts/malgun.ttf",):
    if os.path.exists(_p):
        _fm.fontManager.addfont(_p); plt.rcParams["font.family"] = _fm.FontProperties(fname=_p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
B = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
recs = [json.loads(l) for l in open(B/"research_log.jsonl") if l.strip()]
def get(exp): return [r for r in recs if r.get("exp") == exp and r.get("iou") not in ("", "ERR", None)]

fig = plt.figure(figsize=(14, 8.6)); gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24)
# (1) 구조 스윕
a = fig.add_subplot(gs[0, 0])
st = get("CNN구조")
for dp, mk in zip((3, 4, 5), ("o", "s", "^")):
    ws = [32, 64, 128]; ys = []
    for w in ws:
        m = [r for r in st if r["cfg"] == f"w{w}_d{dp}"]
        ys.append(float(m[0]["iou"]) if m else np.nan)
    a.plot(ws, ys, "-"+mk, lw=2, ms=8, label=f"depth {dp}")
a.set_xscale("log", base=2); a.set_xticks([32, 64, 128]); a.set_xticklabels([32, 64, 128])
a.set_xlabel("width (채널)"); a.set_ylabel("IoU (기저 격자)"); a.legend(fontsize=9); a.grid(alpha=.3)
a.set_title("CNN 구조 스윕 — width×depth", fontsize=12, fontweight="bold")
# (2) 학습곡선
a = fig.add_subplot(gs[0, 1])
lc = get("학습곡선"); nc = [int(r["cfg"].replace("cond", "")) for r in lc]; io = [float(r["iou"]) for r in lc]
order = np.argsort(nc); nc = np.array(nc)[order]; io = np.array(io)[order]
a.plot(nc, io, "-o", lw=2.2, ms=8, color="#1f8a9e")
for x, y in zip(nc, io): a.text(x, y+0.006, f"{y:.2f}", ha="center", fontsize=8.5)
a.set_xlabel("학습 조건 수"); a.set_ylabel("IoU"); a.grid(alpha=.3)
a.set_title("학습곡선 — 조건 수 (시간보간, ~20조건서 포화)", fontsize=12, fontweight="bold")
# (3) 해상도 강건성
a = fig.add_subplot(gs[1, 0])
rr = {r["cfg"].split("_")[1]: r for r in get("해상도강건성")}
sels = ["base", "multi", "fine"]; names = ["기저(학습)", "평균(base+fine)", "미학습(고해상)"]
ious = [float(rr[s]["iou"]) for s in sels if s in rr]; precs = [float(rr[s]["precision"]) for s in sels if s in rr]
x = np.arange(len(sels)); w = 0.38
a.bar(x-w/2, ious, w, label="IoU", color="#2e8b57"); a.bar(x+w/2, precs, w, label="Precision", color="#1f3860", alpha=.6)
for i, (v1, v2) in enumerate(zip(ious, precs)):
    a.text(i-w/2, v1+.012, f"{v1:.2f}", ha="center", fontsize=8.5); a.text(i+w/2, v2+.012, f"{v2:.2f}", ha="center", fontsize=8.5)
a.set_xticks(x); a.set_xticklabels(names, fontsize=9.5); a.set_ylim(0, 1); a.legend(fontsize=9); a.grid(alpha=.3, axis="y")
a.set_title("해상도 강건성 — 학습 해상도 vs 전이", fontsize=12, fontweight="bold")
# (4) 모델 요약
a = fig.add_subplot(gs[1, 1])
best = [r for r in get("CNN구조") if r["cfg"] == "w128_d5"]
ens = get("앙상블"); seed = [r for r in recs if r.get("exp") == "시드요약"]
labels = ["단일 w128d3\n(기저)", "앙상블 3모델\n(기저)"]
sv = [float(rr.get("base", {}).get("iou", 0)), float(ens[0]["iou"]) if ens else 0]
pv = [float(rr.get("base", {}).get("precision", 0)), float(ens[0]["precision"]) if ens else 0]
x = np.arange(2)
a.bar(x-w/2, sv, w, label="IoU", color="#c0392b"); a.bar(x+w/2, pv, w, label="Precision", color="#1f3860", alpha=.6)
for i, (v1, v2) in enumerate(zip(sv, pv)):
    a.text(i-w/2, v1+.012, f"{v1:.2f}", ha="center", fontsize=9, fontweight="bold"); a.text(i+w/2, v2+.012, f"{v2:.2f}", ha="center", fontsize=9)
a.set_xticks(x); a.set_xticklabels(labels, fontsize=9.5); a.set_ylim(0, 1); a.legend(fontsize=9); a.grid(alpha=.3, axis="y")
note = f"시드 안정성: IoU {seed[0]['iou']}" if seed else ""
a.set_title(f"최종 모델 (기저 해상도) — {note}", fontsize=12, fontweight="bold")
fig.suptitle("자동 연구 종합 — 격자 CNN 대체모델 (시간보간 held-out, 기저 해상도)", fontsize=14, fontweight="bold")
fig.savefig(B/"research_summary.png", dpi=130, bbox_inches="tight")
print("saved research_summary.png")
