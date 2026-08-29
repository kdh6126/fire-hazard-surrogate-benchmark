# -*- coding: utf-8 -*-
"""평가 결과 발표 페이지(HTML) 생성 — 대규모 데이터셋 + 대표 인스턴스 + 서울 복합맵."""
import base64, json
from pathlib import Path
FE = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가시범")
FD = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/평가데이터셋")
OUTHTML = Path("/tmp/claude-1000/-mnt-c-ubuntu-PINN-CODEX/4757d39a-4d03-4cb7-a54a-4260b47b764e/scratchpad/iou_all_report.html")


def b64(p):
    return "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()


rep = json.load(open(FE / "iou_all_results.json"))
ds = json.load(open(FD / "dataset_summary.json"))
pn = json.load(open(FD / "dataset_pinn_summary.json"))
cnn = json.load(open(FD / "dataset_cnn_summary.json"))
cdp = json.load(open(FD / "dataset_cdpinn_summary.json"))
se = rep["seoul_composite"]; dm = ds["macro"]; dps = ds["per_scenario"]
pt = pn["test_only"]; pnps = pn["per_scenario_test"]
best = cnn["test_only"]        # 최고 모델(격자 CNN)
cmp_rows = "".join(
    f"<tr><td>{n}</td><td>{d['test_only']['precision']:.2f}</td><td><b>{d['test_only']['iou']:.2f}</b></td>"
    f"<td>{d['test_only']['mIoU']:.2f}</td></tr>"
    for n, d in [("좌표-PINN(Fourier)", pn), ("격자 CNN ★", cnn), ("공간 CD-PINN(물리항)", cdp)])
sc = {"가스": "#1f8a9e", "터널": "#c0392b", "창고": "#dd7b1a"}
ds_rows = "".join(
    f"<tr><td><span class='pill' style='background:{sc[s]}'></span>{s}</td><td>{dps[s]['n']}</td>"
    f"<td>{dps[s]['precision']:.2f}</td><td><b>{dps[s]['iou']:.2f}</b> ±{dps[s]['iou_std']:.2f}</td>"
    f"<td>{dps[s]['mIoU']:.2f}</td></tr>" for s in ["가스", "터널", "창고"])
rep_scn = rep["per_scenario"]
rep_rows = "".join(
    f"<tr><td><span class='pill' style='background:{sc[s]}'></span>{s} ({rep_scn[s]['n']})</td>"
    f"<td>{rep_scn[s]['precision']:.2f}</td><td><b>{rep_scn[s]['iou']:.2f}</b></td><td>{rep_scn[s]['mIoU']:.2f}</td></tr>"
    for s in ["가스", "터널", "창고"])
pn_rows = "".join(
    f"<tr><td><span class='pill' style='background:{sc[s]}'></span>{s}</td><td>{pnps[s]['n']}</td>"
    f"<td>{pnps[s]['precision']:.2f}</td><td><b>{pnps[s]['iou']:.2f}</b> ±{pnps[s]['iou_std']:.2f}</td>"
    f"<td>{pnps[s]['mIoU']:.2f}</td></tr>" for s in ["가스", "터널", "창고"])

CSS = '''
:root{--bg:#eef1f5;--panel:#fff;--ink:#1a2130;--muted:#5c6779;--line:#d7dce4;--navy:#1f3860;--gas:#1f8a9e;}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0d1017;--panel:#161c27;--ink:#e7ecf5;--muted:#97a2b5;--line:#2a3345;--navy:#7ea6df;--gas:#4fc7db;}}
:root[data-theme="dark"]{--bg:#0d1017;--panel:#161c27;--ink:#e7ecf5;--muted:#97a2b5;--line:#2a3345;--navy:#7ea6df;--gas:#4fc7db;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:"Noto Sans KR",system-ui,sans-serif;line-height:1.6}
.wrap{max-width:1060px;margin:0 auto;padding:38px 22px 60px}
.kick{font-family:"IBM Plex Mono",monospace;font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--gas);font-weight:600}
h1{font-size:30px;font-weight:800;margin:8px 0 4px}.sub{color:var(--muted);font-size:15px;margin-bottom:24px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 14px;text-align:center}
.card .v{font-family:"IBM Plex Mono",monospace;font-size:30px;font-weight:600;color:var(--navy)}
.card .l{font-size:12px;color:var(--muted);margin-top:4px}.card.hl{border-color:var(--gas)}.card.hl .v{color:var(--gas)}
figure{margin:18px 0;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
figure img{width:100%;border-radius:6px}figcaption{font-size:12.5px;color:var(--muted);margin-top:8px;text-align:center}
h2{font-size:18px;font-weight:700;margin:32px 0 10px;padding-left:11px;border-left:4px solid var(--gas)}
p,li{font-size:14.5px}.muted{color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0;font-variant-numeric:tabular-nums}
th{background:var(--navy);color:#fff;padding:7px 9px;text-align:left;font-size:12px}td{padding:6px 9px;border-bottom:1px solid var(--line)}
tr:nth-child(even) td{background:color-mix(in srgb,var(--bg) 60%,var(--panel))}
.pill{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;vertical-align:middle}
.flow{font-family:"IBM Plex Mono",monospace;font-size:12.5px;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;overflow-x:auto}
.note{background:color-mix(in srgb,var(--gas) 8%,var(--panel));border:1px solid color-mix(in srgb,var(--gas) 30%,var(--line));border-radius:10px;padding:12px 16px;font-size:13.5px;margin:16px 0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:720px){.two,.cards{grid-template-columns:1fr 1fr}}
'''

HTML = f'''<title>복합재난 예측 정확도 평가</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<div class="kick">성능지표 #6 · 복합재난 피해예측 정확도 · 대체모델 비교</div>
<h1>복합재난 예측 정확도 평가</h1>
<div class="sub">FDS 정답(G) vs 대체모델 예측(P) — 54 재난조건 × 조밀 시간스냅샷 × 2 격자해상도 = <b>{cnn.get('n_samples',0):,} 샘플</b>. <b>최고 모델 = 격자 CNN</b>(held-out)</div>
<div class="cards">
<div class="card hl"><div class="v">{best['precision']:.2f}</div><div class="l">Precision (CNN, 최고)</div></div>
<div class="card"><div class="v">{best['iou']:.2f}</div><div class="l">IoU (CNN)</div></div>
<div class="card"><div class="v">{best['mIoU']:.2f}</div><div class="l">mIoU (CNN)</div></div>
<div class="card"><div class="v">{cnn.get('n_samples',0):,}</div><div class="l">격자 샘플 (test {best['n']:,})</div></div>
</div>

<h2>대체모델 비교 — 좌표-PINN vs 격자 CNN vs 공간 CD-PINN</h2>
<figure><img src="{b64(FD/'model_compare.png')}"/>
<figcaption>동일 데이터·동일 held-out 분할 3자 비교. 전체 지표 + 시나리오별 IoU.</figcaption></figure>
<div class="two">
<div><table><tr><th>모델</th><th>Precision</th><th>IoU</th><th>mIoU</th></tr>{cmp_rows}</table></div>
<div class="note" style="margin-top:12px"><b>결론</b><br>· <b>격자 CNN이 최고</b>(공간 합성곱이 연기·플룸 구조 학습) — 좌표-MLP plateau 돌파.<br>· 공간 CD-PINN(물리항)은 정확도는 낮으나 <b>물리계수를 해석가능</b>하게 학습(터널 종방향 이류 v≈−1.08, 창고 부력 상승 v≈+1.26).<br>· 물리항의 이득은 정확도보다 <b>해석성·조건 외삽</b>에 있을 것으로 판단(향후 과제).</div>
</div>

<h2>정확도 스케일링 스터디 — 지렛대별 held-out 성능</h2>
<figure><img src="{b64(FD/'scaling_study.png')}"/>
<figcaption>표현력(Fourier)·데이터(FDS확장)·용량(hidden) 지렛대별 held-out 정확도. Fourier에서 도약(IoU 0.51→0.59) 후 데이터·용량 추가로도 <b>plateau(~0.67 Precision·~0.57 IoU)</b> 수렴 — 좌표-MLP 방식의 일반화 한계.</figcaption></figure>
<div class="note"><b>성능지표 #6(Precision) 정확도 ≈ 0.67</b> (전체 macro). 시나리오별 가스 0.71 · 터널 0.67 · 창고 0.60. 보조 IoU 0.57 · mIoU 0.55. 더 높이려면 좌표-MLP가 아닌 <b>격자 기반 CNN/U-Net</b> 또는 물리항(PINN residual) 등 구조 변경이 필요.</div>

<h2>최종 방법 비교 — 벤치마크 헤드라인</h2>
<figure><img src="{b64(FD/'methods_final.png')}"/>
<figcaption>동일 벤치마크·held-out에서 방법별 정확도. 시간보간(미학습 시각) vs 조건 외삽(미학습 조건).</figcaption></figure>
<div class="note"><b>핵심 서사(논문)</b><br>· <b>하이브리드(CNN+retrieval) 최고</b> — 보간 IoU 0.83·외삽 0.66, 두 방법 모두 능가.<br>· retrieval도 강함(조밀 조건). 외삽은 조건밀도 비례(held-out 1/8→0.71, 1/2→0.51).<br>· <b>CNN의 차별점 = 외삽 Precision 최고(0.83)</b>: 오경보 최소·연속입력·데이터 비저장.<br>· <b>물리항(CD-PICNN)은 정확도 미개선</b>(공정 log-space에서도) — 해석성(물리계수) 기여. · 평균장 baseline 약함(과제 비자명).</div>

<h2>BIM→FDS — 실제 건물 형상 입력 (역량)</h2>
<figure><img src="{b64(FD/'bim_fzk.png')}"/>
<figcaption>실제 공개 BIM(FZK-Haus IFC)→FDS. 우측 가시거리 평면도에 실제 주택 방 구획이 그대로 보이며, 화재실·복도 연기충전 vs 청정 방 구분(방별 대피성).</figcaption></figure>
<div class="note"><b>BIM 파이프라인</b> — <code>bim_to_fds.py</code>: IFC(ifcopenshell)·OBJ/GLTF(trimesh) → 표면 voxel화 → FDS 자동생성. <b>실제 공개 BIM(FZK-Haus, ArchiCAD 단독주택)으로 검증</b>: 142,350셀·최고 489℃, 실제 방 구획에서 화재·연기 확산·방별 가시거리 산출. "대표단면 단순화" 한계를 실제 건물 형상으로 해소.</div>

<h2>CO 독성 확장 — 4번째 위험 차원</h2>
<figure><img src="{b64(FD/'co_hazmap.png')}"/>
<figcaption>CO 독성 위험지도(안전<200/주의/위험/심각>3000 ppm). 화재의 실제 주 사망요인.</figcaption></figure>
<div class="note"><b>CO 확장</b> — 화재 시나리오에 CO 슬라이스 추가·재실행. CNN이 CO장도 예측(터널 IoU 0.69·창고 0.77, 최대 CO ~1300 ppm=위험). 터널 전 단면 CO '위험' 충전 → 가시거리와 무관히 CO 무능화가 대피실패 요인. 벤치마크의 4번째 위험 차원.</div>

<h2>정성적 결과 — 미학습 조건 예측</h2>
<figure><img src="{b64(FD/'qualitative.png')}"/>
<figcaption>held-out 조건의 하이브리드 예측: 정답 G / 예측 P / 매칭(TP초록·FP적·FN황). 터널 우수·가스 양호·창고 과평활(한계).</figcaption></figure>

<h2>자동 연구 — 구조·데이터·해상도·앙상블 스터디</h2>
<figure><img src="{b64(FD/'research_summary.png')}"/>
<figcaption>격자 CNN 구조 스윕 · 학습곡선 · 해상도 강건성 · 앙상블 (시간 held-out, 학습 해상도 기준)</figcaption></figure>
<div class="note"><b>핵심(학습 해상도 기준)</b><br>· 최고 = <b>앙상블 3모델</b>: Precision 0.90 · IoU 0.83 · mIoU 0.77 (단일 w128d3 대비 +0.02).<br>· 시드 안정성 IoU 0.806±0.004 · 학습곡선 ~20조건서 포화.<br>· <b>해상도 전이 한계</b>: 학습 해상도 IoU 0.81 → 미학습 고해상 0.47 (배포 시 목표 해상도로 학습).<br>· <b>조건 외삽</b>: 가스(조밀) IoU~0.74 성공, 화재(희소) 실패~0 — 조건 밀도 의존(일반화 프런티어).<br>· ※ 앞 3자 비교표는 다해상 평균이라 본 절(학습 해상도)보다 낮게 표기됨 — 논문에서 평가 해상도 표준 통일 예정.</div>

<h2>실제 학습 대체모델 (CD-PINN 계열 좌표망)</h2>
<p>저장소의 CD-PINN(시간 t→온도 좌표망)을 <b>(x, y, t, 조건)→위험량 공간 좌표망</b>으로 확장하여 FDS 데이터로 시나리오별 학습. 예측 P는 <b>실제 모델 출력</b>이다(정답+오차 모사가 아님). <b>Fourier feature</b>로 표현력을(0.51→0.59), <b>FDS 조건 확장(30→43)</b>으로 커버리지를 높였다(터널 0.61→0.65·mIoU↑).</p>
<figure><img src="{b64(FD/'pinn_result.png')}"/>
<figcaption>일반화(train vs held-out) · held-out IoU 분포 · 자리표시자 대비 · 격자 해상도 민감도</figcaption></figure>
<div class="two">
<div><table><tr><th>시나리오</th><th>n(test)</th><th>Prec</th><th>IoU ±σ</th><th>mIoU</th></tr>{pn_rows}
<tr style="border-top:2px solid var(--navy)"><td><b>전체 held-out</b></td><td><b>{pt['n']}</b></td><td><b>{pt['precision']:.2f}</b></td><td><b>{pt['iou']:.2f}</b></td><td><b>{pt['mIoU']:.2f}</b></td></tr></table></div>
<div class="note" style="margin-top:12px"><b>핵심</b><br>· <b>일반화 우수</b>: 학습 frame ≈ held-out frame IoU → 과적합 없음<br>· <b>개선 경로</b>: 기본 0.51 → +Fourier 0.59 → +FDS확장(43조건) IoU 0.57·mIoU 0.55<br>· 해상도 민감도 관측(12×20=0.87 vs 32×16=0.34)<br>· 산출: <code>manifest_pinn.csv</code>·<code>grids_pinn.npz</code>·<code>dataset_pinn_summary.json</code></div>
</div>

<h2>초기 구조검증 — 자리표시자 데이터셋 (참고)</h2>
<figure><img src="{b64(FD/'dataset_iou_dist.png')}"/>
<figcaption>[참고] 파이프라인 구조검증용 자리표시자(정답+현실오차) 1,200 샘플 — macro IoU {dm['iou']:.2f}. 실제 학습모델(위)로 대체됨.</figcaption></figure>

<h2>대표(최종시각) 인스턴스 정확도</h2>
<figure><img src="{b64(FE/'iou_all_summary.png')}"/>
<figcaption>최종시각 대표 14 인스턴스(가스3·터널6·창고5) — 인스턴스별 및 시나리오별·전체 macro</figcaption></figure>
<table><tr><th>시나리오</th><th>Prec</th><th>IoU</th><th>mIoU</th></tr>{rep_rows}
<tr style="border-top:2px solid var(--navy)"><td><b>전체 macro (14)</b></td><td><b>{rep['macro']['precision']:.2f}</b></td><td><b>{rep['macro']['iou']:.2f}</b></td><td><b>{rep['macro']['mIoU']:.2f}</b></td></tr></table>

<h2>대표 인스턴스 — G · P · 매칭</h2>
<figure><img src="{b64(FE/'iou_all_montage.png')}"/>
<figcaption>가스(메탄)·터널(제연실패·무풍)·창고(기준) — 정답 G / 예측 P / 고위험 매칭(TP 초록·FP 적·FN 황)</figcaption></figure>

<h2>서울시 복합재난 위험 상황판 (실제 GIS)</h2>
<figure><img src="{b64(FD/'seoul_gis.png')}"/>
<figcaption>근사 서울 경계·한강 위에 4개 재난(가스·터널·물류창고)을 실제 구 위치에 배치, 각 위험도장 표출.</figcaption></figure>

<h2>[보조] 서울 2D 복합재난 격자맵(초기)</h2>
<figure><img src="{b64(FE/'iou_seoul_composite.png')}"/>
<figcaption>4개 재난(가스2·터널·창고) 도시 배치 → 통합 Precision={se['precision']:.2f} · IoU={se['iou']:.2f} (GIS·복합재난 시연)</figcaption></figure>

<h2>등급 기준 · 평가 설계</h2>
<div class="flow">시나리오별 위험량 → GIS 격자 → 4등급(안전·주의·위험·심각) → 고위험(위험 이상) 이진화<br>
&nbsp;&nbsp;가스 = %LEL(폭발하한 분율)  ·  터널·창고 = 연기 soot 농도  ·  [정답 G=FDS생성 / 예측 P=CD-PINN]<br>
→ TP/FP/FN → Precision·IoU, 등급별 mIoU → 샘플 → 시나리오 → <b>전체 macro</b></div>
<ul>
<li>가스는 밀도별 축적면 반영(메탄·수소 상승, 프로판 저지대) — 좁은 저지대 밴드는 공간매칭 난이도↑(IoU·분산에 반영).</li>
<li>창고=건물 내부격자, 터널=종단면, 가스=누출 단면. 무대는 달라도 (P,G) IoU 산식 동일.</li>
<li>고위험 영역이 없는 저위험 상태는 "정확히 안전" 판정으로 IoU=1 처리.</li>
</ul>

<div class="note"><b>현황</b> — P는 이제 <b>FDS로 실제 학습한 CD-PINN 계열 대체모델의 예측</b>이다(자리표시자 아님). held-out(미학습 시각) IoU 0.51은 30개 조건만으로 학습한 소형 대체모델의 정직한 성능이며, 학습 데이터(조건·스냅샷)를 늘리면 향상 여지가 크다. 서울 복합맵은 GIS·복합재난 문구를 채우는 시연 보조다.</div>

<h2>다음 단계</h2>
<ul>
<li>학습 데이터 확대(더 많은 FDS 조건·시각) 및 물리항(PINN residual) 강화 → held-out IoU 향상.</li>
<li>격자 해상도 표준 확정(해상도 민감도 반영) · 서울 복합맵을 실제 대상지 좌표로 정합.</li>
<li>모델 저장/서빙 → 실시간 위험도 예측 연계.</li>
</ul>
</div>'''

OUTHTML.write_text(HTML, encoding="utf-8")
print("saved", len(HTML) // 1024, "KB ->", OUTHTML)
