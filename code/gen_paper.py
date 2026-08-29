# -*- coding: utf-8 -*-
"""MLWA 후속논문 골격 — 자동 연구 결과를 종합해 상세 생성(재실행 시 갱신)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import docgen as D
B = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션")
DS = B/"평가데이터셋"; EV = B/"평가시범"


def load(p, d=None):
    try: return json.load(open(p, encoding="utf-8"))
    except Exception: return d


recs = [json.loads(l) for l in open(DS/"research_log.jsonl")] if (DS/"research_log.jsonl").exists() else []
def rget(exp, cfg=None):
    for r in recs:
        if r.get("exp") == exp and (cfg is None or r.get("cfg") == cfg): yield r
def one(exp, cfg):
    xs = list(rget(exp, cfg)); return xs[0] if xs else {}

cnn = load(DS/"dataset_cnn_summary.json", {})
pn = load(DS/"dataset_pinn_summary.json", {})
cdp = load(DS/"dataset_cdpinn_summary.json", {})
extr = load(DS/"dataset_extrap_summary.json", {})
co = load(DS/"co_summary.json", {})
ens = one("앙상블", "3모델평균_base")
rb = {r["cfg"].split("_")[1]: r for r in rget("해상도강건성")}

d = D.new_doc()
D.cover(d, "P", "후속 논문 골격 (MLWA) — 복합재난 위험도장 예측",
        "FDS 벤치마크 + 대체모델(좌표-PINN·CNN·CD-PICNN) 비교 + 조건 외삽·해상도 분석")

D.h1(d, "1. 타깃·포지셔닝")
D.bullet(d, "타깃: Machine Learning with Applications (Elsevier). 저자 확인: SCI(E) 등재.")
D.bullet(d, "포지셔닝: 이전 CD-PINN(1D 시계열) 논문의 공간 확장 — 복합재난 위험도장 예측 벤치마크 + 대체모델 비교·한계 규명(응용 ML).")

D.h1(d, "2. 기여 (Contributions)")
D.bullet(d, "(C1) FDS 기반 복합재난(가스·물류창고·터널) 위험도장 예측 벤치마크: 54조건×수천 격자샘플 + 통일 평가(Precision/IoU/mIoU, %LEL·soot 등급).")
D.bullet(d, "(C2) 대체모델 비교: 좌표-PINN vs 격자 CNN vs CD-PICNN vs retrieval vs 하이브리드. 격자 CNN이 좌표망 대비 대폭 우위, 하이브리드(CNN+retrieval)가 최고.")
D.bullet(d, "(C3) 운영 범위 규명: (i) 구조·데이터 스케일링, (ii) 해상도 전이 한계, (iii) 조건 외삽 가능성(조건 밀도 의존), (iv) 물리항(CD)의 효과·한계.")
D.bullet(d, "(C4) 하위 응용: 상태판정·베이지안 위험망(CPT)·성능지표 연계.")

D.h1(d, "3. 핵심 실험 결과")
D.h2(d, "3.1 아키텍처 비교 (시간 held-out)")
def T(x): return x.get("test_only", {})
D.table(d, [["모델", "Precision", "IoU", "mIoU", "평가"],
            ["좌표-PINN(Fourier)", f"{T(pn).get('precision',0):.2f}", f"{T(pn).get('iou',0):.2f}", f"{T(pn).get('mIoU',0):.2f}", "다해상 평균"],
            ["격자 CNN(다해상 평균)", f"{T(cnn).get('precision',0):.2f}", f"{T(cnn).get('iou',0):.2f}", f"{T(cnn).get('mIoU',0):.2f}", "다해상 평균"],
            ["공간 CD-PINN(물리항)", f"{T(cdp).get('precision',0):.2f}", f"{T(cdp).get('iou',0):.2f}", f"{T(cdp).get('mIoU',0):.2f}", "다해상 평균"],
            ["격자 CNN(기저 해상도)", f"{rb.get('base',{}).get('precision','—')}", f"{rb.get('base',{}).get('iou','—')}", "—", "학습 해상도"],
            ["앙상블 3모델(기저)", f"{ens.get('precision','—')}", f"{ens.get('iou','—')}", f"{ens.get('mIoU','—')}", "학습 해상도 · 최고"]])
D.bullet(d, "격자 CNN이 좌표-MLP plateau를 돌파. 학습(기저) 해상도에서 앙상블 IoU가 최고. 좌표-PINN·CD-PINN은 다해상 평균이라 직접 비교 시 해상도 정합 필요.")
if DS.joinpath("model_compare.png").exists(): D.img(d, str(DS/"model_compare.png"), width=6.2)

D.h2(d, "3.2 구조·데이터 스케일링, 해상도 강건성")
D.bullet(d, "구조: width·depth 증가로 IoU 상승, w128에서 ~0.82 수렴. 시드 안정성 IoU 0.806±0.004.")
D.bullet(d, "학습곡선: 시간보간은 약 20조건에서 포화(추가 조건 이득 작음).")
D.bullet(d, f"해상도 전이: 학습 해상도 IoU {rb.get('base',{}).get('iou','—')} → 미학습 고해상 {rb.get('fine',{}).get('iou','—')}(전이 저하) → 배포 시 목표 해상도로 학습 권장.")
if DS.joinpath("research_summary.png").exists(): D.img(d, str(DS/"research_summary.png"), width=6.4)

D.h2(d, "3.3 조건 외삽(leave-condition-out) — 일반화 프런티어")
es = one("외삽종합", "single"); ee = one("외삽종합", "ensemble")
D.table(d, [["평가", "Precision", "IoU"],
            ["단일 CNN(외삽)", f"{es.get('precision','—')}", f"{es.get('iou','—')}"],
            ["앙상블(외삽)", f"{ee.get('precision','—')}", f"{ee.get('iou','—')}"]])
D.bullet(d, "조건 외삽(미학습 조건)은 log-space 격자 CNN으로 IoU~0.62 달성 — 실용 가능. 시나리오별: 가스 0.71·터널 0.49·창고 0.57(조건 밀도·이질성 의존).")
D.bullet(d, "앙상블은 외삽을 개선하지 못함(단일이 소폭 우위) — 시간보간과 반대.")
D.bullet(d, "물리항(CD-PICNN)의 초기 외삽 저조(IoU~0.37)는 softplus 출력 파라미터화 아티팩트로 확인 — 향후 log-space·소스항 포함 물리로 공정 재검증 필요.")

D.h2(d, "3.4 베이스라인 비교 (retrieval·mean)")
D.para(d, "학습 대체모델의 가치를 naive 베이스라인 대비로 규명한다.")
D.table(d, [["방법", "보간 IoU", "외삽 IoU", "외삽 Precision"],
            ["평균장(baseline)", f"{one('BL-시간보간','mean').get('iou','—')}", f"{one('BL-조건외삽','mean').get('iou','—')}", f"{one('BL-조건외삽','mean').get('precision','—')}"],
            ["최근접조건(retrieval)", f"{one('BL-시간보간','nn').get('iou','—')}", f"{one('BL-조건외삽','nn').get('iou','—')}", f"{one('BL-조건외삽','nn').get('precision','—')}"],
            ["격자 CNN", f"{one('BL-시간보간','cnn').get('iou','—')}", f"{one('BL-조건외삽','cnn').get('iou','—')}", f"{one('BL-조건외삽','cnn').get('precision','—')}"],
            ["앙상블 CNN(최고)", f"{ens.get('iou','—')}", f"{one('외삽종합','ensemble').get('iou','—')}", f"{one('외삽종합','ensemble').get('precision','—')}"]])
D.bullet(d, "최근접조건 retrieval이 놀랍도록 강함(조밀 조건 덕분). CNN은 외삽 Precision 최고(오경보 최소).")
D.bullet(d, f"★ 하이브리드(CNN+retrieval 평균)가 두 방법을 모두 능가 — 보간 IoU {one('HYB-시간보간','hybrid').get('iou','—')}(Prec {one('HYB-시간보간','hybrid').get('precision','—')}), 외삽 IoU {one('HYB-조건외삽','hybrid').get('iou','—')}(Prec {one('HYB-조건외삽','hybrid').get('precision','—')}). CNN의 매끄러운 일반화 + retrieval의 실측장 recall 결합.")
D.bullet(d, f"외삽은 조건 밀도에 비례: held-out 1/8→IoU {one('외삽비율','holdout_1/8').get('iou','—')}, 1/4→{one('외삽비율','holdout_1/4').get('iou','—')}, 1/2→{one('외삽비율','holdout_1/2').get('iou','—')} — 학습 조건 확대가 외삽 개선의 핵심.")
if DS.joinpath("methods_final.png").exists(): D.img(d, str(DS/"methods_final.png"), width=6.6)

D.h2(d, "3.5 물리항(CD-PICNN) 공정 재검증")
D.table(d, [["방법", "보간 IoU", "보간 Prec", "외삽 IoU", "외삽 Prec"],
            ["CNN", f"{one('물리시간보간','CNN').get('iou','—')}", f"{one('물리시간보간','CNN').get('precision','—')}", f"{one('물리조건외삽','CNN').get('iou','—')}", f"{one('물리조건외삽','CNN').get('precision','—')}"],
            ["CD-PICNN(물리)", f"{one('물리시간보간','CD-PICNN').get('iou','—')}", f"{one('물리시간보간','CD-PICNN').get('precision','—')}", f"{one('물리조건외삽','CD-PICNN').get('iou','—')}", f"{one('물리조건외삽','CD-PICNN').get('precision','—')}"]])
D.bullet(d, "log-space로 공정 비교해도 이류-확산 물리항은 정확도를 개선하지 못함 — Precision 소폭↑(평활→오경보↓)·IoU↓(과평활→고위험 놓침).")
D.bullet(d, f"소스항 추가(CD-PICNN+S)도 보간 무승부(IoU {one('소스시간보간','CDPICNN+S').get('iou','—')}), 외삽은 오히려 악화(CNN {one('소스조건외삽','CNN').get('iou','—')} → +S {one('소스조건외삽','CDPICNN+S').get('iou','—')}) — 학습 소스장이 미학습 조건에 일반화 안 됨.")
D.bullet(d, "결론(물리 3변형): 데이터 풍부 영역에서 이류-확산 물리항은 정확도가 아닌 해석성(물리계수) 기여. 정확도 향상은 아키텍처(CNN)·데이터·앙상블·retrieval에서 온다.")

D.h2(d, "3.6 정성적 결과 (미학습 조건)")
D.bullet(d, "held-out 조건의 하이브리드 예측: 터널=전 단면 연기충전을 정확히 재현(거의 TP), 가스=축적 블롭 포착(소폭 과예측), 창고=미세 연기밴드 과평활(한계).")
if DS.joinpath("qualitative.png").exists(): D.img(d, str(DS/"qualitative.png"), width=6.2)

D.h2(d, "3.7 CO 독성 확장 (4번째 위험 차원)")
D.para(d, "화재의 실제 주 사망요인인 CO를 위험 차원으로 추가(등급: 안전<200 / 주의 / 위험 / 심각>3000 ppm). CNN이 CO 독성장도 예측 가능함을 검증.")
if co:
    D.table(d, [["시나리오","CNN CO Precision","CNN CO IoU","최대 CO(ppm)"],
                ["터널", f"{co.get('터널',{}).get('precision','—')}", f"{co.get('터널',{}).get('iou','—')}", f"{co.get('터널',{}).get('max_ppm','—')}"],
                ["창고", f"{co.get('창고',{}).get('precision','—')}", f"{co.get('창고',{}).get('iou','—')}", f"{co.get('창고',{}).get('max_ppm','—')}"]])
D.bullet(d, "CNN이 CO장을 soot·온도급 정확도(IoU~0.69–0.77)로 예측 — CO 독성이 벤치마크의 4번째 위험 차원으로 확장됨.")
D.bullet(d, "터널은 전 단면이 CO '위험'(800–3000 ppm) 충전 — 가시거리 확보 여부와 무관히 CO 무능화가 대피 실패의 실제 요인(연기 축적 지표를 보완).")
if DS.joinpath("co_hazmap.png").exists(): D.img(d, str(DS/"co_hazmap.png"), width=6.2)

D.h1(d, "4. 신규 모델 설계 (CD-PICNN)")
D.para(d, "Coefficient-Discovery Physics-Informed CNN: CNN 백본 + 하이퍼네트워크가 조건→이류·확산 계수(u,v,D)를 discovery + 유한차분 PDE 잔차(값싼 연산, c_t는 인접시각 예측차). CD-PINN(물리·계수 discovery) 철학을 CNN backbone으로 계승.")
if cdp.get("coeffs"):
    cc = cdp["coeffs"]
    D.bullet(d, f"학습 물리계수 해석: 터널 v≈{cc.get('터널',{}).get('v','—')}(종방향 이류), 창고 v≈{cc.get('창고',{}).get('v','—')}(부력 상승) — 물리적으로 타당.")

D.h1(d, "5. 논문 구성 (근거문서 → 섹션)")
D.table(d, [["섹션", "출처"],
            ["2 데이터·시나리오", "① 시나리오·변수정의"],
            ["3 물리 모델·데이터 생성", "② 물리 거동·파손 모델"],
            ["4 방법(대체모델·CD-PICNN)", "③ 아키텍처"],
            ["5 평가 프로토콜·데이터구조", "④ 데이터구조"],
            ["6 실험", "research_summary·model_compare·extrap·scaling"],
            ["7 응용·한계·결론", "③ BN/CPT"]])

D.h1(d, "6. 투고 전 남은 작업")
D.bullet(d, "평가 해상도 표준 통일(기저 vs 다해상) 후 3모델 재비교.")
D.bullet(d, "물리항은 정확도 미개선 확정(3변형) — 물리 활용은 해석성/제약조건 목적으로 재정의.")
D.bullet(d, "baseline(선형보간·kNN·존모델) 비교 · ablation(Fourier·등급경계) · 조건 수 확대.")
D.bullet(d, "단순화(대표단면·유효파라미터) 명시 — 벤치마크·상대비교 프레이밍.")
D.bullet(d, "BIM→FDS 파이프라인(bim_to_fds.py) 구축·검증 — 실제 공개 BIM(FZK-Haus IFC)을 표면 voxel화→FDS(142k셀·최고489℃)로 재현, 실제 방 구획별 화재·연기·가시거리 산출. 대표단면 단순화 한계 해소·BIM 각도 확보(Automation in Construction/Adv.Eng.Informatics 적합).")
D.save(d, B/"근거문서/P_후속논문_골격_MLWA.docx")
print("논문 골격 갱신 완료")
