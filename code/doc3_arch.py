# -*- coding: utf-8 -*-
"""문서 ③ 복합재난 피해 예측 통합 모델 아키텍처 설계서 생성."""
import sys
sys.path.insert(0, "code")
import docgen as D

OUT = "/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/근거문서/③_복합재난_피해예측_통합모델_아키텍처_설계서.docx"

doc = D.new_doc()
D.cover(doc, "③", "복합재난 피해 예측 통합 모델 아키텍처 설계서",
        "시뮬레이터 → 상태판정 → 베이지안 위험망(CPT) → 피해규모 → 대체모델(CD-PINN) → GIS 격자 평가")

# 1. 전체 아키텍처 개요
D.h1(doc, "1. 전체 아키텍처 개요")
D.para(doc, "물리 시뮬레이션(FDS/CFD)으로 재난 전개를 정량화하고, 상태판정[S]·전이확률(CPT/BN)·피해규모[D]로 연결하며, "
            "CD-PINN 대체모델로 저비용 예측을 수행하고, GIS 격자에서 Precision/IoU로 정확도를 평가한다.")
D.h2(doc, "파이프라인 (단계별)")
D.bullet(doc, "① 입력: 형상(GIS 공간정보)·발화/누출원·동적 기상(기온·풍속·풍향)·[보조] SMAP 지표정보")
D.bullet(doc, "② 시뮬레이터(FDS): 온도·연기·가스 시공간장")
D.bullet(doc, "③ 상태 판정[S]: LEL/UEL·온도·가시거리 임계")
D.bullet(doc, "④ 전이확률(BN/CPT): P(폭발), P(전면연소), P(대피실패)")
D.bullet(doc, "⑤ 피해규모[D]: 과압·열·연기 × 체류인구/시설")
D.bullet(doc, "⑥ 대체모델(CD-PINN): FDS 보정 저비용 예측")
D.bullet(doc, "⑦ 평가: GIS 격자 Precision·IoU")

# 2. 모듈 정의
D.h1(doc, "2. 모듈 정의")
D.table(doc, [
    ["모듈", "입력", "처리", "출력"],
    ["시뮬레이터(FDS)", "조건변수", "CFD(LES)", "시공간 필드·시계열"],
    ["상태판정[S]", "필드", "임계 판정", "상태 등급"],
    ["위험망(BN/CPT)", "상태·조건", "조건부 확률", "전이확률"],
    ["피해규모[D]", "전이·노출", "결합", "인적·물적 피해"],
    ["대체모델(CD-PINN)", "조건·격자", "학습·추론", "예측 위험도장"],
    ["평가", "예측·정답", "TP/FP/IoU", "정확도"],
])

# 3. 베이지안 위험망(BN/CPT) 설계
D.h1(doc, "3. 베이지안 위험망(BN/CPT) 설계")
D.h2(doc, "핵심 원칙")
D.para(doc, "발생빈도와 전개·피해를 분리한다. 리스크 = 발생빈도(통계) × 전개·피해(FDS 조건부 CPT).")
D.bullet(doc, "희소한 트리거(예: 차량충돌→화재)를 근원 CPT로 직접 엮지 않는다.")
D.bullet(doc, "근원을 \"차량 화재 발생\"(여러 발화원인의 합)으로 두며, BN은 \"P(피해 | 화재발생)\" 조건부로 구성한 뒤 base-rate를 곱한다.")
D.h2(doc, "CPT를 FDS로 채우는 법")
D.bullet(doc, "전면연소 CPT의 부모=초기진화 실패·가연성 단열재·고밀도 적재 → 이는 FDS 물류창고 파라메트릭 5조건과 일치.")
D.bullet(doc, "심각도(플래시오버 도달층수/평균온도)를 확률로 환산, 미측정 조합은 로짓 가법(주효과)으로 보간.")
D.h2(doc, "연결 예시")
D.bullet(doc, "전면연소[D] → (FDS 접근로 tenability: 온도>260℃·가시<5 m) → 내부 진입곤란[F]. 중간노드 방식 권장.")

# 4. CD-PINN 대체모델의 역할
D.h1(doc, "4. CD-PINN 대체모델의 역할")
D.bullet(doc, "FDS는 고정밀·고비용 → CD-PINN은 조건변수→위험도장을 저비용으로 예측하는 대체모델.")
D.bullet(doc, "FDS 산출(필드·시계열)이 학습·보정 데이터.")
D.bullet(doc, "다수 시나리오·조건에 대한 실시간/준실시간 예측 지원.")

# 5. 평가 아키텍처
D.h1(doc, "5. 평가 아키텍처 (성능지표 #6 연계)")
D.para(doc, "지표: Precision = TP/(TP+FP), 보조 IoU = |P∩G|/|P∪G|, 확장 mIoU(등급별).")
D.h2(doc, "정의")
D.bullet(doc, "P = CD-PINN 예측 고위험 영역, G = FDS로 생성한 정답 피해영역(\"실제 또는 생성\" 허용).")
D.bullet(doc, "등급 근거 = LEL 분율·온도·수심 등 안전 임계.")
D.h2(doc, "평가 단위")
D.bullet(doc, "per-시나리오 IoU를 macro 평균한 값을 정확도 대표값으로 사용.")
D.bullet(doc, "도시 2D 복합맵(가스·터널 위치 배치)은 GIS·복합재난 문구 충족 시연 보조.")
D.bullet(doc, "물류창고는 건물 내부격자에서 별도 평가(도시맵엔 위치 마커).")
D.table(doc, [
    ["항목", "내용"],
    ["주지표", "시나리오별 IoU·Precision → macro 평균"],
    ["보조", "도시 복합맵 IoU (시연)"],
    ["정답 G", "FDS 생성 필드 → 등급화"],
    ["예측 P", "CD-PINN → 동일 등급기준"],
])

D.save(doc, OUT)
print("sections=5, tables=2")
