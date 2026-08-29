# -*- coding: utf-8 -*-
"""④ 위험도–피해 연계 데이터 구조 정의서 생성 스크립트."""
import sys
sys.path.insert(0, "code")
import docgen as D

OUT = "/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/근거문서/④_위험도피해연계_데이터구조_정의서.docx"

doc = D.new_doc()
D.cover(doc, "④", "위험도–피해 연계 데이터 구조 정의서",
        "FDS 산출 · GIS 격자 · 등급 · (예측 P, 정답 G) 쌍 · CPT · 평가지표 데이터 스키마")

# 1. 목적
D.h1(doc, "1. 목적")
D.para(doc, "위험도(예측)와 피해(정답)를 연계·평가하기 위한 데이터 구조를 표준 정의한다. "
            "CD-PINN 예측 P와 FDS 생성 정답 G가 동일 격자·등급 체계에서 비교되도록 스키마를 규정한다.")

# 2. FDS 산출 데이터 구조
D.h1(doc, "2. FDS 산출 데이터 구조")
D.bullet(doc, "필드 슬라이스(.sf) — 4차원 (nt, nx, ny, nz), 물리량: TEMPERATURE(℃), "
              "MASS FRACTION SOOT(–), VOLUME FRACTION 가스(–), VISIBILITY(m). "
              "디바이스 시계열(devc.csv) — 시간 × 관측점.")
D.table(doc, [
    ["시나리오", "필드", "시계열(devc)"],
    ["가스", "가스 VF(x,y,z,t)", "지점 농도 CH₄(t)"],
    ["물류창고", "온도·soot(x,z,t)", "층별 온도 T_B2..T_4F(t)"],
    ["터널", "온도·soot·가시거리", "천장온도 T_010..T_130(t)"],
])

# 3. 격자(GIS) 데이터 구조
D.h1(doc, "3. 격자(GIS) 데이터 구조")
D.bullet(doc, "2D 격자(서울시 지도, 구조 강제매핑; 실제 GIS와 동일할 필요 없음). "
              "셀 속성 = {셀ID, 좌표(row,col 또는 x,y), 위험량(연속), 등급(범주)}. "
              "시나리오 위치를 지도상에 배치.")
D.para(doc, "물류창고는 건물 내부격자(층×구역)로 별도 정의하고 도시격자에는 위치 마커로만 표기.")

# 4. 등급 정의(근거)
D.h1(doc, "4. 등급 정의(근거)")
D.table(doc, [
    ["재난", "위험량", "등급 경계(근거)"],
    ["가스", "%LEL (=농도/LEL)", "안전<10 / 주의 10–50 / 위험 50–100 / 심각 >100 %LEL"],
    ["화재", "온도·가시거리", "안전 / 주의 / 위험(≥500℃ 또는 가시<10 m) / 심각"],
    ["침수(확장)", "수심(m)", "안전 / 주의 / 위험(≥0.5 보행한계) / 심각"],
])
D.para(doc, "가스 등급은 폭발하한(LEL, 메탄 5 vol%) 분율 기준으로 물리·안전 근거를 가진다.")

# 5. (예측 P, 정답 G) 쌍 스키마
D.h1(doc, "5. (예측 P, 정답 G) 쌍 스키마")
D.bullet(doc, "한 인스턴스 = {scenario_id, grid, P_grade[H×W], G_grade[H×W], meta(조건변수)}. "
              "P=CD-PINN 예측 등급맵, G=FDS 생성 정답 등급맵. 고위험 이진화 = 위험등급 이상.")
D.table(doc, [
    ["필드", "타입", "설명"],
    ["scenario_id", "str", "S1..S4 및 조건"],
    ["G_grade", "int[H,W]", "FDS 정답 등급"],
    ["P_grade", "int[H,W]", "CD-PINN 예측 등급"],
    ["high_risk", "bool[H,W]", "위험 이상 이진"],
])

# 6. CPT 데이터 구조
D.h1(doc, "6. CPT 데이터 구조")
D.para(doc, "베이지안 위험망 노드별 조건부확률표.")
D.table(doc, [
    ["초기진화", "단열재", "적재", "P(전면연소)"],
    ["실패", "有", "고", "0.90"],
    ["실패", "無", "고", "0.70"],
    ["성공", "有", "고", "0.55"],
    ["성공", "無", "저", "0.10"],
])
D.bullet(doc, "확률은 FDS 파라메트릭 심각도에서 환산, 미측정 조합은 로짓 가법 보간. (예시값)")

# 7. 평가지표 산출 데이터
D.h1(doc, "7. 평가지표 산출 데이터")
D.bullet(doc, "셀 단위 TP/FP/FN 집계 → Precision=TP/(TP+FP), IoU=TP/(TP+FP+FN), "
              "mIoU(등급별 평균). per-시나리오 산출 후 macro 평균.")
D.table(doc, [
    ["지표", "정의"],
    ["Precision", "TP/(TP+FP)"],
    ["IoU", "|P∩G|/|P∪G|"],
    ["mIoU", "등급별 IoU 평균"],
])

# 8. 데이터셋 인벤토리 (현재 산출)
D.h1(doc, "8. 데이터셋 인벤토리 (현재 산출)")
D.bullet(doc, "가스 파단×바람 16 + 가스종류 3, 물류창고 5조건, 터널 6조건. "
              "수치 CSV/JSON 위치: /mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/수치/ "
              "(D_물류창고·E_터널·가스종류·가스매트릭스 .csv, all_numbers.json). "
              "그림: .../ppt_fig/.")

D.save(doc, OUT)
