# -*- coding: utf-8 -*-
"""데이터 생성 구조 상세 보고서(별도). 화재(CFAST/FDS+OpenSees)·홍수(SWMM/2D-SWE+OpenSees).
  python code/generate_data_gen_docx.py -> docs/DATA_generation_structure.docx
"""
from __future__ import annotations
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
OUT = ROOT / "docs" / "DATA_generation_structure.docx"
NAVY = RGBColor(0x1F, 0x38, 0x64)
FONT = "Malgun Gothic"
doc = Document()
doc.styles["Normal"].font.name = FONT
doc.styles["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
doc.styles["Normal"].font.size = Pt(10.5)


def H(t, lvl=1):
    h = doc.add_heading(level=lvl); r = h.add_run(t); r.font.name = FONT
    r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if lvl == 1: r.font.color.rgb = NAVY
    return h


def P(t, bold=False, italic=False, size=10.5):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = bold; r.italic = italic
    r.font.size = Pt(size); r.font.name = FONT; r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return p


def BUL(t):
    p = doc.add_paragraph(style="List Bullet"); r = p.add_run(t)
    r.font.size = Pt(10.5); r.font.name = FONT; r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return p


def TABLE(rows):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ""
            p = c.paragraphs[0]; r = p.add_run(str(val)); r.font.size = Pt(9.5 if i else 10)
            r.bold = (i == 0); r.font.name = FONT; r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    doc.add_paragraph()
    return t


def IMG(name, w=6.0, cap=None):
    p = FIG / name
    if p.exists():
        doc.add_picture(str(p), width=Inches(w))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if cap:
            c = doc.add_paragraph(); r = c.add_run(f"[그림] {cap}"); r.italic = True; r.font.size = Pt(9)
            r.font.name = FONT; r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT); c.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ============================= 표지 =============================
tp = doc.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = tp.add_run("재난 학습데이터(GT) 생성 구조 상세"); r.bold = True; r.font.size = Pt(22); r.font.color.rgb = NAVY
r.font.name = FONT; r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
sp = doc.add_paragraph(); sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sp.add_run("화재(CFAST·FDS → OpenSees) · 홍수(SWMM·2D 천수방정식 → OpenSees) — 시뮬레이터 원리·초기조건·결합·신뢰성")
r.font.size = Pt(11); r.font.name = FONT; r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
doc.add_paragraph()

# ============================= 1. 개요 =============================
H("1. 개요 — 데이터를 어떻게 만드는가", 1)
P("우리 학습데이터(GT, 정답)는 사람이 손으로 라벨링한 것이 아니라, 검증된 물리 시뮬레이터를 사슬처럼 연결해 "
  "'초기조건(시나리오) → 물리 시뮬레이션 → 구조해석 → 손상등급'으로 자동 생성한다. 두 재해의 큰 흐름은 같다.")
P("화재:  시나리오 → CFAST(존 모델, 온도) → [FDS로 검증·보정] → OpenSees(구조) → 손상등급", bold=True)
P("홍수:  시나리오 → SWMM(강우-유출, 침수심) + 2D 천수방정식(검증) → OpenSees(구조) → 손상등급", bold=True)
P("핵심 질문 먼저 답하면: 화재는 CFAST와 FDS를 '둘 다' 쓰되 역할이 다르다. CFAST로 2000개를 빠르게 대량 생성하고, "
  "FDS는 4개만 정밀 계산해 CFAST를 검증하고 보정계수(×2.23)를 뽑는 데 썼다. 구조해석은 OpenSees로 묶었고, 같은 "
  "역할을 하는 대체 도구(SAFIR·ANSYS·Abaqus 등)도 존재한다(5절). 아래에서 시뮬레이터별 원리, 초기조건을 주는 "
  "방법, OpenSees와 엮은 변수와 그 신뢰성을 예시와 함께 설명한다.")
IMG("architecture_diagram.png", w=6.4, cap="전체 데이터 생성 파이프라인 (시나리오 → 시뮬레이터 → 구조 → 손상등급)")

# ============================= 2. 화재 시뮬레이터 =============================
H("2. 화재 — 두 시뮬레이터(CFAST·FDS)는 무엇이고 각각 어떻게 썼나", 1)
P("● CFAST (Consolidated Fire And Smoke Transport) — '존(zone) 모델'", bold=True)
BUL("원리: 각 방(구획)을 위·아래 두 개의 공기층으로 단순화한다 — 위쪽은 뜨거운 연기층(상층, ult), 아래쪽은 "
    "상대적으로 찬 공기층(하층, llt). 두 층 사이의 질량·에너지 보존 방정식(상미분방정식 ODE)을 시간에 대해 풀어 "
    "층 온도가 시간에 따라 어떻게 오르는지 계산한다. CFD처럼 공간을 잘게 나누지 않으므로 매우 빠르다(~1~2초/사건).")
BUL("실행: 미국 NIST의 cfast.exe(7.7)를 Windows cmd.exe로 호출. 출력은 10초 간격, 총 1800초(30분).")
BUL("출력: 구획별 상층온도 ult, 하층온도 llt 시계열. (구조해석에는 상층온도 ult를 쓴다)")
BUL("용도: 빠르므로 학습용 2000개 시나리오를 '대량 생성'하는 본 엔진.")
P("● FDS (Fire Dynamics Simulator) — 'CFD(전산유체역학) 필드 모델'", bold=True)
BUL("원리: 공간을 작은 격자(예: 0.25 m)로 잘게 나누고 유체방정식(Navier–Stokes)을 LES(대와류모사) 난류모델로 "
    "직접 푼다. 화염 플룸·연기 거동을 공간적으로 정밀하게 재현하지만 매우 느리다(~1시간/사건).")
BUL("용도: 느려서 대량 생성에는 부적합 → '검증·보정' 전용. 단층 다구획 4개 사건만 FDS로 정밀 계산했다.")
P("● 둘을 함께 쓴 이유 — CFAST 보정계수 ×2.23의 출처", bold=True)
P("CFAST 존 모델은 화재가 난 방(화재실)의 첨두 온도를 구조적으로 과소평가한다(플룸·화염 유입을 단순화하므로). "
  "FDS 4개와 비교해 그 편차를 정량화했다.")
TABLE([["비교 지표", "값"],
       ["FDS 검증 사건 수", "4개(단층 다구획, 11개 구획)"],
       ["화재실 보정계수(평균)", "2.228  (사건별 2.44 / 1.95 / 2.02 / 2.50)"],
       ["상관계수 r (비화재실)", "0.967 (강한 선형 일치)"],
       ["예: fds_001 화재실", "FDS 상층 826°C  vs  CFAST 338°C  →  비율 2.44"]])
P("즉 화재실 온도만 'T_보정 = 20 + (T_CFAST − 20) × 2.23'(1200°C 상한)으로 끌어올려 FDS 수준에 맞춘 뒤 구조해석에 "
  "넣는다. 비화재실은 CFAST가 이미 잘 맞으므로(r=0.967) 보정하지 않는다.", italic=True)
IMG("steckler_validation.png", w=5.6, cap="CFAST 신뢰성: Steckler 표준 구획화재 실험과의 대조(존 모델 검증 사례)")

# ============================= 3. 화재 초기조건/원리 =============================
H("3. 화재 — 초기조건을 어떻게 주고, 어떻게 시뮬레이션되나", 1)
P("● 1단계: 시나리오(초기조건) 무작위 샘플링", bold=True)
P("건물·화재 조건을 정해진 범위에서 난수로 뽑는다. 이 한 묶음이 한 사건의 '초기조건'이다.")
TABLE([["입력", "의미", "범위(일반셋 / 붕괴유도셋)"],
       ["floors", "층수", "2~8 / 6~12"],
       ["comps_per_floor", "층당 구획 수", "{2,3,4}"],
       ["floor_area_m2", "층 면적(㎡)", "300~1200 / 150~400"],
       ["floor_height_m", "층고(m)", "2.8~4.0"],
       ["opening_ratio", "개구율(환기)", "0.04~0.25 / 0.03~0.08"],
       ["fire_floor / fire_comp", "발화 층 / 구획", "1~floors / 1~comps"],
       ["hrr_peak_kw", "최대 열방출률", "유형별×0.8~1.3 (연기400·사무2500·급속5000) / 8000~16000"],
       ["rise/plateau/decay_s", "성장·최성기·감쇠(초)", "유형별 (예 90~300 / 500~1000 / 300~600)"],
       ["soot_yield", "그을음 수율", "0.01~0.07"]])
P("● 2단계: 시나리오 → CFAST 입력덱(deck) 구성 — 초기조건이 물리입력으로 번역된다", bold=True)
BUL("환경: 내부·외부 20°C, 101325 Pa, 습도 50%.")
BUL("구획 기하: 면적÷구획수로 방의 폭·깊이(정사각 가정), 높이=층고. 콘크리트 벽(전도율 1.75 W/mK, 두께 0.15m).")
BUL("개구부: 구획 사이 문(폭 0.9m), 외부 창(opening_ratio로 크기 결정), 층간 수직 샤프트(연돌효과) — 환기·연기 "
    "이동 경로를 정의.")
BUL("열원(HRR): &TABL로 '성장→최성기→감쇠' 3구간 열방출률 곡선을 발화구획에 부여(연소열 50000 kJ/kg, 복사분율 0.35).")
P("● 원리(왜 초기조건만 주면 시뮬레이션이 되나): CFAST는 위 입력으로 각 방의 상·하층에 대한 질량·에너지 수지를 "
  "매 시간스텝 풀어, '들어온 열 − 빠져나간 열(환기·벽 손실)'로 상층온도를 갱신한다. 즉 열원·기하·환기만 주어지면 "
  "물리 보존법칙이 나머지(온도 시간변화)를 결정한다.")
P("● 예시 — fire_0001", bold=True)
BUL("입력: 6층, 2구획/층, 면적 529.6㎡, 개구율 0.134, 발화 6층/2구획, HRR 477.7 kW, 성장 300s·최성기 226.9s·감쇠 600s.")
BUL("출력(상층온도 ult): 발화실(R6_2)이 20°C에서 시간에 따라 상승(이 사건은 HRR이 낮아 첨두가 낮음 → 라벨 normal), "
    "비발화실은 20°C 부근 유지. → max(ult)가 구조해석으로 넘어가는 '층별 peak 온도'.")

# ============================= 4. 화재 OpenSees 결합 =============================
H("4. 화재 — OpenSees와 어떻게 엮었나 · 결합변수 · 신뢰성", 1)
P("● 결합 흐름", bold=True)
P("CFAST 시계열 → 층별 peak 온도 peak_T[층]=max(ult) → (발화층은 ×2.23 보정) → OpenSees 2D 철근콘크리트 골조에 "
  "중력하중을 건 뒤, peak_T가 임계 이상인 층의 보·기둥에 'beamThermal'(가열) 하중을 10단계로 올리며 비선형 해석 "
  "(P-Delta 포함) → 구조응답 산출 → 임계규칙(damage_state)으로 손상등급.")
P("● 엮을 수 있었던(=결합한) 변수", bold=True)
TABLE([["결합 변수", "의미", "어떻게 산출", "역할"],
       ["peak_T[층]", "층별 최고 상층온도(보정후)", "max(ult), 화재층 ×2.23", "구조 입력(가열)"],
       ["max_interstory_drift_ratio", "최대 층간변위비 IDR", "기둥선 수평변위/층고", "손상 지표"],
       ["max_col_axial_dcr", "기둥 축력 수요/용량비", "N / PnT", "기둥 파괴 지표"],
       ["thermal_converged", "열-구조 수렴 여부", "Newton 해 수렴 실패=붕괴신호", "붕괴 신호"],
       ["hot_floors / severe_hot_floors", "≥100°C / ≥500°C 층수", "온도 임계 카운트", "가열범위(붕괴 게이트)"]])
P("기둥 용량은 온도로 약해진다: PnT = 0.85·kc(T)·f'c·Ac + ky(T)·fy·As. 여기서 kc·ky가 핵심 신뢰성 근거다.")
P("● 신뢰성 — 국제 표준 재료 감소계수(EC2·EC3)", bold=True)
TABLE([["온도(°C)", "20", "100/300", "500", "600", "700", "900/1000"],
       ["EC2 kc (콘크리트)", "1.0", "1.0 / 0.85", "0.60", "—", "0.30", "0.08 / 0"],
       ["EC3 ky (강재)", "1.0", "1.0", "0.78", "0.47", "0.23", "0.11 / 0.03"]])
P("재료(Concrete02Thermal·Steel01Thermal)와 단면(파이버 단면), 요소(dispBeamColumnThermal)는 'OpenSees-for-Fire' "
  "모듈의 표준 열-구조 요소다. 손상 임계는 HAZUS식(IDR 0.0033/0.0150/0.0400, 온도 300/600/1000°C, 유의가열 500°C).")
P("● 예시 — 입력→출력→등급", bold=True)
BUL("fire_0002: 5층, 발화2층, 최고온도 237.6°C → IDR 0.0079, DCR 0.744, 수렴 → 'damage'(IDR>0.0033).")
BUL("fire_0003: 2층, 발화1층, 최고온도 335.0°C → IDR 0.0140, DCR 0.504, 수렴 → 'damage'(온도>300°C, IDR<0.0150).")
P("● 한계(아직 반영 안 한 불확실성)", bold=True)
BUL("콘크리트 피복 박리(spalling), 철근 온도 지연(가스온도≈철근온도로 단순화), 고온 크리프, 접합부(볼트·용접) "
    "조기파괴는 미반영 → 보수적으로 해석하거나 추후 정밀화 대상.")

# ============================= 5. OpenSees 대체 =============================
H("5. 화재 — OpenSees는 대체 가능한가", 1)
P("OpenSees는 UC Berkeley(PEER)의 오픈소스 비선형 유한요소(FE) 구조해석 엔진이다. 같은 역할을 하는 대체 도구:")
TABLE([["도구", "성격", "비고"],
       ["SAFIR", "화재-구조 전용 FE (리에주대)", "화재 열-구조 결합에 특화"],
       ["ANSYS / Abaqus", "상용 범용 FE", "재료 라이브러리 풍부, 사용자 서브루틴"],
       ["ZEUS-NL", "학술용 비선형 동해석", "지진해석에 주로 사용"]])
P("OpenSees를 택한 이유: 오픈소스(대량 무료), openseespy 파이썬 API 성숙, 열-구조 전용 요소(Thermal) 지원으로 "
  "2000+사건 자동 대량 해석에 적합.", italic=True)

# ============================= 6. 홍수 시뮬레이터 =============================
H("6. 홍수 — 시뮬레이터(SWMM·2D 천수방정식)는 무엇인가", 1)
P("● SWMM (EPA Storm Water Management Model) — 강우-유출(수문·수리) 모델", bold=True)
BUL("원리: 강우가 유역에 떨어져 일부는 침투(SCS-CN 방법), 나머지가 지표유출이 되어 건물 주변에 고이는(저류) 과정을 "
    "모사. 유출량 Q=(P−Ia)²/(P−Ia+S), S=25400/CN−254, Ia=0.2S (P=누적강우). 관거는 동적파(dynamic-wave) 루팅.")
BUL("실행: pyswmm 엔진, 루팅 15초·습윤 1분 스텝, 통수능 부족 시 지표 저류 허용(ALLOW_PONDING).")
BUL("출력: 건물 위치의 침수심 depth(t) 시계열(1분 간격). 1000개 사건.")
P("● 2D 천수방정식(Saint-Venant) 솔버 — 건물 주변 흐름 정밀화·검증", bold=True)
BUL("방정식: 수심평균 2D 천수방정식 U=[h, hu, hv] (수심·x운동량·y운동량)을 Rusanov 유한체적법으로 풂. "
    "Manning 마찰(n=0.03), 건물은 반사 장애물로 모델링 → 건물 전면 처오름(run-up)·모서리 가속을 계산.")
BUL("역할: SWMM 시계열을 건물 주변 처오름계수(약 1.1~1.3배)로 보정해 더 현실적인 하중을 만든다. 또한 이 솔버 자체의 "
    "정확도를 해석해(이론값)로 검증한다(아래).")

# ============================= 7. 홍수 초기조건/원리/예시 =============================
H("7. 홍수 — 초기조건과 원리, 예시", 1)
P("● 시나리오(초기조건) 입력", bold=True)
TABLE([["분류", "입력(범위)"],
       ["건물", "floors, floor_area_m2, floor_height_m, building_class, first_floor_elevation_m"],
       ["유역", "catchment_area_m2(9,200~46,000), curve_number(60~98), imperviousness(20~95%), ground_slope, drainage_capacity(5~50 mm/hr)"],
       ["강우", "return_period(2~100yr), storm_duration(60~360min), total_rainfall_mm, rain_pattern (IDF i=a/(t+b)^c 로 시간분포)"],
       ["외력", "river_peak_stage_m, river_rise_time_min, debris_factor, flow_obstruction(0~0.6)"]])
P("● 원리: 강우 시계열(IDF 곡선) → SCS-CN으로 유출량 → 저류노드(건물부지)에 물이 차며 침수심 상승 → 배수 통수능보다 "
  "유입이 크면 고임. 즉 강우·유역·배수만 주면 수문·수리 보존법칙이 침수심 시간변화를 결정한다.")
P("● 예시 — scenario_001", bold=True)
BUL("입력: 유역 22,976㎡, CN 91.3, 불투수 56%, 5년빈도 60분 총강우 85.9mm, 통수능 29.4 mm/hr.")
BUL("출력 침수심: t=0 0m → t=20분 ~0.022m → t=60분 첨두 0.1875m → t=150분 ~0m(배수). peak_depth_m=0.1875.")

# ============================= 8. 홍수 OpenSees 결합 =============================
H("8. 홍수 — OpenSees 결합변수 · 신뢰성", 1)
P("● 침수심 → 구조하중(ASCE 7-22 / FEMA P-259 표준식)", bold=True)
TABLE([["하중", "공식", "의미"],
       ["정수압 횡력", "½·ρ·g·h²·폭", "벽에 작용하는 수압(깊이 제곱에 비례)"],
       ["동수압(항력)", "½·Cd·ρ·v²·면적 (Cd=2.0)", "흐르는 물의 충격(유속 제곱)"],
       ["부력(양압력)", "ρ·g·h·바닥면적", "건물을 띄우는 힘(깊이에 비례)"]])
P("자중 W = 층수×면적×8 kPa. 이 하중들을 OpenSees 골조(탄성 보-기둥, f'c 24 MPa, E 27 GPa)에 적용해 응답을 푼다.")
P("● 결합한 변수와 손상등급", bold=True)
TABLE([["변수", "산출", "임계(damage_state)"],
       ["max_interstory_drift_ratio (IDR)", "횡력 하 수평변위/층고", "0.0033 / 0.0150 / 0.0400"],
       ["max_col_shear_dcr", "전단수요/용량 V/Vn (Vc=0.17√f'c·b·d, ACI 318)", "0.7 / 1.0 / 1.5"],
       ["flotation_ratio (부력비)", "부력/자중", "0.5 / 0.9 / 1.0"]])
P("등급: 붕괴=부력비≥1.0 또는 IDR≥0.04 또는 전단≥1.5 / 고위험=부력비≥0.9 등 / 손상=부력비≥0.5 등 / 그 외 정상.")
P("● 핵심 발견 — 홍수는 '부력 지배'", bold=True)
P("실제 GT에서 비정상 손상의 거의 전부가 부력비≥0.5에서 발생하고 IDR·전단 기여는 미미했다(비정상 187개 중 IDR≥0.0033은 "
  "0개). 즉 홍수 손상은 '건물이 뜨는가(부력/자중)'가 좌우하며, 부력은 침수심에 비례하므로 손상등급이 침수심으로 거의 "
  "결정된다. (GT 분포: 정상 813 / 손상 143 / 고위험 14 / 붕괴 30)", italic=True)
P("● 신뢰성 — 2D 솔버 해석해 검증", bold=True)
TABLE([["검증(이론해)", "조건", "L2 오차"],
       ["Ritter (마른바닥 댐붕괴)", "h0=10m, t=20s, nx=400", "0.95%"],
       ["Stoker (젖은바닥, 충격파)", "hL=10·hR=2m, t=20s, nx=600", "1.09%"],
       ["Ritter 고해상", "nx=800", "1.49%"]])
IMG("flood_2d_ritter_validation.png", w=6.0, cap="2D 솔버 Ritter(마른바닥) 검증 — 수치해 vs 해석해 (오차 0.95%)")
IMG("flood_2d_stoker_validation.png", w=6.0, cap="2D 솔버 Stoker(충격파) 검증 — 수치해 vs 해석해 (오차 1.09%)")
P("공학 근거: 강우-유출 SCS-CN, 구조하중 ASCE 7-22/FEMA P-259, 전단 ACI 318, 손상 임계 HAZUS. 2D 솔버는 HEC-RAS급 "
  "충격파 포착 벤치마크(Ritter·Stoker)로 ~1% 오차 검증. 1000사건 0 실패.", italic=True)

# ============================= 9. 신뢰성 종합 =============================
H("9. 신뢰성 종합", 1)
TABLE([["단계", "도구", "원리", "검증/근거"],
       ["화재 온도(대량)", "CFAST 7.7", "2층 존 모델(질량·에너지 ODE)", "Steckler 실험·FDS 4건 대조(r=0.967), ×2.23 보정"],
       ["화재 온도(정밀)", "FDS 6", "CFD Navier-Stokes+LES", "검증·보정 전용(4건)"],
       ["화재 구조", "OpenSees-Fire", "비선형 FE(P-Delta)", "EC2 kc·EC3 ky, HAZUS 임계"],
       ["홍수 침수", "SWMM + 2D SWE", "SCS-CN 유출 + Saint-Venant", "Ritter 0.95%·Stoker 1.09%"],
       ["홍수 구조", "OpenSees", "탄성 FE + 부력/횡력", "ASCE 7-22·ACI 318·HAZUS"]])
P("요약: 모든 GT 값은 검증된 시뮬레이터 사슬에서 물리적으로 유도되며(화재 2000·홍수 1000, 실패 0), 각 단계가 국제 "
  "표준·실험·해석해로 뒷받침된다. 일부 미반영 불확실성(화재: 박리·크리프·접합부 / 홍수: 동적 잔류)은 추후 정밀화 대상이다.", italic=True)

try:
    doc.save(str(OUT)); print("saved", OUT)
except PermissionError:
    alt = OUT.with_name(OUT.stem + "_v2.docx"); doc.save(str(alt)); print("[잠김] saved", alt)
