# -*- coding: utf-8 -*-
"""시뮬레이터 학습 문서: FDS·SWMM·OpenSees 입력조건·지배방정식·산출변수 상세.
  python code/generate_simulator_study_docx.py -> docs/SIMULATOR_study_FDS_SWMM_OpenSees.docx
"""
from __future__ import annotations
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "SIMULATOR_study_FDS_SWMM_OpenSees.docx"
NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x15, 0x65, 0xC0); MAROON = RGBColor(0x8B, 0x1A, 0x1A)
FONT = "Malgun Gothic"
doc = Document()
doc.styles["Normal"].font.name = FONT
doc.styles["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
doc.styles["Normal"].font.size = Pt(10.5)


def _kr(r):
    r.font.name = FONT; r.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def H(t, lvl=1, color=NAVY):
    h = doc.add_heading(level=lvl); r = h.add_run(t); _kr(r)
    if lvl <= 2: r.font.color.rgb = color
    return h


def P(t, bold=False, italic=False, size=10.5):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = bold; r.italic = italic
    r.font.size = Pt(size); _kr(r); return p


def BUL(t, lvl=0):
    p = doc.add_paragraph(style="List Bullet" if lvl == 0 else "List Bullet 2")
    r = p.add_run(t); r.font.size = Pt(10.5); _kr(r); return p


def EQ(t):
    """수식 블록 (가운데, 굵게, 남색)."""
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(t); r.bold = True; r.font.size = Pt(11); r.font.color.rgb = MAROON; _kr(r); return p


def TABLE(rows, widths=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ""; pr = c.paragraphs[0].add_run(str(val))
            pr.font.size = Pt(9 if i else 9.5); pr.bold = (i == 0); _kr(pr)
    doc.add_paragraph(); return t


# ===================== 표지 =====================
tp = doc.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = tp.add_run("재난 시뮬레이터 학습 노트"); r.bold = True; r.font.size = Pt(24); r.font.color.rgb = NAVY; _kr(r)
sp = doc.add_paragraph(); sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sp.add_run("FDS(화재 CFD) · SWMM(도시홍수 수문수리) · OpenSees(구조 FE)\n"
               "— 입력조건 · 지배방정식 · 산출변수의 의미와 유도 —"); r.font.size = Pt(12); _kr(r)
doc.add_paragraph()

# ===================== 0. 개요 =====================
H("0. 세 시뮬레이터 개관", 1)
P("재난 GT(정답 데이터)는 세 가지 검증된 시뮬레이터를 사슬로 연결해 만든다. 각 시뮬레이터는 '입력조건(사전조건) → "
  "지배방정식(보존법칙) → 산출변수'의 구조를 가진다. 공통 원리: 초기·경계 조건을 주면 물리 보존법칙(질량·운동량·"
  "에너지)이 나머지 변수의 시공간 변화를 결정한다.")
TABLE([["시뮬레이터", "분야", "푸는 방정식(핵심)", "대표 산출", "역할(우리 파이프라인)"],
       ["FDS", "화재 CFD(전산유체)", "Navier–Stokes + 에너지 + 화학종 (LES)", "온도·연기·유속장", "화재 → 가스/구획 온도"],
       ["SWMM", "도시 홍수(수문·수리)", "SCS-CN 유출 + 동적파 Saint–Venant", "유출량·침수심(수위)", "강우 → 침수심"],
       ["OpenSees", "구조 유한요소(FE)", "비선형 평형 K(u)u=F (+열변형)", "변위·부재력·손상", "온도/침수 → 구조손상"]])
P("이하 각 시뮬레이터를 (1) 무엇인가 (2) 사전 입력조건 (3) 지배방정식 (4) 산출변수의 의미·유도 순으로 정리한다. "
  "예시값은 본 프로젝트에서 실제로 사용한 값이다.", italic=True)

# ============================================================
# 1. FDS
# ============================================================
H("1. FDS (Fire Dynamics Simulator) — 화재 CFD", 1)
H("1-1. 무엇인가", 2, BLUE)
P("미국 NIST의 오픈소스 전산유체역학(CFD) 화재 시뮬레이터. 공간을 작은 직육면체 격자(셀)로 나누고, 각 셀에서 "
  "저마하수(low-Mach) 압축성 유동방정식을 풀어 화재로 인한 공기·연기의 온도·속도·농도를 시간에 따라 계산한다. "
  "난류는 LES(대와류모사)로, 연소는 혼합지배 모델로, 복사는 복사전달방정식으로 다룬다. 정밀하지만 무겁다.")
H("1-2. 사전 입력조건 (deck)", 2, BLUE)
TABLE([["입력 항목 (네임리스트)", "의미", "우리 사용 예시"],
       ["&MESH IJK, XB", "계산영역 크기 + 격자 분할(셀 크기 dx)", "80×8×6.5 m, dx=0.5m(=160×16×13셀)"],
       ["&TIME T_END", "시뮬레이션 시간", "180~240 s"],
       ["&MISC TMPA", "초기 주위 온도", "20 °C"],
       ["&REAC", "연료·연소 화학(연소열, 그을음·복사 분율)", "PROPANE, 연소열 50,000 kJ/kg, 복사분율 0.35, soot yield 0.02~0.05"],
       ["&MATL", "고체(벽) 재료 열물성", "콘크리트: 전도율 1.6 W/mK, 밀도 2300, 비열 0.88 kJ/kgK, 방사율 0.9"],
       ["&SURF (BURNER)", "발열면: 단위면적 열방출률 + 시간램프", "HRRPUA(=HRR/면적), RAMP_Q(성장→최성기→감쇠)"],
       ["&SURF (SUPPLY)/&VENT", "경계조건: 환기 공급속도, 개방/벽면", "종방향 환기 VEL=1~4 m/s, 출구 OPEN"],
       ["&OBST", "장애물·구조(벽, 아치 단면 등)", "터널 아치(계단식 OBST), 화원 받침"],
       ["&DEVC / &SLCF", "출력 지점(디바이스)/단면(슬라이스)", "천장 온도, x-z·x-y 연기 슬라이스"]])
P("초기조건: 정지 상태의 20°C 공기, 대기압. 경계조건: 입구 공급속도(환기), 출구 개방, 벽은 콘크리트(열 흡수). "
  "발화는 HRR(열방출률) 곡선으로 강제한다 — 즉 '얼마나 센 불이, 어디서, 언제'가 핵심 입력이다.", italic=True)
H("1-3. 지배방정식 (셀마다 매 시간스텝 풂)", 2, BLUE)
P("① 질량 보존(연속방정식)", bold=True)
EQ("∂ρ/∂t + ∇·(ρu) = 0")
P("ρ=공기 밀도, u=속도벡터. '들어온 질량 − 나간 질량 = 밀도 변화'.")
P("② 운동량 보존(Navier–Stokes)", bold=True)
EQ("∂(ρu)/∂t + ∇·(ρu⊗u) = −∇p̃ + (ρ−ρ∞)g + ∇·τ")
P("p̃=섭동 압력, g=중력(부력이 연기를 띄움), τ=점성+난류(LES 아격자) 응력. 연기 상승·플룸·환기 흐름을 만든다.")
P("③ 에너지 보존(엔탈피)", bold=True)
EQ("∂(ρh)/∂t + ∇·(ρhu) = Dp̄/Dt + q̇‴ − ∇·q̇″_rad − ∇·q̇″_cond")
P("h=엔탈피(≈cpT), q̇‴=단위부피 열방출(연소), q̇″_rad=복사열유속, q̇″_cond=전도. 이 식이 '온도'를 만든다.")
P("④ 화학종 수송(연기·산소·연료)", bold=True)
EQ("∂(ρYα)/∂t + ∇·(ρYαu) = ∇·(ρDα∇Yα) + ṁ‴α")
P("Yα=화학종 α의 질량분율(예: SOOT 그을음, O₂, 연료), Dα=확산계수, ṁ‴α=연소 생성/소모율. "
  "이 식이 '연기 농도'(SOOT 질량분율)를 만든다 — 우리 연기 확산 시각화의 근거.")
P("⑤ 상태방정식(저마하 이상기체) · 연소 · 난류 · 복사", bold=True)
BUL("상태식: p₀ = ρRT/W̄ (압력-밀도-온도 관계).")
BUL("연소: 혼합지배(eddy dissipation) 1단계 반응, 연료+산소→생성물+열(연소열). soot/CO 수율로 연기 생성.")
BUL("난류(LES): 큰 와류는 직접 계산, 격자보다 작은 난류는 아격자 점성(Deardorff)으로 모델.")
BUL("복사: 회색기체 복사전달방정식(RTE)으로 복사열유속 q̇″_rad 계산(연소열의 ~35%가 복사).")
P("벽 내부: 1차원 열전도 ∂T/∂t = (1/ρc)∂/∂x(k ∂T/∂x) 로 라이닝·벽 온도를 계산.")
H("1-4. 산출변수 — 의미와 유도", 2, BLUE)
TABLE([["산출 변수", "의미", "어느 방정식에서"],
       ["T(x,y,z,t)", "가스 온도장(°C)", "에너지 보존(③)"],
       ["u(x,y,z,t)", "유속장(연기·공기 흐름)", "운동량 Navier–Stokes(②)"],
       ["Yₛₒₒₜ (SOOT 질량분율)", "연기 농도(확산)", "화학종 수송(④)"],
       ["가시거리/소광계수", "연기에 의한 시야 감소", "soot 농도에서 광학식으로 환산"],
       ["천장 온도(Tc), 상층온도", "구획/터널 상부 고온층", "T장에서 특정 위치 추출(DEVC)"],
       ["벽/라이닝 표면온도", "구조해석 입력(가열)", "고체 1D 열전도"]])
P("우리 사용: 화재실 상층온도(구획)·터널 천장온도(Tc)·연기 슬라이스를 뽑아, 구조해석(OpenSees) 입력과 연기 "
  "시각화에 쓴다.", italic=True)

# ============================================================
# 2. SWMM
# ============================================================
H("2. SWMM (Storm Water Management Model) — 도시 홍수 수문·수리", 1)
H("2-1. 무엇인가", 2, BLUE)
P("미국 EPA의 표준 도시 우수(빗물) 관리 모델. 강우가 유역에 떨어져 일부는 땅에 스미고(침투) 나머지가 지표유출이 "
  "되어 관거·저류지로 흘러 수위가 변하는 과정을 모사한다. 크게 (A) 지표 유출 생성(수문), (B) 관망/노드 흐름 추적"
  "(수리) 두 단계다.")
H("2-2. 사전 입력조건 (.inp)", 2, BLUE)
TABLE([["입력 섹션", "의미", "우리 사용 예시"],
       ["[OPTIONS] FLOW_ROUTING", "흐름 추적 방법", "DYNWAVE(완전 동적파=Saint–Venant)"],
       ["[OPTIONS] INFILTRATION", "침투 모델", "CURVE_NUMBER(SCS-CN)"],
       ["[RAINGAGES]+[TIMESERIES]", "강우 시간분포(강우주상도)", "삼각형 hyetograph, 첨두 45~65 mm/hr, 60분"],
       ["[SUBCATCHMENTS]", "유역: 면적·불투수율·폭·경사", "9~15 ha, 불투수 75%"],
       ["[SUBAREAS]", "지표 조도(Manning)·저류깊이", "n_imperv 0.011, n_perv 0.10"],
       ["[INFILTRATION]", "유출곡선지수 CN, 건조시간", "CN 85"],
       ["[STORAGE]/[JUNCTIONS]", "노드: 표고·최대수심·저류곡선", "지하차도 새그(V형 깊이-면적 곡선)"],
       ["[CONDUITS]/[XSECTIONS]", "관거: 형상·크기·조도", "원형 배수관(통수능 제한)"],
       ["[OUTFALLS]", "방류 경계", "자유 방류"]])
P("초기조건: 마른 지표·빈 노드. 경계조건: 강우 입력(상류), 방류구(하류). '얼마나 비가, 얼마나 큰 유역에, 배수능력은 "
  "얼마인가'가 침수를 좌우하는 핵심 입력이다.", italic=True)
H("2-3. 지배방정식", 2, BLUE)
P("① 침투 — SCS 유출곡선지수(CN)법", bold=True)
EQ("S = 25400/CN − 254  (mm),   Iₐ = 0.2S,   Q = (P − Iₐ)² / (P − Iₐ + S)")
P("P=누적강우, S=최대 잠재보유량(CN이 클수록 작음=불투수), Iₐ=초기손실, Q=누적 유출깊이. 비의 얼마가 유출되는지 결정.")
P("② 지표 유출 — 비선형 저수지(Manning 지표류)", bold=True)
EQ("A∂d/∂t = A·i − A·f − Q_out,   Q_out = (W/n)·(d − d_p)^(5/3)·√S")
P("d=지표 물깊이, i=강우강도, f=침투율, W=유역폭, n=조도, d_p=저류깊이, S=경사. 유역에서 유출 수문곡선 Q(t)를 만든다.")
P("③ 관망/노드 흐름 — 동적파(완전 Saint–Venant 1D)", bold=True)
EQ("연속:  ∂A/∂t + ∂Q/∂x = 0")
EQ("운동량:  ∂Q/∂t + ∂(Q²/A)/∂x + gA·∂H/∂x + gA·S_f = 0,   S_f = n²Q|Q| / (A²R^(4/3))")
P("A=흐름 단면적, Q=유량, H=수위, S_f=마찰경사(Manning), R=수리반경. 관거·수로의 수위·유량을 시공간으로 추적.")
P("④ 저류노드 연속(우리 지하차도 새그)", bold=True)
EQ("A_s(d)·dd/dt = ΣQ_in − ΣQ_out")
P("A_s(d)=수심 d에서의 수면적(저류곡선). 유입(유출수)−유출(배수)이 수위 d를 올린다. 지하차도 침수심이 여기서 나온다.")
H("2-4. 산출변수 — 의미와 유도", 2, BLUE)
TABLE([["산출 변수", "의미", "어느 방정식에서"],
       ["유출 수문곡선 Q(t)", "유역에서 나온 유출량(㎥/s)", "침투(①)+지표유출(②)"],
       ["노드 수심 d(t) / 수위 H(t)", "침수심(=수면−바닥)", "저류 연속(④)/동적파(③)"],
       ["관거 유량·유속 Q,v(t)", "배수관 흐름", "동적파(③)"],
       ["첨두 침수심·도달시간", "최대 침수, 위험수심 도달시각", "d(t)에서 추출"]])
P("우리 사용: 저류노드(건물 부지 / 지하차도 새그)의 수심 d(t) = 침수심. 이것이 구조해석 입력(홍수하중)과 침수 GIF의 "
  "근거다.", italic=True)

# ============================================================
# 3. OpenSees
# ============================================================
H("3. OpenSees — 비선형 구조 유한요소(FE) 해석", 1)
H("3-1. 무엇인가", 2, BLUE)
P("UC Berkeley(PEER)의 오픈소스 구조해석 엔진. 건물·골조를 절점(node)과 요소(element)로 나누고, 외력(중력·열·홍수)"
  "하에서 '내력=외력'이 되는 평형 변위를 비선형 반복(Newton-Raphson)으로 찾는다. 재료의 비선형 응력-변형, 고온 강도"
  "저하, 2차(P-Delta) 효과를 반영한다.")
H("3-2. 사전 입력조건", 2, BLUE)
TABLE([["입력 범주", "의미", "우리 사용 예시"],
       ["절점·요소(형상)", "골조 기하: 기둥·보 격자, 경계조건", "2D RC 모멘트골조, 기초 고정, 기둥 0.35+0.04·층수 m"],
       ["단면(fiber section)", "RC 단면을 콘크리트·철근 섬유로 적분", "FiberThermal, 철근 면당 3개"],
       ["재료(constitutive)", "응력-변형 법칙(+온도 의존)", "Concrete02Thermal(f'c −30MPa), Steel01Thermal(fy 400MPa, E 200GPa)"],
       ["요소·적분", "보-기둥 요소, 적분점, 기하변환", "dispBeamColumnThermal, Lobatto 5점, P-Delta"],
       ["하중", "중력(고정+활하중) + 재해하중", "중력 ~8 kPa, 화재 beamThermal(부재온도), 홍수 횡력·부력"],
       ["해석 설정", "적분기·수렴판정·알고리즘", "LoadControl(10증분), NormDispIncr 1e-4, Newton(→ModifiedNewton/LineSearch)"]])
P("초기조건: 무응력 상태에 먼저 중력하중을 가해 평형(초기 응력)을 만든 뒤, 재해하중(열/홍수)을 증분으로 올린다. "
  "'어떤 골조에, 어떤 재료로, 어떤 하중을' 주는가가 핵심이다.", italic=True)
H("3-3. 지배방정식", 2, BLUE)
P("① 비선형 평형 (유한요소 기본식)", bold=True)
EQ("K(u)·u = F_ext   →   Newton 반복:  K_T·Δu = R,   R = F_ext − F_int(u)")
P("K(u)=강성(변위 의존, 비선형), u=절점변위, F_ext=외력, F_int=내력, K_T=접선강성, R=잔차. R≈0이 될 때까지 반복(수렴 실패=붕괴 신호).")
P("② 화재: 열-기계 결합(열변형 + 온도 강도저하)", bold=True)
EQ("ε_total = ε_mech + ε_th,   ε_th = α·ΔT")
P("부재가 가열되면 열팽창변형 ε_th가 생기는데, 양단이 구속되면 팽창 못 해 내부에 큰 축력·휨이 생긴다(이게 화재 변형의 핵심). "
  "동시에 재료 강도가 온도로 감소한다(EC2 콘크리트 kc(T), EC3 강재 ky(T)).")
P("③ 단면 적분(fiber) → 부재력", bold=True)
EQ("N = ∫_A σ(ε,T) dA,   M = ∫_A σ(ε,T)·y dA")
P("단면을 섬유로 나눠 각 섬유의 응력 σ(변형·온도 함수)를 적분해 축력 N·휨모멘트 M을 얻는다. 고온일수록 σ가 작아진다(kc·ky).")
P("④ 기둥 용량(축력 DCR) · 전단 용량", bold=True)
EQ("P_nT = 0.85·k_c(T)·f'c·A_c + k_y(T)·f_y·A_s,   DCR_axial = N / P_nT")
EQ("V_c = 0.17·√f'c·b·d  (ACI 318),   DCR_shear = V / (1.5·V_c)")
P("P_nT=고온 기둥 압축용량(콘크리트+철근, 온도로 감소), V_c=전단강도. 수요(N,V)를 용량으로 나눈 DCR≥1이면 부재 파괴.")
P("EC2 k_c(T): 20°C 1.0 → 300°C 0.85 → 500°C 0.60 → 700°C 0.30 → 900°C 0.08. "
  "EC3 k_y(T): 400°C 1.0 → 500°C 0.78 → 600°C 0.47 → 700°C 0.23 → 800°C 0.11.")
H("3-4. 산출변수 — 의미와 유도", 2, BLUE)
TABLE([["산출 변수", "의미", "유도 방정식"],
       ["절점 변위 u", "골조 변형", "평형 K u = F (①)"],
       ["최대 층간변위비 IDR", "층 상대수평변위/층고 = 변형 심각도", "IDR = (u_상 − u_하)/h"],
       ["기둥 축력 DCR", "축방향 수요/용량(화재 기둥파괴)", "N / P_nT (④)"],
       ["기둥 전단 DCR", "전단 수요/용량(홍수 횡력)", "V / (1.5 V_c) (④)"],
       ["부력비(flotation)", "부력/자중(홍수 부상)", "ρgh·면적 / W"],
       ["열수렴 여부", "해 수렴 실패=중력 못 버팀=붕괴", "Newton 반복 수렴 플래그"],
       ["손상등급(GT 라벨)", "normal/damage/high_risk/collapse", "IDR·DCR·부력비에 HAZUS식 임계 적용"]])
P("우리 사용: FDS/CFAST 온도 또는 SWMM 침수심을 하중으로 넣어 IDR·DCR·부력비·수렴여부를 얻고, 임계규칙으로 "
  "손상등급(GT)을 매긴다.", italic=True)

# ============================================================
# 4. 세 시뮬레이터의 연결
# ============================================================
H("4. 세 시뮬레이터의 연결 (우리 파이프라인)", 1)
P("재해 구동변수(화재=온도, 홍수=침수심)를 앞단 시뮬레이터가 만들고, 그 값을 구조해석(OpenSees)에 하중으로 넘겨 "
  "손상을 산출한다. 즉 '재해 물리 → 구조 응답 → 손상등급'의 인과 사슬이다.")
TABLE([["재해", "1단계 (재해 물리)", "전달 변수", "2단계 (구조)", "최종 산출"],
       ["화재", "FDS/CFAST → 가스·구획 온도", "부재 온도 T(가열)", "OpenSees 열-구조", "IDR·기둥축력DCR·수렴 → 손상등급"],
       ["홍수", "SWMM → 침수심 d(t)", "정수압 횡력·부력", "OpenSees 정적", "IDR·전단DCR·부력비 → 손상등급"]])
P("핵심 통찰: 어느 시뮬레이터든 '초기·경계 조건을 주면 보존법칙(질량·운동량·에너지·평형)이 나머지를 결정'한다는 "
  "공통 구조를 가진다. 우리 PINN/대리모델은 이 무거운 사슬을 가벼운 학습모델로 대체하려는 것이다.", italic=True)

try:
    doc.save(str(OUT)); print("saved", OUT)
except PermissionError:
    alt = OUT.with_name(OUT.stem + "_v2.docx"); doc.save(str(alt)); print("[잠김] saved", alt)
