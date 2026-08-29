# -*- coding: utf-8 -*-
"""재난 시나리오 시뮬레이터 구축·데이터 산출 PPT (3개 시나리오: C/L 가스, D 물류창고, E 터널)."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

BASE = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션")
FIG = BASE / "ppt_fig"
OUT = BASE / "재난시뮬레이터_데이터산출.pptx"

NAVY = RGBColor(0x1F, 0x38, 0x64); ACC = RGBColor(0xC0, 0x39, 0x21)
GREY = RGBColor(0x55, 0x55, 0x55); LT = RGBColor(0xF2, 0xF5, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF); INK = RGBColor(0x20, 0x28, 0x38)
FONT = "맑은 고딕"

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _set(run, size, bold=False, color=INK, italic=False):
    run.font.size = Pt(size); run.font.bold = bold; run.font.name = FONT
    run.font.color.rgb = color; run.font.italic = italic


def rect(sl, x, y, w, h, fill=None, line=None):
    from pptx.enum.shapes import MSO_SHAPE
    sp = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sp.shadow.inherit = False
    if fill is None: sp.fill.background()
    else: sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None: sp.line.fill.background()
    else: sp.line.color.rgb = line; sp.line.width = Pt(1)
    return sp


def tb(sl, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    tb = sl.shapes.add_textbox(x, y, w, h); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    return tf


def header(sl, title, tag=None):
    rect(sl, 0, 0, SW, Inches(0.95), fill=NAVY)
    rect(sl, 0, Inches(0.95), SW, Pt(3), fill=ACC)
    tf = tb(sl, Inches(0.5), Inches(0.12), Inches(11.5), Inches(0.72), MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]; r = p.add_run(); r.text = title; _set(r, 24, True, WHITE)
    if tag:
        t2 = tb(sl, Inches(10.4), Inches(0.2), Inches(2.6), Inches(0.55), MSO_ANCHOR.MIDDLE)
        t2.paragraphs[0].alignment = PP_ALIGN.RIGHT
        r = t2.paragraphs[0].add_run(); r.text = tag; _set(r, 12, True, RGBColor(0xF0, 0xA5, 0x3A))


def bullets(sl, x, y, w, h, items, size=13, gap=6):
    tf = tb(sl, x, y, w, h)
    for i, it in enumerate(items):
        lvl, txt = it if isinstance(it, tuple) else (0, it)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap); p.level = lvl
        r = p.add_run(); r.text = ("• " if lvl == 0 else "– ") + txt
        _set(r, size - lvl, lvl == 0 and False, INK)
        if lvl == 0:
            r.font.color.rgb = INK
    return tf


def img(sl, path, x, y, w=None, h=None):
    p = FIG / path
    if p.exists():
        return sl.shapes.add_picture(str(p), x, y, width=w, height=h)
    rect(sl, x, y, w or Inches(4), h or Inches(3), fill=LT, line=GREY)


def table(sl, x, y, w, rows, colw, size=11, head_fill=NAVY):
    nr, nc = len(rows), len(rows[0])
    from pptx.util import Emu
    h = Inches(0.34) * nr
    gt = sl.shapes.add_table(nr, nc, x, y, w, h).table
    for j, cw in enumerate(colw): gt.columns[j].width = cw
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = gt.cell(i, j); c.margin_left = Inches(0.06); c.margin_right = Inches(0.04)
            c.margin_top = Inches(0.02); c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            para = c.text_frame.paragraphs[0]; r = para.add_run(); r.text = str(val)
            if i == 0:
                c.fill.solid(); c.fill.fore_color.rgb = head_fill; _set(r, size, True, WHITE)
            else:
                c.fill.solid(); c.fill.fore_color.rgb = WHITE if i % 2 else LT
                _set(r, size, j == 0, INK)
    return gt


def newslide():
    return prs.slides.add_slide(BLANK)


# ================= 1. TITLE =================
s = newslide(); rect(s, 0, 0, SW, SH, fill=NAVY)
rect(s, 0, Inches(4.55), SW, Pt(3), fill=ACC)
tf = tb(s, Inches(1), Inches(2.4), Inches(11.3), Inches(2), MSO_ANCHOR.BOTTOM)
r = tf.paragraphs[0].add_run(); r.text = "재난 시나리오 시뮬레이터 구축 및 데이터 산출"; _set(r, 34, True, WHITE)
tf2 = tb(s, Inches(1), Inches(4.7), Inches(11.3), Inches(1.6))
for i, t in enumerate(["FDS(CFD) 기반 3개 시나리오 시뮬레이터  ·  입력변수 · 산출 시계열 데이터 · 조건 민감도",
                       "시나리오 C/L 가스누출·폭발   ·   D 물류창고 화재   ·   E 터널 방음구조체 화재"]):
    p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph(); p.space_after = Pt(6)
    r = p.add_run(); r.text = t; _set(r, 15, i == 1, RGBColor(0xC5, 0xD2, 0xE8))
tf3 = tb(s, Inches(1), Inches(6.6), Inches(11), Inches(0.5))
r = tf3.paragraphs[0].add_run(); r.text = "ETRI · 2026"; _set(r, 12, False, RGBColor(0x90, 0xA0, 0xC0), True)

# ================= 2. 개요/매핑 =================
s = newslide(); header(s, "1. 개요 — 시나리오 ↔ 시뮬레이터 매핑", "OVERVIEW")
bullets(s, Inches(0.5), Inches(1.2), Inches(12.3), Inches(1.0), [
    "게재 시나리오 프레임워크(2.2 C/L · 2.3 D · 2.4 E)의 핵심 물리단계를 FDS(CFD)로 구현하고, 상태판정·CPT·피해규모 산정에 투입할 시계열 데이터를 산출함.",
], size=13.5)
table(s, Inches(0.5), Inches(2.1), Inches(12.3), [
    ["시나리오", "기본 골격(요지)", "구현 시뮬레이터(재현 사례)", "핵심 산출"],
    ["C/L 가스누출·폭발", "파단→누출량 산정→FDS 확산→가스축적[S]→점화·폭발 CPT→피해[D]",
     "교량붕괴 가스관 파단 메탄확산 (파단 4단계×바람 4단계)", "메탄농도장·가연성 가스운(LEL/UEL)"],
    ["D 물류창고 화재", "발화[T]+감지·경보 지연[S]→초기진화 실패[F]→FDS→전면연소[D]",
     "이천 쿠팡 물류센터 (B2~4F, 스프링클러 민감도)", "층별 온도·연기·확산타이밍"],
    ["E 터널 화재", "차량화재[D]→PMMA/제연 입력→FDS→방음구조체 연소·연기축적[S]",
     "제2경인 방음터널 (PMMA, 바람/제연 민감도)", "천장온도·연기·가시거리·CO"],
], [Inches(2.1), Inches(4.3), Inches(3.5), Inches(2.4)], size=11)
bullets(s, Inches(0.5), Inches(5.6), Inches(12.3), Inches(1.6), [
    "공통 방법론: 저마하 Navier–Stokes LES(FDS6), 혼합분율 연소/화학종 이송, 대표 단면 도메인 + 조건(파단·바람·환기·스프링클러) 민감도 실험.",
    "산출물: 2D 단면·3D 씬 시각화(GIF/스틸), 지점별 시계열(온도/농도/가시거리), 조건별 규모 정량(히트맵) → 하위 상태판정·CPT 입력.",
], size=12.5)

# ================= 3. 공통 방법론 =================
s = newslide(); header(s, "2. 공통 방법론 — FDS 기반 데이터 산출 파이프라인", "METHOD")
bullets(s, Inches(0.5), Inches(1.2), Inches(7.4), Inches(4.6), [
    "① 입력 구성: 도메인 형상(건물·도로·구조체) + 발화/누출원 + 동적 환경(기온·풍속·풍향·환기)",
    "② FDS 계산: 3D 격자에서 온도·유동·화학종(연기 soot / 메탄) 시공간장 산출",
    "③ 상태 판정: 물리 임계값으로 상태 구분",
    (1, "가스: 가연한계 LEL 5% / UEL 15% → 가연성 가스운"),
    (1, "화재: 온도(600/1000 ℃), 연기·가시거리(10 m), CO"),
    "④ 조건 민감도: 파단등급·풍속·환기·스프링클러를 변수로 다중 실행",
    "⑤ 산출 데이터: 시계열·필드·정량지표 → 상태판정[S]·전이확률 CPT·피해규모[D] 입력",
    "⑥ 신뢰성: 격자해상도 D*/δx(5 내외), 물리 상관식(임계풍속 등) 대조, FDS 검증이력",
], size=13)
# 파이프라인 박스
xs = Inches(8.15); yb = Inches(1.35); bw = Inches(4.6); bh = Inches(0.62)
steps = [("입력", "형상·발화/누출원·기상", LT), ("FDS 계산", "온도·연기·가스 시공간장", RGBColor(0xDBE7F5 >> 16 & 255, 0xDBE7F5 >> 8 & 255, 0xDBE7F5 & 255)),
         ("상태 판정", "LEL/UEL · 온도 · 가시거리", LT), ("CPT 입력", "P(폭발)·P(전면연소)", RGBColor(0xF6E0D8 >> 16 & 255, 0xF6E0D8 >> 8 & 255, 0xF6E0D8 & 255)),
         ("피해규모[D]", "과압·열·연기 → 인적·물적", RGBColor(0xF6D0C8 >> 16 & 255, 0xF6D0C8 >> 8 & 255, 0xF6D0C8 & 255))]
for i, (t1, t2, col) in enumerate(steps):
    y = yb + i * Inches(0.92)
    rect(s, xs, y, bw, bh, fill=col, line=NAVY)
    tf = tb(s, xs + Inches(0.1), y, bw - Inches(0.2), bh, MSO_ANCHOR.MIDDLE)
    r = tf.paragraphs[0].add_run(); r.text = f"{t1}"; _set(r, 13, True, NAVY)
    r2 = tf.paragraphs[0].add_run(); r2.text = f"   {t2}"; _set(r2, 10.5, False, GREY)
    if i < len(steps) - 1:
        a = tb(s, xs + bw/2 - Inches(0.2), y + bh - Inches(0.02), Inches(0.5), Inches(0.32))
        a.paragraphs[0].alignment = PP_ALIGN.CENTER; r = a.paragraphs[0].add_run(); r.text = "▼"; _set(r, 12, True, ACC)


# ---- 시나리오별 슬라이드 헬퍼 ----
def scenario_intro(code, title, frame, var_rows, out_items, tag):
    s = newslide(); header(s, f"3. 시나리오 {code} — {title}", tag)
    # 기본 골격
    rect(s, Inches(0.5), Inches(1.15), Inches(12.3), Inches(0.7), fill=LT, line=NAVY)
    tf = tb(s, Inches(0.65), Inches(1.18), Inches(12), Inches(0.64), MSO_ANCHOR.MIDDLE)
    r = tf.paragraphs[0].add_run(); r.text = "기본 골격  "; _set(r, 12, True, NAVY)
    r2 = tf.paragraphs[0].add_run(); r2.text = frame; _set(r2, 11.5, False, INK)
    # 입력 변수 표
    t3 = tb(s, Inches(0.5), Inches(2.05), Inches(6), Inches(0.4))
    r = t3.paragraphs[0].add_run(); r.text = "▶ 시뮬레이터 입력 변수 (고려·반영)"; _set(r, 13, True, ACC)
    table(s, Inches(0.5), Inches(2.5), Inches(6.5), var_rows, [Inches(2.3), Inches(4.2)], size=10.5)
    # 산출 데이터
    t4 = tb(s, Inches(7.3), Inches(2.05), Inches(5.5), Inches(0.4))
    r = t4.paragraphs[0].add_run(); r.text = "▶ 산출 데이터 (하위 시나리오 투입)"; _set(r, 13, True, ACC)
    bullets(s, Inches(7.3), Inches(2.5), Inches(5.5), Inches(4.5), out_items, size=12, gap=7)
    return s


# ================= 4. 시나리오 C/L 가스 =================
scenario_intro(
    "C/L", "매설 가스관 파단 → 가스 누출·축적 → 폭발",
    "상위 파단상태 인계 → 누출량 산정 → FDS 확산해석 → 가스 누출·축적[S] → 점화·폭발 CPT → 폭발 피해규모[D]",
    [["변수 그룹", "구현 내용 / 값"],
     ["파단(누출) 조건", "개구면적·관내압·관경을 누출률로 환산 → 4단계(0.4/1.0/2.0/3.5 kg/m²/s)"],
     ["가스 물성", "도시가스=메탄(공기보다 가벼움, 부력 상승) · LEL 5% / UEL 15%"],
     ["공간 정보", "붕괴 상판·교각·잔해·주변 건물(도메인 36×18×15 m, dx=0.5)"],
     ["기상 조건", "종방향 풍속 4단계(0/2/4/6 m/s) · 외기온"],
     ["점화원(후속)", "차량·전기설비·작업활동 → 폭발 CPT 단계에서 결합"]],
    ["시공간 메탄 농도장 CH₄(x,y,z,t)",
     (1, "지점별 농도 시계열(상판하부·플룸·가로)"),
     "가연성 가스운 확산·축적 상태(LEL/UEL 구분)",
     (1, "인화성 영역 규모 시계열 · 정체 위치"),
     "조건별(파단×바람) 가연성 가스운 규모 정량",
     "→ P(폭발|가스축적, 점화원, 공간) CPT 입력",
     "→ 과압·열영향 범위 → 피해규모[D]"],
    "SCENARIO C/L")

# C/L 데이터 슬라이드
s = newslide(); header(s, "3. 시나리오 C/L — 산출 데이터: 시계열 · 확산 시각화", "SCENARIO C/L")
img(s, "ts_gas.png", Inches(0.4), Inches(1.15), w=Inches(6.5))
img(s, "gas_3d.png", Inches(7.05), Inches(1.1), w=Inches(6.0))
bullets(s, Inches(0.4), Inches(5.5), Inches(12.5), Inches(1.7), [
    "좌: 지점별 메탄 농도 시계열(인화한계 5–15% 밴드) + 가연성 가스운 규모 시계열 — [S] 상태판정·CPT 입력값.",
    "우: 3D 씬(붕괴 상판 아래 인화성 정체=빨강). 메탄은 부력으로 상승하되 상판 하부에 축적되어 밀폐 폭발위험 포켓 형성.",
], size=12)

# C/L 매트릭스 슬라이드
s = newslide(); header(s, "3. 시나리오 C/L — 조건 민감도: 파단 4단계 × 바람 4단계 (16)", "SCENARIO C/L")
img(s, "matrix_gas_4x4.png", Inches(0.3), Inches(1.15), w=Inches(8.7))
img(s, "matrix_gas_heatmap.png", Inches(9.2), Inches(1.5), w=Inches(3.9))
bullets(s, Inches(0.3), Inches(6.35), Inches(12.7), Inches(1.0), [
    "파단 심각도↑ → 가연성 가스운 급증(무풍 24→164셀). 바람↑ → 플룸이 하류로 기울며 희석(구름 축소). 최악=심각파단+무풍.",
], size=12)

# C/L 가스 종류 비교 슬라이드
s = newslide(); header(s, "3. 시나리오 C/L — 가스 종류별 확산 비교 (메탄·프로판·수소)", "SCENARIO C/L")
img(s, "gas_type_sections.png", Inches(0.35), Inches(1.15), w=Inches(8.35))
img(s, "gas_type_flam.png", Inches(8.85), Inches(1.7), w=Inches(4.3))
bullets(s, Inches(0.35), Inches(6.25), Inches(12.7), Inches(1.1), [
    "메탄(경량)=부력 상승·상판하부 축적 / 프로판(LPG·중량)=바닥 정체·수평 확산(저지대 체류 위험) / 수소(초경량·인화 4–75%)=급상승·광범위 가연영역.",
    "동일 누출률에서도 가스 물성(밀도·인화한계)에 따라 축적 위치·가연성 구름 규모가 상이 → 가스 종류별 CPT 조건 분기 및 대응 차별화.",
], size=11.5)

# ---- C/L 점화·폭발 방안 슬라이드 ----
s = newslide(); header(s, "3. 시나리오 C/L — [방안] 점화·폭발 전이 및 피해규모 산정", "SCENARIO C/L")
bullets(s, Inches(0.5), Inches(1.15), Inches(6.7), Inches(4.4), [
    "① 점화 전이확률 P(폭발 | 가스축적, 점화원, 공간)",
    (1, "FDS 가연성 가스운(LEL/UEL 체적·위치·지속시간) 입력"),
    (1, "점화원: 차량·전기설비·작업활동의 위치·발생확률"),
    (1, "공간 구속도·장애물 → deflagration/DDT 가능성 가중"),
    "② 폭발 규모·과압 산정 방안",
    (1, "가연성 가스운 질량 × 연소에너지 → TNT 등가법"),
    (1, "TNO Multi-Energy · BST(구속도별 곡선) 적용 가능"),
    (1, "고급: FDS 연소(REAC) 직접 모사로 deflagration 과압장"),
    "③ 피해규모[D]",
    (1, "과압 임계(유리 1 / 부분손상 7 / 심각 20 / 인명 35 kPa)×거리"),
    (1, "열복사 범위 + 시간대별 체류인구 → 인적·물적 피해"),
], size=12.5, gap=5)
img(s, "vce_overpressure.png", Inches(7.35), Inches(1.3), w=Inches(5.6))
rect(s, Inches(7.35), Inches(5.75), Inches(5.6), Inches(1.15), fill=LT, line=NAVY)
tf = tb(s, Inches(7.5), Inches(5.8), Inches(5.35), Inches(1.05), MSO_ANCHOR.MIDDLE)
r = tf.paragraphs[0].add_run(); r.text = "흐름  "; _set(r, 11, True, NAVY)
r2 = tf.paragraphs[0].add_run()
r2.text = "가연성 가스운[S] → (점화원·공간) CPT → 폭발규모(VCE) → 과압·열 등고선 → 피해[D]"
_set(r2, 10.5, False, INK)
tf2 = tb(s, Inches(0.5), Inches(6.15), Inches(6.7), Inches(1.0))
r = tf2.paragraphs[0].add_run()
r.text = "※ 우측은 예시(η=0.05, Kinney-Graham). 앞 단계 FDS 가연성 가스운 규모(파단×바람 매트릭스)를 질량으로 환산해 곡선을 산출."
_set(r, 10.5, False, GREY, True)

# ================= 5. 시나리오 D 물류창고 =================
scenario_intro(
    "D", "물류창고 발화 → 초기 진화 실패 → 전면 연소",
    "발화[T] + 감지·경보 지연[S] → 초기 진화 실패확률[F] → 가연성 단열재·고밀도 적재·공간조건 → FDS → 전면 연소[D]",
    [["변수 그룹", "구현 내용 / 값"],
     ["발화 조건", "지하 2층 전기발화(선반 콘센트) · 순차 발화로 확산 재현"],
     ["초기진화(CPT)", "스프링클러 작동상태 → 화세 억제계수(미작동 vs 작동 0.35배)"],
     ["가연성 단열재", "우레탄 샌드위치패널 파사드 = 층간 2차 확산 경로"],
     ["적재/화재하중", "랙 HRRPUA(대표 화재하중) · 고밀도 적재"],
     ["창고 형상·환기", "B2~4F 6층·수직 샤프트·배연구(73,800셀, dx=0.4)"]],
    ["시공간 온도·연기장 T(x,y,z,t)",
     (1, "층별(B2→4F) 온도 시계열 · 확산 타이밍"),
     "연기 충전·연기층 형성 상태",
     "부분/확대/전면연소 상태 판정",
     "조건별(스프링클러) 연기·확산 정량(61% 감소)",
     "→ 초기진화 성공/실패 CPT · 전면연소[D]",
     "→ 재고·내장재 연소 → 피해규모"],
    "SCENARIO D")

s = newslide(); header(s, "3. 시나리오 D — 산출 데이터 & 조건 민감도(스프링클러)", "SCENARIO D")
img(s, "ts_coupang.png", Inches(0.4), Inches(1.15), w=Inches(6.3))
img(s, "coupang_param.png", Inches(6.95), Inches(1.15), w=Inches(6.1))
bullets(s, Inches(0.4), Inches(5.7), Inches(12.6), Inches(1.5), [
    "좌: 층별 온도 시계열 — 지하 발화 후 샤프트를 통해 전 층 180–250 ℃ 도달(전면연소 확산 타이밍 정량).",
    "우: 스프링클러 미작동 vs 작동 — 작동 시 단면 평균 연기 61% 감소, 최고온도 993→562 ℃ (초기진화 CPT 근거).",
], size=12)

# D 파라메트릭 상세 슬라이드 (초기진화×단열재×적재밀도)
s = newslide(); header(s, "3. 시나리오 D — 파라메트릭: 초기진화 × 가연성단열재 × 적재밀도 (5조건)", "SCENARIO D")
img(s, "param_coupang_matrix.png", Inches(0.3), Inches(1.15), w=Inches(8.15))
img(s, "param_coupang_bars.png", Inches(8.55), Inches(1.7), w=Inches(4.55))
bullets(s, Inches(0.3), Inches(6.25), Inches(12.8), Inches(1.1), [
    "단면 평균 연기농도(×10⁻³): ①기준 3.44 → ②초기진화성공 1.31(−62%) · ③단열재제거 1.96(−43%) · ④저밀도 2.63(−24%) · ⑤복합최선 0.35(−90%).",
    "평균온도(℃): 269 → 153·158·245 → 62. 가연성 단열재=층간 2차 확산 경로, 고밀도=화재하중 → 인자별 저감효과 정량 확인(초기진화 CPT·피해규모 근거).",
], size=11)

# ================= 6. 시나리오 E 터널 =================
scenario_intro(
    "E", "터널 차량 화재 → 방음구조체 연소 → 연기 축적",
    "차량 추돌[교통 인계] → 차량 화재[D] → PMMA/제연·배연 입력 → FDS → 방음구조체 연소 확대[D] · 연기 축적[S]",
    [["변수 그룹", "구현 내용 / 값"],
     ["차량 화재", "폐기물 트럭 대표 HRR 12 MW · 성장곡선(50 s)"],
     ["방음구조체(PMMA)", "화원-방음판 거리·PMMA 착화/연소 → 순차 발화 0.8 m/s(이동 화염전선)"],
     ["터널 형상·기류", "아치(마제형) 140×10×8 m · 외기 5 ℃(12월)"],
     ["제연·배연 상태", "정상/부분/실패 → 종방향 풍속 0/2.5/5 m/s"],
     ["격자", "89,600셀(dx=0.5) · D*/δx≈5.2"]],
    ["천장 온도 T(x,t) · 확산 전선",
     "연기농도(soot) · 연기층 높이",
     "머리높이 가시거리(대피 한계 10 m)",
     (1, "CO 농도(확장 가능)"),
     "방음구조체 연소 확대 상태(전면 관여 시각)",
     "조건별(풍속/제연) 연기·가시 정량",
     "→ 연기 축적[S] · 대피·피해규모"],
    "SCENARIO E")

s = newslide(); header(s, "3. 시나리오 E — 산출 데이터 & 조건 민감도(바람/제연)", "SCENARIO E")
img(s, "ts_tunnel.png", Inches(0.35), Inches(1.15), w=Inches(7.0))
img(s, "tunnel_param.png", Inches(7.5), Inches(1.15), w=Inches(5.6))
bullets(s, Inches(0.35), Inches(5.7), Inches(12.7), Inches(1.5), [
    "좌: 천장 온도 확산 전선(전 구간 관여) + 머리높이 가시거리 시계열(전 구간 ~0 → 대피 제약).",
    "우: 종방향 풍속(제연) 0/2.5/5 m/s — 임계풍속(≈1.7 m/s) 초과 시 상류 역기류 억제·하류 편향. 제연 상태별 데이터 생성.",
], size=12)

# E 연기 축적 2D 단면 슬라이드 (제연×풍속)
s = newslide(); header(s, "3. 시나리오 E — 연기 단면(2D): 제연(실패/작동) × 풍속 3단계", "SCENARIO E")
img(s, "param_tunnel_exhaust.png", Inches(0.3), Inches(1.15), w=Inches(9.3))
import csv as _csv
_csvp = Path("/mnt/c/ubuntu/PINN_CODEX/Simulater_v1.0/datasets/tunnel_soundbarrier_fds/viz/tunnel_smoke_metrics.csv")
if _csvp.exists():
    _rows = [r for r in _csv.reader(open(_csvp))]
    _short = [[r[1], r[2], r[3], r[6]] for r in _rows]      # 제연·풍속·점유포화·가시거리
    _short[0] = ["제연", "풍속", "점유포화%", "가시m"]
    table(s, Inches(9.75), Inches(1.5), Inches(3.4), _short, [Inches(1.1), Inches(0.75), Inches(0.95), Inches(0.6)], size=9)
bullets(s, Inches(9.6), Inches(4.7), Inches(3.6), Inches(2.4), [
    "제연 실패=전 단면 연기충전(대피높이 아래까지)",
    "제연 작동=상부 배출→대피구역 청정",
    "무풍+제연 시 최대 청정(0.1%)",
], size=10.5, gap=5)
bullets(s, Inches(0.3), Inches(6.35), Inches(9.3), Inches(1.0), [
    "파선=대피높이(2.5 m), 적색=화원(트럭). 제연 작동 시 부력 연기가 크라운 배연구로 상승 배출되어 점유구역 연기 포화 47%→0.1%.",
], size=10.5)

# E 연기 축적 정량(막대+지표) 슬라이드
s = newslide(); header(s, "3. 시나리오 E — 연기 축적 정량지표: 면적 포화도·가시거리", "SCENARIO E")
img(s, "tunnel_metrics.png", Inches(0.5), Inches(1.5), w=Inches(12.3))
bullets(s, Inches(0.5), Inches(5.9), Inches(12.3), Inches(1.4), [
    "연기 축적 정량지표 = ①면적대비 포화도(대피높이 z≤2.5 m 단면 중 연기 임계 초과 면적%) ②점유구역 평균 soot 농도 ③머리높이 가시거리 ④최고온도.",
    "제연 작동 시 점유구역 포화 47→0.1%(무풍)·54→38%(풍속5), 최고온도 1460→1044 ℃. 가시거리는 화원부 연기로 전 구간 임계(10 m) 이하 → 대피 제약 → [S]·CPT 근거.",
], size=11)

# ================= 수치 종합 =================
NUM = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/수치")


def _csvrows(name):
    import csv as _c
    p = NUM / name
    return [r for r in _c.reader(open(p))] if p.exists() else None

# 수치 종합 (1): D 물류창고 + 가스 종류
s = newslide(); header(s, "4. 산출 수치 종합 (1) — D 물류창고 · 가스 종류", "DATA")
t = tb(s, Inches(0.5), Inches(1.15), Inches(6), Inches(0.4)); r = t.paragraphs[0].add_run()
r.text = "▶ D 물류창고 — 조건별 연기·온도 (t=360 s 단면)"; _set(r, 13, True, ACC)
_d = _csvrows("D_물류창고.csv")
if _d:
    table(s, Inches(0.5), Inches(1.6), Inches(12.3), _d,
          [Inches(4.4), Inches(2.4), Inches(1.7), Inches(2.0), Inches(1.8)], size=10.5)
t = tb(s, Inches(0.5), Inches(4.2), Inches(6), Inches(0.4)); r = t.paragraphs[0].add_run()
r.text = "▶ 가스 종류별 확산·가연성 (동일 누출률, t=150 s)"; _set(r, 13, True, ACC)
_g = _csvrows("가스종류.csv")
if _g:
    table(s, Inches(0.5), Inches(4.65), Inches(12.3), _g,
          [Inches(2.3), Inches(2.3), Inches(2.0), Inches(2.5), Inches(1.6), Inches(1.6)], size=10.5)
bullets(s, Inches(0.5), Inches(6.5), Inches(12.3), Inches(0.9), [
    "D: 초기진화·단열재·적재밀도 각 인자별 연기 62/43/23% 저감, 복합 시 90% 저감 → 초기진화 CPT·피해규모 근거.",
], size=11)

# 수치 종합 (2): E 터널 + 가스 매트릭스
s = newslide(); header(s, "4. 산출 수치 종합 (2) — E 터널 · 가스 파단×바람 매트릭스", "DATA")
t = tb(s, Inches(0.5), Inches(1.15), Inches(7), Inches(0.4)); r = t.paragraphs[0].add_run()
r.text = "▶ E 터널 — 제연×풍속 연기 축적 정량 (t=150 s)"; _set(r, 13, True, ACC)
_e = _csvrows("E_터널.csv")
if _e:
    table(s, Inches(0.5), Inches(1.6), Inches(12.3), _e,
          [Inches(1.5), Inches(1.5), Inches(2.2), Inches(2.2), Inches(2.3), Inches(1.4), Inches(1.2)], size=10)
t = tb(s, Inches(0.5), Inches(4.35), Inches(9), Inches(0.4)); r = t.paragraphs[0].add_run()
r.text = "▶ 가스 파단(누출률) × 바람 — 가연성 가스운 규모(단면 셀수)"; _set(r, 13, True, ACC)
_m = _csvrows("가스매트릭스.csv")
if _m:
    table(s, Inches(0.5), Inches(4.8), Inches(7.0), _m,
          [Inches(1.9)] + [Inches(1.28)] * 4, size=10.5)
bullets(s, Inches(7.8), Inches(4.8), Inches(5.0), Inches(2.4), [
    "제연 작동 시 점유구역 포화 47→0.1%(무풍).",
    "무풍+심각파단에서 가연성 가스운 최대(138셀).",
    "바람↑ → 플룸 하류 편향·희석으로 구름 축소.",
    "수치는 CPT 조건부 분포·피해규모 산정 입력.",
], size=11, gap=6)

# ================= 7. 하위 시나리오 연결 =================
s = newslide(); header(s, "4. 하위 시나리오 활용 — 산출 데이터 → 상태판정·CPT·피해", "LINKAGE")
table(s, Inches(0.5), Inches(1.3), Inches(12.3), [
    ["단계", "C/L 가스", "D 물류창고", "E 터널"],
    ["FDS 산출(시계열/필드)", "메탄농도 CH₄(x,t)", "온도 T(층,t)·연기", "천장온도·soot·가시거리"],
    ["상태 판정 [S]", "LEL/UEL → 가연성 가스운", "부분/확대/전면연소", "연기 축적·가시(10 m)"],
    ["전이확률 CPT", "P(폭발|축적,점화원,공간)", "P(전면연소|초기진화 실패)", "P(대피실패|연기·가시)"],
    ["피해규모 [D]", "과압·열영향 × 체류인구", "재고·내장재 연소 손실", "인적피해·시설 손상"],
], [Inches(2.5), Inches(3.3), Inches(3.3), Inches(3.2)], size=11.5)
bullets(s, Inches(0.5), Inches(4.5), Inches(12.3), Inches(2.6), [
    "동일 파단/발화 조건에서도 공간정보(건물·도로·구조체)와 동적 기상(풍속·풍향·기온)에 따라 상태가 달라짐 → 조건 민감도 데이터로 CPT의 조건부 분포를 구성.",
    "산출 시계열/정량지표는 베이지안 위험망(CPT)의 근거 데이터로 직접 투입되며, 저비용 대체모델(FDS-보정 존모델/CD-PINN) 학습데이터로도 활용 가능.",
    "미확보 정보(재질·화재하중·설비 상세)는 대표 시나리오·표준 단면으로 대체하여 초기 데이터셋을 생성(프레임워크의 단순화 원칙과 일치).",
], size=12.5)

# ================= 8. 종합 =================
s = newslide(); header(s, "5. 종합 · 신뢰성 · 향후", "SUMMARY")
bullets(s, Inches(0.5), Inches(1.25), Inches(12.3), Inches(5.6), [
    "3개 시나리오(C/L·D·E)를 동일한 FDS→realistic 시각화·시계열 산출 파이프라인으로 구축, 조건 민감도 실험까지 수행.",
    "가스: 파단 4×바람 4(16) + 가스종류(메탄·프로판·수소) · 물류창고: 초기진화×가연성단열재×적재밀도(5조건) · 터널: 제연(실패/작동)×풍속(3) + 연기축적 정량 지표.",
    "신뢰성: 격자해상도 D*/δx≈5(양호), 터널 임계풍속 상관식(≈1.7 m/s)과 정성 일치, FDS(NIST) 검증 코드 사용.",
    (1, "대표 단면·시간압축 등 단순화 존재 — 실제 규모/평면·실측 기상·열분해 확산·점화(VCE)로 고도화 가능."),
    "향후: ① 실제 GIS 공간정보·당일 기상 반영, ② 점화·폭발(VCE)·CO 독성 확장, ③ 산출 데이터 기반 CPT/대체모델 연계.",
    "산출물 위치: 각 시나리오 datasets/*/viz (GIF·스틸·시계열·매트릭스) + 본 보고서·PPT.",
], size=13)

prs.save(str(OUT))
print("saved:", OUT)
print("slides:", len(prs.slides._sldIdLst))
