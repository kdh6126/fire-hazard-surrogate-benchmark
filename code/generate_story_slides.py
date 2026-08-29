"""Story / motivation-driven presentation:
We build a disaster->building-damage SIMULATOR, then apply a PINN-based model.
Focus: the problem, why we need it, WHY PINN, the method, and supporting results.
"""

from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "slides" / "PINN_approach_presentation.pptx"
KF = "Malgun Gothic"
NAVY = RGBColor(0x16, 0x29, 0x47); BLUE = RGBColor(0x1F, 0x6F, 0xB2)
RED = RGBColor(0xC0, 0x39, 0x2B); GRAY = RGBColor(0x55, 0x55, 0x55); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2E, 0x7D, 0x32); AMBER = RGBColor(0xB8, 0x6A, 0x00)

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height; BLANK = prs.slide_layouts[6]


def tb(s, x, y, w, h, lines, align=PP_ALIGN.LEFT):
    t = s.shapes.add_textbox(x, y, w, h).text_frame; t.word_wrap = True
    for i, (txt, sz, col, b) in enumerate(lines):
        p = t.paragraphs[0] if i == 0 else t.add_paragraph(); p.alignment = align
        r = p.add_run(); r.text = txt
        r.font.size = Pt(sz); r.font.bold = b; r.font.color.rgb = col; r.font.name = KF
        p.space_after = Pt(4)
    return t


def bar(s, c=BLUE):
    b = s.shapes.add_shape(1, 0, 0, SW, Inches(0.12)); b.fill.solid(); b.fill.fore_color.rgb = c; b.line.fill.background()


def head(s, title, sub=None):
    bar(s); tb(s, Inches(0.6), Inches(0.3), Inches(12.2), Inches(0.8), [(title, 26, NAVY, True)])
    if sub:
        tb(s, Inches(0.62), Inches(1.05), Inches(12.0), Inches(0.5), [(sub, 14, GRAY, False)])


def card(s, x, y, w, h, fc):
    b = s.shapes.add_shape(1, x, y, w, h)
    b.fill.solid(); b.fill.fore_color.rgb = fc; b.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    return b


def img(s, path, x, y, w):
    p = ROOT / path
    if p.exists():
        s.shapes.add_picture(str(p), x, y, width=w)


B = lambda t, sz=16, c=NAVY, b=False: (t, sz, c, b)

# ---------- 1 title ----------
s = prs.slides.add_slide(BLANK)
band = s.shapes.add_shape(1, 0, Inches(2.1), SW, Inches(2.5)); band.fill.solid(); band.fill.fore_color.rgb = NAVY; band.line.fill.background()
tb(s, Inches(0.9), Inches(2.4), Inches(11.5), Inches(1.1), [("화재·홍수에 따른 건물 손상 예측", 36, WHITE, True)])
tb(s, Inches(0.9), Inches(3.5), Inches(11.5), Inches(0.6), [("물리 시뮬레이터 기반 데이터 + 물리정보신경망(PINN) 적용", 20, RGBColor(0xCF, 0xE0, 0xF0), False)])
tb(s, Inches(0.9), Inches(4.85), Inches(11.5), Inches(0.5), [("ETRI · 2026", 14, GRAY, False)])

# ---------- 2 problem ----------
s = prs.slides.add_slide(BLANK); head(s, "1. 문제 — 재해가 건물을 손상·붕괴시킨다")
tb(s, Inches(0.7), Inches(1.5), Inches(12.0), Inches(5.2), [
    B("화재·홍수 → 부재 가열/침수 → 구조 손상 → 최악의 경우 붕괴", 22, NAVY, True),
    B("", 10),
    B("필요한 것:  '이 건물이 이 재해에서 얼마나 손상되는가? 붕괴하는가?'", 20, RED, True),
    B("", 6),
    B("• 조기경보:  재해 초기 관측으로 첨두 위험·붕괴 시점을 미리 예측", 17, GRAY),
    B("• 위험평가:  건물·재해 조건별 손상 등급(정상→손상→고위험→붕괴) 산정", 17, GRAY),
    B("• 대응·설계:  취약 부위 파악, 보강·대피 의사결정 지원", 17, GRAY),
])

# ---------- 3 challenge ----------
s = prs.slides.add_slide(BLANK); head(s, "2. 도전 — 왜 단순 데이터 학습으론 부족한가")
for i, (t1, t2, col) in enumerate([
    ("데이터가 희소하다", "실재해 센서 데이터는 부족하고\n재해(특히 붕괴)는 드물고 위험", AMBER),
    ("미래를 외삽해야 한다", "초기 관측으로 첨두·붕괴를\n예측 = 관측 밖 외삽 필요", RED),
    ("물리적 신뢰가 필요", "'붕괴하는가'는 안전 critical\n→ 물리법칙 위배 예측은 위험", BLUE)]):
    x = Inches(0.7 + i * 4.15)
    card(s, x, Inches(1.7), Inches(3.85), Inches(3.4), RGBColor(0xF4, 0xF4, 0xF4))
    tb(s, x + Inches(0.2), Inches(1.95), Inches(3.5), Inches(3.0), [
        (f"{i+1}", 30, col, True), (t1, 18, NAVY, True), ("", 6, GRAY, False), (t2, 14, GRAY, False)])
tb(s, Inches(0.7), Inches(5.4), Inches(12.0), Inches(1.4), [
    B("→ 순수 데이터 기반 모델: 데이터 부족 시 과적합, 관측 밖에선 발산, 비물리적 예측 가능", 17, RED, True)])

# ---------- 4 approach ----------
s = prs.slides.add_slide(BLANK); head(s, "3. 접근 — 시뮬레이터로 GT 생성 + 그 위에 PINN")
tb(s, Inches(0.7), Inches(1.4), Inches(5.4), Inches(5.3), [
    B("① 검증된 시뮬레이터로 학습 데이터(GT) 대량 생성", 18, NAVY, True),
    B("   데이터 희소 문제 해결 — 우리가 만든 시뮬레이터", 14, GRAY),
    B("", 8),
    B("② 그 데이터로 PINN 기반 예측 모델 학습", 18, BLUE, True),
    B("   물리법칙을 학습에 주입 → 신뢰·외삽 확보", 14, GRAY),
    B("", 8),
    B("③ 물리 ON(PINN) vs OFF 비교로 효과 검증", 18, GREEN, True),
])
img(s, "figures/architecture_diagram.png", Inches(6.3), Inches(1.5), Inches(6.6))

# ---------- 5 our simulator ----------
s = prs.slides.add_slide(BLANK); head(s, "4. 우리가 만든 시뮬레이터 (학습 GT 생성기)")
tb(s, Inches(0.7), Inches(1.45), Inches(12.0), Inches(5.3), [
    B("재해마다  [실제 검증 시뮬레이터] → [OpenSees 구조해석] → 손상 GT", 19, NAVY, True),
    B("", 8),
    B("■ 화재:  CFAST(다구획 건물) + FDS(CFD 고정밀 검증·보정)  →  OpenSees-thermal", 17, RED, True),
    B("■ 홍수:  EPA-SWMM(저류 침수)  →  OpenSees RC골조 (수압·부력)", 17, BLUE, True),
    B("", 8),
    B("• 손상 GT 4등급: 정상 / 손상 / 고위험 / 붕괴 (붕괴 시나리오까지 설계)", 16, NAVY),
    B("• 실데이터 유사성·사용성 검증 완료 (파라미터 실세계 부합, 분류기 90%)", 15, GREEN),
    B("• 재해별 1000+ 시나리오 — PINN이 배울 신뢰 가능한 정답 데이터", 15, GRAY),
])

# ---------- 6 WHY PINN (the heart) ----------
s = prs.slides.add_slide(BLANK); head(s, "5. 왜 PINN인가? (핵심)", "Physics-Informed Neural Network — 물리법칙을 신경망 학습에 결합")
rows = [
    ("희소 데이터", "물리법칙을 사전지식(prior)으로 → 적은 데이터로도 학습/일반화", GREEN),
    ("미래 외삽 (조기경보)", "지배방정식(ODE)이 미래를 결정 → 관측 밖 첨두·붕괴까지 예측", RED),
    ("물리적 신뢰성", "에너지·질량 보존을 만족하는 예측 보장 (안전 critical에 필수)", BLUE),
    ("시뮬레이터 가속", "느린 정밀시뮬(FDS) 대신 물리 존중하는 빠른 대리모델(surrogate)", AMBER),
]
y = 1.95
for t1, t2, col in rows:
    card(s, Inches(0.7), Inches(y), Inches(0.18), Inches(0.95), col)
    tb(s, Inches(1.05), Inches(y), Inches(11.6), Inches(1.0),
       [(t1, 18, col, True), (t2, 15, GRAY, False)])
    y += 1.18

# ---------- 7 method ----------
s = prs.slides.add_slide(BLANK); head(s, "6. PINN 방법 — 물리를 손실에 넣는다")
tb(s, Inches(0.7), Inches(1.5), Inches(12.0), Inches(5.2), [
    B("초기 관측창만 데이터로 → 미래를 예측 (forecasting)", 18, NAVY, True),
    B("", 8),
    B("손실 =  데이터 오차(관측)  +  λ · ‖ d(상태)/dt − f_물리(상태) ‖²", 20, RED, True),
    B("                                          └ 물리 지배방정식 잔차 (autograd)", 14, GRAY),
    B("", 8),
    B("• 예측 대상(상태변수): 화재 온도 T / 홍수 침수심 h  (절대값 직접 예측)", 16, NAVY),
    B("• 물리법칙: 온도→에너지보존, 수심→질량보존 (변수별 지배방정식)", 16, GRAY),
    B("• 방식: 단일변수→단일변수 (한 상태의 초기 시계열 → 그 상태의 미래)", 16, GRAY),
])

# ---------- 8 results ----------
s = prs.slides.add_slide(BLANK); head(s, "7. 검증 — PINN(물리 O) vs 데이터만(물리 X)")
tb(s, Inches(0.6), Inches(1.25), Inches(12.2), Inches(1.0), [
    B("같은 신경망에서 물리손실만 켜고 끔 → 물리(PINN)가 외삽을 더 잘함", 16, NAVY, True),
    B("RMSE는 낮을수록 정확 → PINN의 RMSE가 더 낮음 (모든 변수에서 우수)", 15, GREEN, True)])
img(s, "figures/pinn/fig_pinn_multivar_retrain.png", Inches(1.6), Inches(2.45), Inches(10.2))

# ---------- 9 significance ----------
s = prs.slides.add_slide(BLANK); head(s, "8. 의의 & 향후")
tb(s, Inches(0.7), Inches(1.5), Inches(12.0), Inches(5.2), [
    B("의의", 19, NAVY, True),
    B("• 검증된 시뮬레이터로 '신뢰 가능한 재해→손상 GT'를 확보", 16, GRAY),
    B("• 그 위 PINN으로 '적은/이른 관측 → 물리적으로 신뢰성 있는 미래(붕괴) 예측'", 16, BLUE),
    B("• 물리 결합이 외삽 정확도를 실제로 향상(검증) — 조기경보에 직결", 16, GREEN),
    B("", 10),
    B("향후", 19, NAVY, True),
    B("• 실측·노이즈 데이터로 보정, PINN 본학습(GPU)", 15, GRAY),
    B("• 붕괴 포함 다재해 예측 확장, 실건물(BIM/LAS) 형상 결합", 15, GRAY),
])

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(f"saved {OUT}  ({len(prs.slides._sldIdLst)} slides)")
