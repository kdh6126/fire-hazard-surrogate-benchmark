# -*- coding: utf-8 -*-
"""PINN 조사 히스토리 보고서 기반 발표자료(PPT) 생성.
  python code/generate_pinn_ppt.py -> docs/PINN_investigation_slides.pptx
"""
from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "PINN_investigation_slides.pptx"
FONT = "Malgun Gothic"
NAVY = RGBColor(0x1F, 0x38, 0x64)
ACCENT = RGBColor(0x1565, 0xC0 // 1, 0xC0) if False else RGBColor(0x15, 0x65, 0xC0)
GREY = RGBColor(0x44, 0x44, 0x44)
LIGHT = RGBColor(0xEE, 0xF2, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def _set(run, size, bold=False, color=GREY, italic=False):
    run.font.size = Pt(size); run.font.bold = bold; run.font.italic = italic
    run.font.color.rgb = color; run.font.name = FONT
    try:
        run.font._rPr.rPr if False else None
    except Exception:
        pass


def _tb(slide, l, t, w, h):
    tb = slide.shapes.add_textbox(l, t, w, h); tf = tb.text_frame; tf.word_wrap = True
    return tf


def bar(slide, txt):
    """상단 제목 바."""
    shp = slide.shapes.add_shape(1, 0, 0, SW, Inches(0.95))
    shp.fill.solid(); shp.fill.fore_color.rgb = NAVY; shp.line.fill.background()
    tf = shp.text_frame; tf.word_wrap = True; tf.margin_left = Inches(0.4); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; r = p.add_run(); r.text = txt; _set(r, 24, True, WHITE)


def title_slide(t, sub):
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(1, 0, 0, SW, SH); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    tf = _tb(s, Inches(0.8), Inches(2.4), Inches(11.7), Inches(2.6))
    p = tf.paragraphs[0]; r = p.add_run(); r.text = t; _set(r, 40, True, WHITE)
    p2 = tf.add_paragraph(); r = p2.add_run(); r.text = sub; _set(r, 18, False, RGBColor(0xCF, 0xDA, 0xEC))
    p3 = tf.add_paragraph(); p3.space_before = Pt(18); r = p3.add_run()
    r.text = "재난(화재·홍수) 손상예측 · 물리정보 신경망(PINN) 적용성 종합"; _set(r, 14, False, RGBColor(0x9F, 0xB3, 0xCF))


def bullets(title, items, sub=None):
    s = prs.slides.add_slide(BLANK); bar(s, title)
    top = Inches(1.2)
    if sub:
        tf = _tb(s, Inches(0.6), top, Inches(12.1), Inches(0.6)); p = tf.paragraphs[0]
        r = p.add_run(); r.text = sub; _set(r, 14, False, ACCENT, italic=True); top = Inches(1.85)
    tf = _tb(s, Inches(0.7), top, Inches(12.0), Inches(5.6))
    for i, it in enumerate(items):
        lvl, txt = (it if isinstance(it, tuple) else (0, it))
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(7); p.level = lvl
        r = p.add_run(); r.text = ("• " if lvl == 0 else "– ") + txt
        _set(r, 16 if lvl == 0 else 14, lvl == 0, NAVY if lvl == 0 else GREY)


def table_slide(title, rows, sub=None, col_w=None, header=True):
    s = prs.slides.add_slide(BLANK); bar(s, title)
    top = Inches(1.25)
    if sub:
        tf = _tb(s, Inches(0.6), top, Inches(12.1), Inches(0.6)); p = tf.paragraphs[0]
        r = p.add_run(); r.text = sub; _set(r, 14, False, ACCENT, italic=True); top = Inches(1.9)
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Inches(0.6), top, Inches(12.1), Inches(0.4 * nr)).table
    if col_w:
        for j, w in enumerate(col_w): gt.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = gt.cell(i, j); cell.text = ""
            cell.fill.solid(); cell.fill.fore_color.rgb = NAVY if (header and i == 0) else (LIGHT if i % 2 else WHITE)
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            _set(r, 12 if (header and i == 0) else 11.5, header and i == 0, WHITE if (header and i == 0) else GREY)
    return s


def image_slide(title, img, sub=None, w=8.6):
    s = prs.slides.add_slide(BLANK); bar(s, title)
    top = Inches(1.2)
    if sub:
        tf = _tb(s, Inches(0.6), top, Inches(12.1), Inches(0.7)); p = tf.paragraphs[0]
        r = p.add_run(); r.text = sub; _set(r, 14, False, ACCENT, italic=True); top = Inches(1.75)
    p = ROOT / img
    if p.exists():
        s.shapes.add_picture(str(p), Inches((13.333 - w) / 2), top, width=Inches(w))
    else:
        tf = _tb(s, Inches(1), Inches(3), Inches(10), Inches(1)); r = tf.paragraphs[0].add_run()
        r.text = f"[그림 없음: {img}]"; _set(r, 14, False, GREY)
    return s


# ============================== 슬라이드 ==============================
title_slide("PINN 포어캐스팅 조사 히스토리", "초기 PINN-MLP부터 시점별 손상등급 라벨까지 — 전 실험 종합")

bullets("1. 배경 · 목적", [
    "재난 발생 시 정밀 시뮬레이터(CFAST·FDS·SWMM·OpenSees)는 너무 무겁고 느림 → 평소 학습한 가벼운 모델로 온도·침수심을 예측하고 손상을 추정해야 함",
    "핵심 질문: '어떤 학습 모델을 써야 하는가?' — 두 갈래를 직접 비교",
    (1, "PINN(물리정보 신경망): 손실에 물리법칙(에너지·질량 보존)을 직접 넣어 데이터 부족을 물리로 보완"),
    (1, "데이터기반 SOTA(PatchTST·TimesNet·DeepONet): 많은 데이터로 패턴 일반화"),
    "GT(정답)는 검증된 시뮬레이터 사슬에서 물리적으로 유도 — 사람이 라벨링하지 않음",
], sub="평소 학습 모델 = 시뮬레이터의 가벼운 대리(surrogate)")

table_slide("2. 한 줄 결론 — 상황별 최선 모델", [
    ["상황", "최선 모델", "근거"],
    ["코퍼스 풍부(≥~20) + 순방향 예측", "SOTA (PatchTST/TimesNet)", "실험 3·4·10, 3-3"],
    ["코퍼스 희소(<~20) 또는 없음", "PINN 계열 (MLP/Fourier/SIREN/PIKAN)", "실험 1·8·10"],
    ["부족결정 (희소 센서→전체 복원)", "PINN (좌표망+물리)", "실험 7"],
    ["손상등급: peak로 결정되는 라벨", "peak 테이블 (MLP/GBDT)", "3-3"],
    ["손상등급: 이력으로 결정되는 시점별 라벨", "이력요약 테이블 / 시퀀스 CNN", "3-5"],
], sub="PINN의 우위는 '코퍼스 희소 + 부족결정'일 때만 명확. 코퍼스 생성 가능하면 데이터기반이 실용적",
   col_w=[5.0, 4.6, 2.5])

bullets("3. 데이터 생성 파이프라인 (GT)", [
    "화재 (5단계): ① 시나리오 무작위 샘플링 → ② CFAST 존모델(구획별 상·하층 온도 시계열) → ③ 층별 peak + FDS 보정(×2.23) → ④ OpenSees 열-구조해석(IDR/DCR) → ⑤ damage_state 규칙으로 손상등급",
    "홍수: SWMM(강우-유출) + 자체 2D 천수방정식(Ritter/Stoker 해석해로 ~1% 검증) → 침수심 시계열 → OpenSees(부력·전단) → 손상등급",
    "규모: 화재 2000셋, 홍수 1000셋 (실패 0건)",
    (1, "화재 구동변수 = 온도, 홍수 구동변수 = 침수심 → 구조응답(IDR·DCR·부력)·손상등급이 물리적으로 유도됨"),
], sub="어떤 값도 손으로 라벨링하지 않고 검증된 시뮬레이터에서 유도")

bullets("4. PINN 손실함수 (핵심)", [
    "Loss = L_data(관측오차) + λ · ‖ d(상태)/dt − f_physics(상태, t) ‖²",
    (1, "화재: dT/dt = c₁·q_src(t) − c₂·(T − T_amb)  [에너지보존, c₁=0.02045, c₂=0.007271]"),
    (1, "홍수: dh/dt = a·i_in(t) − m·k·h^(5/3)  [질량보존]"),
    "신경망이 출력한 값의 변화율(autograd 미분)이 물리식을 어기면 벌점 → 데이터가 못 채우는 빈틈을 물리가 채움",
    "타깃은 절대값(온도 T, 침수심 h) 예측이 변화율 예측보다 정확(실험 1)",
])

table_slide("5. 실험 연대기 — 코퍼스 크로스오버 (핵심)", [
    ["코퍼스", "PatchTST", "TimesNet", "PINN-MLP(무관)", "PIKAN(무관)"],
    ["10", "0.249", "0.225", "0.139", "0.139"],
    ["20", "0.127", "0.114", "0.139", "0.139"],
    ["30", "0.119", "0.108", "0.139", "0.139"],
], sub="화재 nRMSE(낮을수록 좋음). 코퍼스<~20이면 PINN 우세, ≥~20이면 SOTA 역전. 홍수 교차점 ~10~15",
   col_w=[2.0, 2.6, 2.6, 2.6, 2.3])

bullets("6. PINN이 압승하는 지점 — 부족결정 복원 (실험 7)", [
    "희소 센서(표면 일부만 관측)로 부재 깊이별 온도장 T(x,t) 전체를 복원하는 문제",
    (1, "데이터만: 관측 안 된 영역을 알 수 없음(답이 하나로 안 정해짐 = 부족결정)"),
    (1, "PINN: 열확산 PDE(∂T/∂t=α∂²T/∂x²)가 빈틈을 메움 → 오차 최대 −83% 개선"),
    "코퍼스를 만들 수 있으면 DeepONet(연산자 학습)이 배포 시 1-pass로 가장 빠르고 정확(실험 9)",
    "결론: 물리는 데이터를 대체하지 못하고, 데이터가 못 채우는 빈틈만 채운다",
])

table_slide("7. 모델별 GT 복원 비교 (3-3)", [
    ["모델", "종류", "온도 nRMSE", "손상등급 일치율", "IDR MAE"],
    ["PatchTST", "코퍼스100", "0.054", "0.86", "0.00123"],
    ["TimesNet", "코퍼스100", "0.062", "0.88", "0.00132"],
    ["DLinear", "코퍼스100", "0.092", "0.88", "0.00142"],
    ["PIKAN", "per-event", "0.258", "0.84", "0.00213"],
    ["PINN-MLP", "per-event", "0.259", "0.84", "0.00213"],
], sub="코퍼스 100/평가 50. 코퍼스 풍부 → 데이터기반 SOTA(PatchTST)가 GT에 최근접. 시각화: figures/model_gt_gifs/",
   col_w=[2.6, 2.4, 2.5, 2.7, 2.3])

table_slide("8. 손상등급 분류 — peak 테이블 vs 시계열(강한모델)", [
    ["분류 입력", "모델", "정확도", "macroF1"],
    ["peak 표형", "peakMLP", "0.952", "0.947"],
    ["peak 표형", "peakGBDT", "0.912", "0.904"],
    ["곡선 시계열", "ROCKET(TSC SOTA)", "0.902", "0.895"],
    ["곡선 시계열", "1D-CNN", "0.863", "0.854"],
    ["곡선 시계열", "InceptionTime", "0.542", "0.509"],
], sub="진짜 SOTA(ROCKET)까지 붙여도 peak 테이블을 못 넘음. InceptionTime은 과적합 붕괴",
   col_w=[3.0, 3.6, 2.5, 2.5])

bullets("9. 왜 peak 테이블이 시계열을 이겼나?", [
    "손상등급 규칙(damage_state)이 '최고온도(peak)+가열범위'로 결정 → 곡선 모양·지속시간은 라벨과 무관",
    (1, "테이블 모델: 가장 중요한 변수(peak)를 '바로' 받음 (5차원 쉬운 문제)"),
    (1, "시계열 모델: 40차원 곡선에서 peak를 '스스로 찾고' 무관한 39차원을 무시해야 함 → 적은 표본서 과적합"),
    "비유: '물이 끓었나'는 최고온도 하나면 충분. 그래프 전체를 주고 최고점을 찾으라면 더 어려움",
    "천장은 '모델'이 아니라 '라벨이 의존하는 정보'가 정함",
])

image_slide("10. GT 확장 — 시점별(행별) 손상등급 (A vs B)",
            "figures/timewise_damage/timewise_AB_compare.png",
            sub="상단=A 온도구동 / 하단=B 구조반영. 구조 손상은 ~156°C부터(열팽창 IDR) → B가 더 일찍 고위험", w=9.2)

table_slide("11. 시점별 등급 — 전체셋 생성 결과 (3-4)", [
    ["재해(시나리오)", "라벨 방식", "공식 최종등급 일치율"],
    ["화재 (2000)", "(A) 온도구동", "0.493"],
    ["화재 (2000)", "(B) 과도해석 + 잔류(B+)", "0.974"],
    ["홍수 (1000)", "부력비 기반 + 잔류", "1.000"],
], sub="(B)는 IDR/DCR를 시간분해해 공식 라벨을 충실히 재현. 잔류(B+)=손상은 외력 빠져도 유지(비가역)",
   col_w=[3.5, 4.6, 4.0])

table_slide("12. 시점별 라벨 분류 — '이력'이 본질 (3-5, 반전)", [
    ["입력 표현", "시점별 정확도", "macroF1"],
    ["이력요약 테이블 [max-so-far, T(t), t, 건물]", "0.954", "0.941"],
    ["인과 시퀀스 1D-CNN [T[0..t]]", "0.896", "0.866"],
    ["instant 테이블 [T(t), 건물]", "0.854", "0.817"],
], sub="잔류(비가역) 때문에 '현재값만' 보는 instant 테이블이 최하위 → 시점별 라벨에선 이력이 본질",
   col_w=[6.6, 3.0, 2.5])

bullets("13. 메타결론 — 라벨이 천장을 정한다", [
    "분류 모델의 천장은 '모델 종류'가 아니라 '라벨이 의존하는 정보를 입력이 담느냐'로 결정",
    (1, "peak로 결정되는 라벨 → peak 테이블이 이김 (3-3)"),
    (1, "이력으로 결정되는 시점별 라벨 → 이력(요약/시퀀스)이 이김 (3-5)"),
    (1, "표현이 라벨과 어긋나면(시점별 라벨에 현재값-only) 어떤 모델로도 못 구함"),
    "PINN의 자리: 코퍼스 희소 / 부족결정 복원 / 물리적 일관성·안전 보장",
])

bullets("14. PINN 활용 방안 제안 (1/2)", [
    "① 실시간 데이터동화: 희소 센서(1~2개)로 전체 온도장·구조상태 복원 (좌표망 PINN + 에너지보존), 코퍼스 불필요",
    "② 역문제: 관측 온도로 미지 화재입력(HRR·개구율·발화위치) 역추정 → 실화재 재구성·시뮬레이터 자동보정",
    "③ 하이브리드 잔차 학습: 빠른 CFAST + PINN으로 FDS급 보정(gray-box) → FDS 정확도를 CFAST 속도로",
], sub="각 방안은 PINN이 데이터기반 대비 우위를 갖는 조건(코퍼스 희소·부족결정·물리보장)에 정확히 부합")

bullets("15. PINN 활용 방안 제안 (2/2)", [
    "④ 물리 제약 안전 레이어: SOTA 예측이 에너지보존·단조성(잔류등급↓ 불가)을 어기지 않도록 사영 + 이상탐지 → 조기경보 신뢰성·인증 대응",
    "⑤ 시공간 온도장 복원: 열확산 PDE로 부재 깊이별 T(x,t) 복원 → 구조해석 입력을 센서 없이 산출",
    "⑥ PINN 기반 조기경보 외삽: 코퍼스 없는 신축·특수구조에서 초기관측+ODE로 미래 시점별 등급 외삽('붕괴 N초 전')",
    (0, "우선순위: 단기 ①·④(부담 적고 우리 강점에 부합) → 중기 ②·③(시뮬레이터 파이프라인 고도화)"),
])

bullets("16. 정리 · 향후", [
    "PINN vs SOTA의 경계를 전 조건에서 실증: 코퍼스·관측·결정성에 따라 최선 모델이 달라짐",
    "손상등급 분류의 원리 규명: 라벨이 의존하는 정보가 모델 선택을 지배",
    "GT를 '사건당 1등급'에서 '시점별 등급 곡선'으로 확장(화재 0.974·홍수 1.000) → 조기경보 기반 마련",
    "향후: ①데이터동화·④안전레이어 우선 구현, (B) 완전 과도 동해석(냉각 잔류)으로 정밀화, 홍수 조기경보 확장",
])

prs.save(str(OUT))
print("saved", OUT, "| slides:", len(prs.slides._sldIdLst))
