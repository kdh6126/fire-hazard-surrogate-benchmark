"""Generate the Simulater_v1.0 summary deck (.pptx): which simulators built the
fire vs flood building-damage datasets, validation, spread fix, and outputs.
Run from the Simulater_v1.0 directory (paths are relative to it)."""

from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent      # Simulater_v1.0/
OUT = ROOT / "slides" / "Simulater_v1.0_summary.pptx"
KF = "Malgun Gothic"
NAVY = RGBColor(0x1F, 0x33, 0x55); BLUE = RGBColor(0x1F, 0x6F, 0xB2)
RED = RGBColor(0xC0, 0x39, 0x2B); GRAY = RGBColor(0x55, 0x55, 0x55); WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height; BLANK = prs.slide_layouts[6]


def tb(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT):
    t = slide.shapes.add_textbox(x, y, w, h).text_frame; t.word_wrap = True
    for i, (txt, sz, col, b) in enumerate(lines):
        p = t.paragraphs[0] if i == 0 else t.add_paragraph(); p.alignment = align
        r = p.add_run(); r.text = txt
        r.font.size = Pt(sz); r.font.bold = b; r.font.color.rgb = col; r.font.name = KF
        p.space_after = Pt(3)
    return t


def bar(s, c=BLUE):
    b = s.shapes.add_shape(1, 0, 0, SW, Inches(0.12)); b.fill.solid(); b.fill.fore_color.rgb = c; b.line.fill.background()


def head(s, title):
    bar(s); tb(s, Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.8), [(title, 26, NAVY, True)])


def img(s, path, x, y, w):
    p = ROOT / path
    if p.exists():
        s.shapes.add_picture(str(p), x, y, width=w)


B = lambda t, sz=18, c=NAVY, b=False: (t, sz, c, b)

# 1 title
s = prs.slides.add_slide(BLANK)
band = s.shapes.add_shape(1, 0, Inches(2.3), SW, Inches(2.1)); band.fill.solid(); band.fill.fore_color.rgb = NAVY; band.line.fill.background()
tb(s, Inches(0.8), Inches(2.55), Inches(11.7), Inches(1.0), [("화재·홍수 기반 건물 손상 데이터셋 시뮬레이터", 34, WHITE, True)])
tb(s, Inches(0.8), Inches(3.5), Inches(11.7), Inches(0.6), [("Simulater_v1.0 — 어떤 시뮬레이터로 만들었나", 20, RGBColor(0xCF, 0xE0, 0xF0), False)])
tb(s, Inches(0.8), Inches(4.7), Inches(11.7), Inches(0.5), [("ETRI · 2026-06 · 물리 시뮬레이터 + 실측 검증 + OpenSees 구조해석", 14, GRAY, False)])

# 2 simulator overview (the key question)
s = prs.slides.add_slide(BLANK); head(s, "시뮬레이터 구성 — 단계별로 무엇을 썼나")
tb(s, Inches(0.6), Inches(1.3), Inches(12.1), Inches(5.6), [
    B("재해마다 [재해 시뮬레이터] → [구조 시뮬레이터] 2단 연계", 19, NAVY, True),
    B("", 8),
    B("■ 화재 데이터셋 (학습 GT 1000)", 19, RED, True),
    B("   • 재해(열): 실제 CFAST 7.7.x 다구획 건물 zone 모델이 직접 생성", 16, GRAY),
    B("   • 고정밀 검증: 실제 FDS 6.10.1(CFD) → 발화실 보정계수 ×2.23 적용", 16, BLUE),
    B("   • 구조: OpenSees-thermal (Steel01/Concrete02Thermal)", 16, GRAY),
    B("", 6),
    B("■ 홍수 데이터셋 (학습 GT 1000)", 19, BLUE, True),
    B("   • 재해(침수): 실제 EPA-SWMM(pyswmm) 저류 라우팅이 직접 생성", 16, GRAY),
    B("   • 구조: OpenSees RC골조 (수압·부력·전단 DCR)", 16, GRAY),
    B("", 8),
    B("핵심: 학습 GT는 실제 검증 시뮬레이터(CFAST/FDS/SWMM)가 생성. 자체 ODE 모델은 PINN이 배울 surrogate", 15, NAVY, True),
])

# 3 fire simulator detail
s = prs.slides.add_slide(BLANK); head(s, "화재 시뮬레이터 상세")
tb(s, Inches(0.6), Inches(1.35), Inches(7.0), Inches(5.4), [
    B("재해 엔진: 2-zone 에너지보존 ODE", 18, RED, True),
    B("• 구획별 상/하층 에너지 균형, 벽전도·환기·복사 손실", 15, GRAY),
    B("• 연기층 강하(plume), 플래시오버", 15, GRAY),
    B("• HRR: 성장→최성기(지속연소)→감쇠", 15, GRAY),
    B("", 6),
    B("검증: 실제 CFAST 7.7.5 + FDS", 17, BLUE, True),
    B("• FDS 중앙온도 MAE ~27–33℃", 15, GRAY),
    B("", 6),
    B("구조: OpenSees-thermal", 17, NAVY, True),
    B("• 온도→강재 강도저감→기둥 축력 DCR·열폭주", 15, GRAY),
    B("• 코드: building_fire_pipeline.py / fire_structural_opensees.py", 13, GRAY),
])
img(s, "visualizations/viz_fields/scenario_126_fire_peak.png", Inches(7.7), Inches(1.5), Inches(5.4))

# 4 flood simulator detail
s = prs.slides.add_slide(BLANK); head(s, "홍수 시뮬레이터 상세")
tb(s, Inches(0.6), Inches(1.35), Inches(7.0), Inches(5.4), [
    B("재해 엔진: 강우→유출→침수", 18, BLUE, True),
    B("• 설계강우(IDF)→유출(SCS-CN)→저류 연속방정식 ODE", 15, GRAY),
    B("• 유속(Froude), 하중(ASCE 7: 수압·동수압·부력·잔해)", 15, GRAY),
    B("", 6),
    B("검증: 실제 EPA-SWMM (pyswmm)", 17, BLUE, True),
    B("• 유출 r=0.99, 기울기≈1.0", 15, GRAY),
    B("", 6),
    B("구조: OpenSees RC골조 FE", 17, NAVY, True),
    B("• 부력 부상 + 층간변위 + 기둥 전단 DCR", 15, GRAY),
    B("• 건물 클래스: 성토/지면/반지하(FFE)", 15, GRAY),
    B("• 코드: building_flood_pipeline.py / flood_structural_opensees.py", 13, GRAY),
])
img(s, "visualizations/viz_fields/scenario_114_flood_peak.png", Inches(7.7), Inches(1.6), Inches(5.4))

# 5 fire spread + sustained burn (the fix)
s = prs.slides.add_slide(BLANK); head(s, "화재 전파 + 지속연소 (travelling fire)")
tb(s, Inches(0.6), Inches(1.35), Inches(6.4), Inches(5.4), [
    B("실제 화재처럼 발화부가 계속 타오르며 확산", 17, RED, True),
    B("• 구획이 ~400℃ 도달→인접 점화→자체 HRR", 15, GRAY),
    B("• 최성기 지속연소(plateau)로 발화부 유지", 15, GRAY),
    B("→ 건물 전체로 번지고 온도 상승 후 전소", 16, NAVY, True),
    B("", 8),
    B("옵션: --spread (기존 단일구획 모델도 보존)", 15, GRAY),
    B("", 6),
    B("효과(예시): 발화부 ~11분 지속, 평균 36→303℃,", 15, GRAY),
    B("        가열구획 1→35/36 (거의 전소)", 15, GRAY),
])
img(s, "visualizations/viz_fields/scenario_012_SPREAD_peak.png", Inches(7.0), Inches(1.5), Inches(6.0))

# 6 validation
s = prs.slides.add_slide(BLANK); head(s, "검증 — 실측 시뮬레이터 + OpenSees FE")
tb(s, Inches(0.6), Inches(1.35), Inches(6.6), Inches(5.4), [
    B("① 홍수 유출 vs 실제 SWMM", 18, BLUE, True),
    B("   r=0.99, 기울기≈1.0 → GT급", 15, GRAY),
    B("", 6),
    B("② 구조: 실제 OpenSees FE", 18, NAVY, True),
    B("   외팔보 해석해 정확 일치, 100% 수렴", 15, GRAY),
    B("", 6),
    B("③ 핵심 발견: closed-form proxy 부적합", 18, RED, True),
    B("   화재 proxy 전부 high_risk 포화, 홍수 과대평가", 15, GRAY),
    B("   → GT 라벨은 OpenSees FE 사용", 15, BLUE),
])
img(s, "validation/flood_swmm_validation_200/fig_flood_swmm_runoff_scatter.png", Inches(7.5), Inches(1.6), Inches(4.6))

# 7 visualization
s = prs.slides.add_slide(BLANK); head(s, "시각화 — 그라데이션 분포 + 구조 취약부 + GIF")
tb(s, Inches(0.6), Inches(1.3), Inches(12.1), Inches(0.9), [
    B("열/수심 그라데이션 + 구조 취약부 색상 강조 + 시간변화 GIF (전 시나리오 일괄 600개)", 16, NAVY, True)])
img(s, "visualizations/viz_fields/scenario_126_fire_peak.png", Inches(0.5), Inches(2.4), Inches(6.2))
img(s, "visualizations/viz_fields/scenario_114_flood_peak.png", Inches(6.9), Inches(2.5), Inches(6.0))

# 8 datasets + GT
s = prs.slides.add_slide(BLANK); head(s, "데이터셋 규모 + GT 라벨")
tb(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.2), [
    B("재해별 시뮬레이션 시계열 + OpenSees FE 기반 GT 손상라벨(normal/damage/high_risk)", 17, NAVY, True),
    B("", 8),
    B("• 화재: building_fire_200_v4 / building_fire_300_v5 / _spread(전파형)", 16, RED, True),
    B("• 홍수: building_flood_200 / building_flood_300", 16, BLUE, True),
    B("• GT 라벨: labels/gt_labels*, 각 데이터셋 gt_labels.json", 16, GRAY),
    B("", 8),
    B("라벨 출처: 화재=opensees_thermal_fe, 홍수=opensees_fe (proxy 대체)", 15, GRAY),
    B("물리항(PINN용): heat_balance_residual 등 포함", 15, GRAY),
])

# 9 folder structure
s = prs.slides.add_slide(BLANK); head(s, "폴더 구조 — Simulater_v1.0")
tb(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.4), [
    B("PINN_CODEX/Simulater_v1.0/", 18, NAVY, True),
    B("  ├─ code/        화재·홍수 생성·검증·구조해석·시각화 스크립트 (16)", 15, GRAY),
    B("  ├─ pinn/        PINN 포어캐스팅 스크립트 (4)", 15, GRAY),
    B("  ├─ datasets/    화재·홍수 시뮬레이션 데이터셋 + GT 라벨", 15, GRAY),
    B("  ├─ labels/      통합 GT 라벨 (gt_labels*)", 15, GRAY),
    B("  ├─ validation/  SWMM·OpenSees 검증 결과", 15, GRAY),
    B("  ├─ figures/     분포·검증·PINN 그림", 15, GRAY),
    B("  ├─ visualizations/  그라데이션 GIF (전 시나리오 600개)", 15, GRAY),
    B("  ├─ docs/        파이프라인·변수·검증·PINN 문서", 15, GRAY),
    B("  └─ slides/      본 발표자료", 15, GRAY),
])

# 10 PINN methodology (data / network / target / physics)
s = prs.slides.add_slide(BLANK); head(s, "PINN 포어캐스팅 — 구성 (데이터·구조·물리·타겟)")
tb(s, Inches(0.6), Inches(1.3), Inches(12.2), Inches(5.6), [
    B("초기 관측창 [0, t_obs] 만 데이터로 주고 → 미관측 구간을 예측 (외삽)", 17, NAVY, True),
    B("", 4),
    B("■ 데이터", 16, BLUE, True),
    B("   화재: building_fire_200_v4_enriched (구획 온도 시계열 + 물리항 dT/dt·rhs)", 14, GRAY),
    B("   홍수: building_flood_200 (pluvial 저류 수심 시계열)", 14, GRAY),
    B("■ 네트워크 구조", 16, BLUE, True),
    B("   MLP:  t → 상태값,  은닉 4층×48 (tanh), Adam ; 출력=절대 상태값", 14, GRAY),
    B("■ 타겟 변수 = 절대 상태값 직접 예측 (변화율 적분 ✗, 정규화 불필요)", 15, NAVY, True),
    B("■ 손실 = L_data(관측) + λ·‖ d(상태)/dt − f_물리(상태,t) ‖²  (autograd 잔차)", 15, NAVY, True),
    B("", 4),
    B("응답변수별 물리법칙(지배방정식):", 16, RED, True),
    B("   온도 T → 에너지보존  dT/dt=c₁·q_발열(t)−c₂·q_냉각(T)", 14, GRAY),
    B("   수심 h → 질량보존    dh/dt=i_유입(t)−k·h^(5/3)", 14, GRAY),
    B("   연기층 z → 플룸 entrainment ;  열변형 ε → 구성식 ε=α·max(T−20,0)", 14, GRAY),
])

# 10b PINN multi-variable results
s = prs.slides.add_slide(BLANK); head(s, "PINN 포어캐스팅 — 다변수 결과 (물리 ON vs OFF)")
tb(s, Inches(0.6), Inches(1.25), Inches(12.2), Inches(1.5), [
    B("응답변수마다 다른 물리법칙을 잔차로 적용 → 물리법칙 종류에 따라 외삽 이득이 다름", 15, NAVY, True),
    B("에너지(온도) +33% > 질량(수심) +18% > 플룸(연기층) ~0%  — 동특성·외삽 필요성이 클수록 이득↑", 14, GRAY),
])
img(s, "figures/pinn/fig_pinn_multivar_retrain.png", Inches(1.4), Inches(2.7), Inches(10.4))

# 11 next
s = prs.slides.add_slide(BLANK); head(s, "정리 & 향후")
tb(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.2), [
    B("완료", 18, NAVY, True),
    B("• 화재(2-zone+CFAST/FDS) / 홍수(SCS-CN+SWMM) 시뮬레이터", 15, GRAY),
    B("• OpenSees FE 구조해석 GT 라벨 / 전파+지속연소 / 그라데이션 GIF / PINN", 15, GRAY),
    B("• Simulater_v1.0 폴더로 정리", 15, GRAY),
    B("", 8),
    B("향후", 18, BLUE, True),
    B("• 전파형 데이터셋 FE+GT 라벨링 (전소 수준 심각 손상 GT)", 15, GRAY),
    B("• 노이즈/실측 보정, PINN 본학습(GPU)", 15, GRAY),
])

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(f"saved {OUT}  ({len(prs.slides._sldIdLst)} slides)")
