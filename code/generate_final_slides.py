"""Comprehensive summary deck (.pptx) of the whole Simulater_v1.0 work:
real CFAST/FDS/SWMM -> OpenSees GT, FDS calibration, verification, collapse
scenarios, 2-type visualization, and PINN forecasting."""

from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "slides" / "Simulater_v1.0_summary_v2.pptx"
KF = "Malgun Gothic"
NAVY = RGBColor(0x1F, 0x33, 0x55); BLUE = RGBColor(0x1F, 0x6F, 0xB2)
RED = RGBColor(0xC0, 0x39, 0x2B); GRAY = RGBColor(0x55, 0x55, 0x55); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2E, 0x7D, 0x32)

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height; BLANK = prs.slide_layouts[6]


def tb(s, x, y, w, h, lines, align=PP_ALIGN.LEFT):
    t = s.shapes.add_textbox(x, y, w, h).text_frame; t.word_wrap = True
    for i, (txt, sz, col, b) in enumerate(lines):
        p = t.paragraphs[0] if i == 0 else t.add_paragraph(); p.alignment = align
        r = p.add_run(); r.text = txt
        r.font.size = Pt(sz); r.font.bold = b; r.font.color.rgb = col; r.font.name = KF
        p.space_after = Pt(3)
    return t


def bar(s, c=BLUE):
    b = s.shapes.add_shape(1, 0, 0, SW, Inches(0.12)); b.fill.solid(); b.fill.fore_color.rgb = c; b.line.fill.background()


def head(s, title):
    bar(s); tb(s, Inches(0.55), Inches(0.28), Inches(12.3), Inches(0.8), [(title, 25, NAVY, True)])


def img(s, path, x, y, w):
    p = ROOT / path
    if p.exists():
        s.shapes.add_picture(str(p), x, y, width=w)


B = lambda t, sz=16, c=NAVY, b=False: (t, sz, c, b)

# 1 title
s = prs.slides.add_slide(BLANK)
band = s.shapes.add_shape(1, 0, Inches(2.2), SW, Inches(2.2)); band.fill.solid(); band.fill.fore_color.rgb = NAVY; band.line.fill.background()
tb(s, Inches(0.8), Inches(2.45), Inches(11.7), Inches(1.0), [("화재·홍수 기반 건물 손상 GT 시뮬레이터", 34, WHITE, True)])
tb(s, Inches(0.8), Inches(3.45), Inches(11.7), Inches(0.6), [("실제 검증 시뮬레이터(CFAST·FDS·SWMM) → OpenSees 구조해석 → PINN 학습 데이터", 18, RGBColor(0xCF, 0xE0, 0xF0), False)])
tb(s, Inches(0.8), Inches(4.7), Inches(11.7), Inches(0.5), [("Simulater_v1.0 — 전체 정리 · ETRI · 2026-06", 14, GRAY, False)])

# 2 background
s = prs.slides.add_slide(BLANK); head(s, "배경 & 목표")
tb(s, Inches(0.6), Inches(1.3), Inches(12.2), Inches(5.5), [
    B("목표: 재해(화재·홍수) → 건물 구조손상까지의 Ground-Truth 데이터셋 생성 (PINN 학습용)", 19, NAVY, True),
    B("", 6),
    B("핵심 원칙 — 학습 정답(GT)은 '실제 검증된 시뮬레이터'가 생성", 18, RED, True),
    B("   • 화재: FDS / CFAST (NIST) + 구조해석", 16, GRAY),
    B("   • 홍수: EPA-SWMM + 구조해석", 16, GRAY),
    B("   • 구조: OpenSees (openseespy) FE 해석으로 손상등급 산출", 16, GRAY),
    B("", 6),
    B("입력: 토지대장급(층수·면적·층고) → 표준 건물 자동생성 (BIM 상세 불요)", 16, BLUE),
    B("산출: 재해별 1000+ 시나리오 GT (정상→손상→고위험→붕괴 4등급)", 16, BLUE),
])

# 3 architecture
s = prs.slides.add_slide(BLANK); head(s, "전체 아키텍처 — 실제 시뮬레이터 GT")
tb(s, Inches(0.6), Inches(1.35), Inches(12.2), Inches(5.4), [
    B("[화재]  scenario → CFAST 다구획 건물(.in) → 실행 → 구획별 온도", 17, RED, True),
    B("        → OpenSees-thermal → 손상 GT     (고정밀: FDS CFD로 검증·보정)", 16, GRAY),
    B("", 8),
    B("[홍수]  scenario → SWMM 저류(.inp) → pyswmm 실행 → 침수심·유속", 17, BLUE, True),
    B("        → ASCE7 하중 → OpenSees RC골조 → 손상 GT", 16, GRAY),
    B("", 10),
    B("모든 엔진 작동 검증: CFAST 7.7.x / FDS 6.10.1 / SWMM(pyswmm) / OpenSees(openseespy)", 16, GREEN, True),
    B("자체 ODE 모델(v1)은 PINN이 배울 빠른 surrogate로 보존", 14, GRAY),
])

# 3b architecture diagram
s = prs.slides.add_slide(BLANK); head(s, "전체 구성 다이어그램")
img(s, "figures/architecture_diagram.png", Inches(1.4), Inches(1.2), Inches(10.5))

# 4 fire pipeline
s = prs.slides.add_slide(BLANK); head(s, "화재 파이프라인 — CFAST 다구획 건물 + FDS")
tb(s, Inches(0.55), Inches(1.35), Inches(7.0), Inches(5.4), [
    B("CFAST 다구획 건물 zone 모델", 18, RED, True),
    B("• 층×구획 격자, 수평 도어 + 수직 천장vent 연결", 15, GRAY),
    B("• 화재→구획별 실제 온도(수평·수직 전파)", 15, GRAY),
    B("• 케이스당 ~1초 → 대량(1000+) 생성", 15, GRAY),
    B("", 6),
    B("구조: OpenSees-thermal", 17, NAVY, True),
    B("• Steel01/Concrete02Thermal, 온도→강도저감", 15, GRAY),
    B("• 열폭주·기둥축력 DCR·층간변위 → 손상", 15, GRAY),
    B("", 6),
    B("고정밀 검증: FDS 6.10.1 (CFD)", 16, BLUE, True),
])
img(s, "visualizations/viz_building/fire_0006_fire_building_frame.png", Inches(7.6), Inches(1.5), Inches(5.5))

# 5 flood pipeline
s = prs.slides.add_slide(BLANK); head(s, "홍수 파이프라인 — SWMM 저류 침수")
tb(s, Inches(0.55), Inches(1.35), Inches(7.0), Inches(5.4), [
    B("EPA-SWMM 저류 라우팅 (pyswmm)", 18, BLUE, True),
    B("• 강우→유출(SCS-CN)→저류노드 침수심", 15, GRAY),
    B("• 동적파 라우팅, 배수구 한계 → 실제 침수심", 15, GRAY),
    B("• 침수심 0.12–3.5m (실세계 범위)", 15, GRAY),
    B("", 6),
    B("하중: ASCE 7-22 (수압·동수압·부력·잔해)", 16, NAVY, True),
    B("구조: OpenSees RC골조", 17, NAVY, True),
    B("• 부력 부상 + 층간변위 + 기둥전단 DCR", 15, GRAY),
    B("• 건물클래스: 성토/지면/반지하(FFE)", 15, GRAY),
])
img(s, "visualizations/viz_building/scenario_002_flood_building_frame.png", Inches(7.6), Inches(1.6), Inches(5.5))

# 6 FDS calibration
s = prs.slides.add_slide(BLANK); head(s, "FDS 고정밀 검증 & 보정 (핵심 발견)")
tb(s, Inches(0.6), Inches(1.35), Inches(7.0), Inches(5.4), [
    B("FDS(CFD) 상층평균 vs CFAST 상층평균 (공정 비교)", 18, NAVY, True),
    B("• 상관 r=0.97 (순위 우수)", 15, GRAY),
    B("• 발화실: FDS 766–1212℃ vs CFAST 338–544℃", 16, RED, True),
    B("  → CFAST가 발화실 ~2.2배 과소평가 (인접 구획은 일치)", 15, GRAY),
    B("", 6),
    B("보정계수 ×2.23 적용 → 화재 GT 교정", 17, BLUE, True),
    B("   high_risk/collapse 라벨 현실화", 15, GRAY),
    B("", 6),
    B("→ 심각 화재가 실제로 1000–1200℃ 도달(강재파괴)을 반영", 15, NAVY, True),
])
tb(s, Inches(7.8), Inches(2.0), Inches(5.0), Inches(3.0), [
    B("발화실 온도 (℃)", 15, NAVY, True),
    B("  fds_003: FDS 1098 / CFAST 544", 15, GRAY),
    B("  fds_004: FDS 1212 / CFAST 484", 15, GRAY),
    B("  fds_001: FDS  826 / CFAST 338", 15, GRAY),
    B("", 6),
    B("보정 전→후 화재 high_risk", 15, RED, True),
    B("    2  →  164  (×80배)", 17, RED, True),
])

# 7 verification
s = prs.slides.add_slide(BLANK); head(s, "데이터셋 검증 — 실데이터 유사성 · 사용성")
tb(s, Inches(0.55), Inches(1.35), Inches(7.2), Inches(5.4), [
    B("① 실데이터 유사성 ✅", 18, GREEN, True),
    B("• 파라미터 범위가 실세계 기준 부합", 15, GRAY),
    B("  HRR 0.3–6.5MW, 온도 36–917℃, 재현기간 2–100년", 14, GRAY),
    B("  강우 58–483mm, 침수심 0.12–3.5m", 14, GRAY),
    B("• 엔진 자체가 실측 시뮬레이터 + FDS 교차검증", 15, GRAY),
    B("", 6),
    B("② 사용성 ✅ (학습 가능성)", 18, GREEN, True),
    B("• 분류기 정확도: 화재 89.6% / 홍수 85.6%", 16, BLUE, True),
    B("• 핵심특징: HRR·면적 / 하천수위·FFE (물리적 타당)", 14, GRAY),
    B("", 4),
    B("문서: docs/dataset_verification.md", 13, GRAY),
])
img(s, "figures/fire_figures/fig_fire_temp_vs_drift.png", Inches(7.9), Inches(2.0), Inches(5.0))

# 7b public-data validation (Steckler)
s = prs.slides.add_slide(BLANK); head(s, "시뮬레이터 검증 — 실제 공개 화재실험 대조")
tb(s, Inches(0.55), Inches(1.3), Inches(7.0), Inches(5.6), [
    B("실측 데이터: NIST Steckler 구획화재 실험 (firemodels/exp, 공개)", 16, NAVY, True),
    B("우리 CFAST로 동일 조건 재현 → 측정 상/하층 온도 비교", 14, GRAY),
    B("", 4),
    B("결과 (상층온도):", 15, RED, True),
    B("  좁은문: CFAST 179 vs 실측 180℃  → −1℃ (거의 완벽)", 14, GRAY),
    B("  넓은문: +13~21℃ 과대 (환기 잘됨)", 14, GRAY),
    B("", 4),
    B("■ 오차 계산법", 15, NAVY, True),
    B("  오차(℃)= CFAST 예측(정상상태) − 실측", 13, GRAY),
    B("  상대오차(%)= |오차| / 실측 ×100", 13, GRAY),
    B("", 4),
    B("■ CFAST 공식 검증 정확도 (Validation Guide p.158)", 15, BLUE, True),
    B("  HGL 온도 Bias=1.07(+7% 과대), 산포 σ=0.30 (17세트·373점)", 13, GRAY),
    B("  → 우리 결과가 공식 정확도 범위와 일치 ✅", 14, GREEN, True),
])
img(s, "figures/steckler_validation.png", Inches(7.8), Inches(1.5), Inches(5.0))

# 8 collapse
s = prs.slides.add_slide(BLANK); head(s, "붕괴 시나리오 — 4등급 (정상→손상→고위험→붕괴)")
tb(s, Inches(0.6), Inches(1.35), Inches(12.2), Inches(5.4), [
    B("명시적 'collapse'(label 3) 등급 추가 + 전용 붕괴 생성기", 18, RED, True),
    B("   화재 붕괴: 열폭주(FE 비수렴)/IDR≥0.04/≥1000℃/기둥축력 DCR≥1.3", 15, GRAY),
    B("   홍수 붕괴: 부력비≥1.0(부상)/IDR≥0.04/기둥전단 DCR≥1.5", 15, GRAY),
    B("", 8),
    B("전용 붕괴세트 검증:", 17, NAVY, True),
    B("   • 화재 79/80 collapse (열폭주·압괴, 586–1200℃)", 16, RED, True),
    B("   • 홍수 80/80 collapse (부상, 4.4–6.4m)", 16, BLUE, True),
    B("", 6),
    B("메인 1000 4등급:  화재 {325/511/159/5}  홍수 {813/143/14/30}", 15, NAVY, True),
    B("→ 정상~붕괴 전 스펙트럼 커버 (소수클래스는 전용세트로 보강)", 15, GREEN, True),
])

# 9 visualization
s = prs.slides.add_slide(BLANK); head(s, "시각화 2타입 — 격자형 + 건물형(3D)")
tb(s, Inches(0.6), Inches(1.25), Inches(12.2), Inches(0.9), [
    B("그라데이션 분포 + 구조 취약부 강조 + 시간변화 GIF (전 시나리오 2000+ 일괄생성)", 16, NAVY, True)])
img(s, "visualizations/viz_fields/scenario_126_fire_peak.png", Inches(0.5), Inches(2.4), Inches(6.2))
img(s, "visualizations/viz_building/scenario_002_flood_building_frame.png", Inches(7.1), Inches(2.0), Inches(5.6))

# 10 PINN methodology
s = prs.slides.add_slide(BLANK); head(s, "PINN 포어캐스팅 — 구성 (데이터·구조·물리·타겟)")
tb(s, Inches(0.6), Inches(1.3), Inches(12.2), Inches(5.5), [
    B("초기 관측창만 데이터로 → 미관측 구간 외삽 예측 (조기경보형)", 17, NAVY, True),
    B("■ 네트워크: MLP  t → 상태값,  은닉 4층×48(tanh), Adam", 15, GRAY),
    B("■ 타겟 = 절대 상태값 직접예측 (변화율 적분 ✗ — 오차 2배)", 15, NAVY, True),
    B("■ 손실 = L_data(관측) + λ·‖ d(상태)/dt − f_물리(상태,t) ‖²  (autograd 잔차)", 15, NAVY, True),
    B("", 6),
    B("응답변수별 물리법칙:", 16, RED, True),
    B("   온도 T → 에너지보존 | 수심 h → 질량보존 | 연기층 z → 플룸 | 변형 ε → 구성식", 15, GRAY),
    B("", 6),
    B("데이터: 자체모델(enriched) + 실제 GT(CFAST/SWMM) 둘 다 적용", 15, BLUE, True),
])

# 11 PINN results
s = prs.slides.add_slide(BLANK); head(s, "PINN 포어캐스팅 — 다변수 결과 (물리 ON vs OFF)")
tb(s, Inches(0.6), Inches(1.2), Inches(12.2), Inches(1.4), [
    B("물리법칙 종류에 따라 외삽 이득 상이: 에너지>질량>플룸", 15, NAVY, True),
    B("실제 GT 데이터에서도 물리 효과 확인: CFAST 온도 +38%(18/18), SWMM 수심 +17%", 14, GREEN, True),
])
img(s, "figures/pinn/fig_pinn_multivar_retrain.png", Inches(1.5), Inches(2.6), Inches(10.3))

# 11b forecasting Q&A (the explicit answer)
s = prs.slides.add_slide(BLANK); head(s, "포어캐스팅 정리 (Q&A)")
tb(s, Inches(0.6), Inches(1.3), Inches(12.3), Inches(5.7), [
    B("① 흐름: 화재(CFAST/FDS)·홍수(SWMM) 데이터 → 검증을 백본으로 → 포어캐스팅 모델", 17, NAVY, True),
    B("   검증 백본: FDS↔CFAST(r=0.97) + 분류기(화재90%/홍수86%)가 데이터 신뢰성 보증", 14, GRAY),
    B("", 4),
    B("② 무엇을 비교했나: 같은 신경망(MLP)에서 물리손실 ON(PINN) vs OFF(data-only)", 16, RED, True),
    B("   → PINN(물리 포함)이 모든 변수에서 우수, 즉 PINN이 제일 잘 나옴", 16, BLUE, True),
    B("   에너지(온도)+33% · 질량(수심)+18% · 실CFAST온도+38% · 실SWMM수심+17%", 14, GRAY),
    B("", 4),
    B("③ RMSE는 낮을수록 좋습니다 (예측오차) → PINN의 RMSE가 더 낮음 = 더 정확 ✅", 16, GREEN, True),
    B("", 4),
    B("④ 포어캐스팅 방식 2가지", 16, NAVY, True),
    B("   • 단일변수→단일변수: 한 변수의 초기 시계열로 그 변수의 미래 예측 (← 현재 채택)", 15, GRAY),
    B("     예) 온도 초기 관측 → 온도 미래 ; 수심 초기 → 수심 미래", 14, GRAY),
    B("   • 다변수→단일변수: 여러 입력변수로 하나의 변수 예측 (대안, 향후 확장)", 15, GRAY),
])

# 11c column structure + forecast target
s = prs.slides.add_slide(BLANK); head(s, "데이터 컬럼 구조 & 예측 대상 변수")
tb(s, Inches(0.6), Inches(1.3), Inches(12.3), Inches(5.7), [
    B("■ 화재 데이터 컬럼 (시계열, 구획×시간)", 16, RED, True),
    B("  식별: time_s, floor_id, compartment_id | 정적: floors,area,HRR,opening,fire_floor…", 13, GRAY),
    B("  상태: temperature_c★, upper/lower_layer_c, smoke_layer_height", 14, NAVY),
    B("  물리항(PINN): dT_dt, reduced_heat_rhs, heat_balance_residual | 구조: strain,DCR,failure_margin", 13, GRAY),
    B("", 4),
    B("■ 홍수 데이터 컬럼 (시계열, 층×시간)", 16, BLUE, True),
    B("  식별: time_min, floor_id | 정적: building_class,FFE,return_period,rainfall…", 13, GRAY),
    B("  상태: pond_depth_m / inundation_depth_m★, water_surface_m, flow_velocity_ms", 14, NAVY),
    B("  하중: hydrostatic/hydrodynamic/buoyancy/total_lateral_kn", 13, GRAY),
    B("", 6),
    B("★ 예측(포어캐스팅) 대상 = 상태값:  화재 temperature_c / 홍수 침수심(depth)", 16, GREEN, True),
    B("   (그 외 연기층 z, 열변형 ε 도 단일변수로 각각 예측 — 물리법칙별 비교)", 14, GRAY),
])

# 12 folder + outputs
s = prs.slides.add_slide(BLANK); head(s, "산출물 & 폴더 구조 (Simulater_v1.0)")
tb(s, Inches(0.6), Inches(1.35), Inches(12.2), Inches(5.4), [
    B("code/  실제 시뮬레이터 파이프라인 (real_fire_cfast, real_fire_fds, real_flood_swmm,", 14, GRAY),
    B("        real_fire_structural, fds_vs_cfast, train_real_gt_classifier, 시각화 …)", 14, GRAY),
    B("pinn/  PINN 포어캐스팅 (pinn_forecast_all, real_data_pinn …)", 14, GRAY),
    B("datasets/  real_fire_1000 · real_flood_1000 · collapse_fire/flood · real_fire_fds", 14, GRAY),
    B("labels/  REAL_gt_manifest.json (4등급, 출처·분포)", 14, GRAY),
    B("validation/  FDS↔CFAST · 분류기 벤치마크", 14, GRAY),
    B("visualizations/  격자형 + 건물형(3D) GIF 2000+", 14, GRAY),
    B("docs/  파이프라인·변수·검증·PINN·LAS검토 문서", 14, GRAY),
    B("", 6),
    B("실제 시뮬레이터 GT: 화재 1000 + 홍수 1000 + 붕괴세트 160 = 2160 시나리오", 16, BLUE, True),
])

# 12b TODO: multi-compartment fire spread
s = prs.slides.add_slide(BLANK); head(s, "TODO — 다중 구획 화재 전파 (왜 필요한가)")
tb(s, Inches(0.6), Inches(1.35), Inches(12.3), Inches(5.5), [
    B("현재 모델(CFAST): 불은 '발화 구획 1곳'에만 → 다른 구획은 연기/고온가스로만 가열", 17, NAVY, True),
    B("   → 발화점은 연료 소진 후 식고, 건물 전체가 계속 뜨거워지지 않음", 15, GRAY),
    B("", 8),
    B("왜 다중 전파를 넣어야 하나", 18, RED, True),
    B("  ① 실제 대형화재는 구획→구획으로 번짐 (플래시오버→인접 점화→travelling fire)", 15, GRAY),
    B("  ② 건물 전체 동시 가열 → 진행성 붕괴(progressive collapse) 재현에 필수", 15, GRAY),
    B("  ③ 현재 데이터는 '국부화재'에 치우침 → 전소·붕괴급 시나리오 과소표현", 15, GRAY),
    B("  ④ 조기경보·위험평가의 worst-case 커버리지 향상", 15, GRAY),
    B("", 8),
    B("방법: 구획이 임계온도 도달 → 인접 구획 시간지연 점화(자체 HRR) 추가", 15, BLUE, True),
    B("   (자체 ODE 모델에는 이미 구현·검증됨 → CFAST/실파이프라인으로 이식 예정)", 14, GRAY),
])

# 13 summary
s = prs.slides.add_slide(BLANK); head(s, "정리 & 향후")
tb(s, Inches(0.6), Inches(1.35), Inches(12.2), Inches(5.4), [
    B("완료", 18, NAVY, True),
    B("• 실제 CFAST/FDS/SWMM → OpenSees GT 파이프라인 (양 재해)", 15, GRAY),
    B("• FDS 고정밀 검증·보정(×2.23), 데이터 검증(분류기 90%), 4등급 붕괴 시나리오", 15, GRAY),
    B("• 시각화 2타입, PINN 포어캐스팅(자체+실데이터)", 15, GRAY),
    B("", 8),
    B("향후", 18, BLUE, True),
    B("• 붕괴 포함 4등급 분류기 재학습 / 규모 추가 확대", 15, GRAY),
    B("• LAS 실건물 형상 시각화 (검토완료, 샘플 확보 후 구현)", 15, GRAY),
    B("• PINN 본학습(GPU), 연기층 물리 정교화", 15, GRAY),
])

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(f"saved {OUT}  ({len(prs.slides._sldIdLst)} slides)")
