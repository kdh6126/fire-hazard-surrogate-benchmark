"""Generate a summary presentation (.pptx) of the fire + flood building-damage
GT dataset work: simulators, validation against real CFAST/FDS/SWMM/OpenSees,
the proxy-vs-FE finding, and the BIM-style visualization PoC.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).resolve().parent
OUT = HERE / "발표자료_재해손상GT.pptx"

KFONT = "Malgun Gothic"          # Korean-capable font
NAVY = RGBColor(0x1F, 0x33, 0x55)
BLUE = RGBColor(0x1F, 0x6F, 0xB2)
RED = RGBColor(0xC0, 0x39, 0x2B)
GRAY = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _set(run, size, color=NAVY, bold=False, font=KFONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font


def textbox(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor_top=True):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (txt, size, color, bold) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = txt
        _set(r, size, color, bold)
        p.space_after = Pt(4)
    return tb


def bar(slide, color=BLUE, h=Inches(0.12)):
    box = slide.shapes.add_shape(1, 0, 0, SW, h)
    box.fill.solid(); box.fill.fore_color.rgb = color
    box.line.fill.background()


def title_slide(title, subtitle, meta):
    s = prs.slides.add_slide(BLANK)
    band = s.shapes.add_shape(1, 0, Inches(2.3), SW, Inches(2.0))
    band.fill.solid(); band.fill.fore_color.rgb = NAVY; band.line.fill.background()
    textbox(s, Inches(0.8), Inches(2.55), Inches(11.7), Inches(1.0),
            [(title, 36, WHITE, True)])
    textbox(s, Inches(0.8), Inches(3.5), Inches(11.7), Inches(0.6),
            [(subtitle, 20, RGBColor(0xCF, 0xE0, 0xF0), False)])
    textbox(s, Inches(0.8), Inches(4.7), Inches(11.7), Inches(0.6),
            [(meta, 14, GRAY, False)])
    return s


def content_slide(title, bullets, image=None, image_w=Inches(5.2), note=None):
    s = prs.slides.add_slide(BLANK)
    bar(s)
    textbox(s, Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8),
            [(title, 26, NAVY, True)])
    tw = Inches(7.0) if image else Inches(12.1)
    textbox(s, Inches(0.6), Inches(1.35), tw, Inches(5.4), bullets)
    if image and Path(image).exists():
        s.shapes.add_picture(str(image), Inches(7.7), Inches(1.4), width=image_w)
    if note:
        textbox(s, Inches(0.6), Inches(6.95), Inches(12.1), Inches(0.4),
                [(note, 11, GRAY, False)])
    return s


def two_image_slide(title, bullets, img1, img2):
    s = prs.slides.add_slide(BLANK)
    bar(s)
    textbox(s, Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8),
            [(title, 26, NAVY, True)])
    textbox(s, Inches(0.6), Inches(1.3), Inches(12.1), Inches(0.9), bullets)
    if Path(img1).exists():
        s.shapes.add_picture(str(img1), Inches(0.7), Inches(2.5), width=Inches(5.9))
    if Path(img2).exists():
        s.shapes.add_picture(str(img2), Inches(6.9), Inches(2.5), width=Inches(5.9))
    return s


B = lambda t, sz=18, c=NAVY, bold=False: (t, sz, c, bold)

# ----------------------------------------------------------------------- 1
title_slide(
    "화재·강수 기반 건물 손상 Ground-Truth 데이터셋",
    "물리 시뮬레이터 연계 · 실측 검증 · 구조해석 라벨링",
    "ETRI · 2026-06-09 · 화재(기구축) + 강수(신규) 통합 정리",
)

# ----------------------------------------------------------------------- 2
content_slide("배경 & 목표", [
    B("• 목표: 재해(화재·강수) → 건물 손상까지 이어지는 GT 데이터셋 생성", 19, NAVY, True),
    B("• 입력은 BIM 상세 대신 토지대장급(층수·면적·층고)으로 표준 골조 자동생성", 17, GRAY),
    B("", 8),
    B("• 2차 연계 구조 (재해 시뮬레이터 → 구조 시뮬레이터)", 19, NAVY, True),
    B("    화재: FDS/CFAST  →  OpenSees(thermal)", 17, GRAY),
    B("    강수: SWMM/HEC-RAS  →  OpenSees(hydro load)", 17, GRAY),
    B("", 8),
    B("• 원칙: 물리 기반 reduced-order 모델 + 실제 시뮬레이터로 검증", 19, BLUE, True),
    B("• 대량 생성·무료·검증가능성 위해 OpenSees(openseespy) 채택", 17, GRAY),
])

# ----------------------------------------------------------------------- 3
content_slide("전체 아키텍처 — 2개 독립 파이프라인", [
    B("화재와 강수는 완전히 분리된 파이프라인 (통합 안 함)", 18, NAVY, True),
    B("", 6),
    B("[화재]  BuildingConfig → 2-zone 에너지 ODE → 온도 시계열", 16, RED, True),
    B("        → enrich(열-구조) → 손상 라벨 / CFAST·FDS 검증", 15, GRAY),
    B("", 6),
    B("[강수]  FloodConfig → SCS-CN 유출 + 저류 ODE → 침수·유속", 16, BLUE, True),
    B("        → ASCE7 하중 → OpenSees FE 구조해석 → 손상 라벨", 15, GRAY),
    B("        / SWMM 검증", 15, GRAY),
    B("", 6),
    B("공통 출력 스키마: scenario_csv / scenarios.json / opensees_inputs", 15, NAVY),
    B("문서: pipeline_docs/FIRE_pipeline.md, FLOOD_pipeline.md (변수표 포함)", 14, GRAY),
])

# ----------------------------------------------------------------------- 4
content_slide("화재 파이프라인 (기구축)", [
    B("Hazard 엔진: 구획별 2-zone 에너지보존 ODE", 18, RED, True),
    B("• 에너지보존 + 벽전도 + 환기 + 복사 손실", 15, GRAY),
    B("• 연기층 높이, 플래시오버(600℃), 층간 열전달", 15, GRAY),
    B("", 6),
    B("열-구조 연성변수(enrich):", 17, NAVY, True),
    B("• 강재 E(T)/fy(T) 저감, thermal_strain", 15, GRAY),
    B("• deformation_index, cumulative_thermal_damage, failure_margin", 15, GRAY),
    B("", 6),
    B("검증: 실제 CFAST 7.7.5 / FDS 20개 시나리오", 16, BLUE, True),
    B("• FDS 중앙온도 MAE ~27–33℃ (양호)", 15, GRAY),
    B("• 구조 손상은 아직 proxy → OpenSees-thermal 검증 예정", 15, RED),
], image="viz_frames/scenario_040_fire_peak.png", image_w=Inches(5.0),
   note="발화층이 온도에 따라 발광 (BIM-style 시각화)")

# ----------------------------------------------------------------------- 5
content_slide("강수 파이프라인 (신규 구축)", [
    B("Hazard 엔진: 강우 → 유출 → 침수", 18, BLUE, True),
    B("• 설계강우: IDF → alternating-block (Huff 분위)", 15, GRAY),
    B("• 유출: SCS Curve Number (HEC-HMS 표준)", 15, GRAY),
    B("• 침수: 저류 연속방정식 ODE + 배수구 한계유출", 15, GRAY),
    B("• 유속: Froude 폐합 v=Fr·√(gh)", 15, GRAY),
    B("", 6),
    B("하중: ASCE 7-22 / FEMA P-259", 17, NAVY, True),
    B("• 정수압·동수압·부력·잔해충격", 15, GRAY),
    B("", 6),
    B("건물 클래스(FFE): 성토 / 지면 / 반지하", 16, BLUE, True),
    B("• 반지하(음수 FFE) → 얕은 침수에도 손상 (한국 도시침수 반영)", 15, GRAY),
], image="viz_frames/scenario_007_flood_peak.png", image_w=Inches(5.0),
   note="하부층이 침수심으로 채워지고 외부 수면 표시")

# ----------------------------------------------------------------------- 6
content_slide("강수 — 건물 클래스별 손상 분포", [
    B("층수·면적은 토지대장급, 지반등급(FFE)이 손상 좌우", 18, NAVY, True),
    B("", 6),
    B("• 성토(elevated): 대부분 무손상 (하천범람 시만)", 16, GRAY),
    B("• 지면(ground): 침수심에 따라 손상 분산", 16, GRAY),
    B("• 반지하(semi_basement): 거의 항상 손상/고위험", 16, RED, True),
    B("", 6),
    B("→ 물리적으로 타당한 3-클래스 균형 라벨 확보", 16, BLUE, True),
    B("   (normal/damage/high_risk)", 15, GRAY),
], image="flood_figures/fig_inundation_by_class.png", image_w=Inches(5.4))

# ----------------------------------------------------------------------- 7
content_slide("검증 ① 유출 모델 vs 실제 EPA-SWMM", [
    B("reduced SCS-CN 모델을 실제 SWMM 엔진과 대조 (200개)", 18, NAVY, True),
    B("", 8),
    B("• Pearson r = 0.9895", 20, BLUE, True),
    B("• 회귀 기울기 ≈ 1.0 (거의 1:1)", 17, GRAY),
    B("• 평균 상대오차 15% (일정 +17mm 오프셋)", 17, GRAY),
    B("• 보정계수 k=1.08 → 오차 추가 감소", 17, GRAY),
    B("", 8),
    B("→ Hazard(유출)은 GT급 신뢰도", 18, BLUE, True),
], image="flood_swmm_validation_200/fig_flood_swmm_runoff_scatter.png", image_w=Inches(4.8))

# ----------------------------------------------------------------------- 8
content_slide("검증 ② 구조해석 — 실제 OpenSees FE", [
    B("openseespy 2D RC 골조 정적해석 (200개)", 18, NAVY, True),
    B("• 외팔보 PL³/3EI 해석해와 정확히 일치 후 사용", 15, GRAY),
    B("• 200개 100% 수렴, 실패 0 (4초)", 15, GRAY),
    B("", 8),
    B("핵심: 침수 측방하중(수천 kN)도 IDR < 0.0005", 17, NAVY, True),
    B("• RC 골조는 base shear 용량 내에서 버팀", 15, GRAY),
    B("• 침수의 구조파괴는 부력 부상(flotation)이 지배", 16, RED, True),
], image="flood_figures/fig_drift_vs_flotation.png", image_w=Inches(5.2))

# ----------------------------------------------------------------------- 9
content_slide("핵심 발견 — proxy vs 실제 FE", [
    B("단순 proxy 공식이 구조 손상을 과대평가", 19, RED, True),
    B("", 8),
    B("            proxy   →   OpenSees FE", 16, NAVY, True),
    B("  normal     75            155", 16, GRAY),
    B("  damage     42             36", 16, GRAY),
    B("  high_risk  83              9", 16, RED, True),
    B("", 6),
    B("• 라벨 일치율 42% (proxy capacity 공식 과소)", 16, GRAY),
    B("", 8),
    B("→ '실제 시뮬레이터로 돌린다'는 판단이 옳았음", 17, BLUE, True),
    B("→ GT 라벨은 FE(structural_risk_level) 사용 권장", 16, NAVY, True),
], image="flood_figures/fig_proxy_vs_opensees_confusion.png", image_w=Inches(4.6))

# ----------------------------------------------------------------------- 10
two_image_slide("BIM-style 시각화 PoC (프레임별 애니메이션)", [
    B("면적을 박스로 압출 → 층/구획을 hazard 색상으로 → 40프레임 GIF", 17, NAVY, True),
    B("화재: 발화층 온도 발광(hot) / 강수: 하부층 침수심(Blues)+수면 평면", 15, GRAY),
], "viz_frames/scenario_040_fire_peak.png", "viz_frames/scenario_007_flood_peak.png")

# ----------------------------------------------------------------------- 11
content_slide("GT 신뢰성 요약 & 한계", [
    B("✅ 강수 Hazard(유출): SWMM r≈0.99 → GT급", 17, BLUE, True),
    B("✅ 강수 구조손상: 실제 OpenSees FE → GT 라벨 사용 가능", 17, BLUE, True),
    B("⚠️ 화재 구조손상: 아직 proxy → OpenSees-thermal 검증 필요", 17, RED, True),
    B("⚠️ 화재 Hazard: CFAST peak 편차 큼 → FDS 중앙온도 기준 신뢰", 16, GRAY),
    B("", 8),
    B("한계", 17, NAVY, True),
    B("• 단방향(one-way) 연계 (데이터셋용으로 충분)", 15, GRAY),
    B("• 건물은 토지대장급 입력 기반 표준 골조 (BIM 상세 아님)", 15, GRAY),
])

# ----------------------------------------------------------------------- 12
content_slide("산출물 & 향후 계획", [
    B("산출 코드/문서", 18, NAVY, True),
    B("• building_flood_pipeline.py / add_flood_damage_labels.py", 15, GRAY),
    B("• validate_flood_swmm.py / flood_structural_opensees.py", 15, GRAY),
    B("• visualize_building.py / generate_flood_figures.py", 15, GRAY),
    B("• pipeline_docs/ (FIRE·FLOOD 변수표 + GT 검증 리포트)", 15, GRAY),
    B("", 8),
    B("향후 계획", 18, BLUE, True),
    B("1. 화재 구조손상 OpenSees-thermal 실해석 검증 (다음 단계)", 16, RED, True),
    B("   → openseespy thermal 빌드(Steel01Thermal) 사용 가능 확인됨", 15, GRAY),
    B("2. 구조모델에 기둥 전단·세굴·잔해 국부파괴 추가", 15, GRAY),
    B("3. proxy 라벨 → FE 라벨로 정답 갱신", 15, GRAY),
])

prs.save(str(OUT))
print(f"Saved: {OUT}")
print(f"Slides: {len(prs.slides._sldIdLst)}")
