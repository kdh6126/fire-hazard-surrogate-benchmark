# -*- coding: utf-8 -*-
"""Comprehensive presentation of the whole project: a master flowchart + detailed
slides covering the fire/flood simulation chains, validation, damage-class
realism, datasets, PINN forecasting, and the Stage-2 damage model.

  python code/generate_full_presentation.py
  -> figures/master_flowchart.png
  -> slides/PINN_full_presentation.pptx
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
SL = ROOT / "slides"; SL.mkdir(exist_ok=True)

# Korean font for matplotlib
for cand in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
             "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
             "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(cand).exists():
        fm.fontManager.addfont(cand)
        plt.rcParams["font.family"] = fm.FontProperties(fname=cand).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

C = {"in": "#37474F", "fire": "#E65100", "flood": "#1565C0", "gt": "#6A1B9A",
     "val": "#2E7D32", "data": "#00695C", "pinn": "#283593", "s2": "#AD1457", "out": "#455A64"}


def _box(ax, x, y, w, h, text, color, fs=10, fc=None, tc="white"):
    fc = fc or color
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                linewidth=1.5, edgecolor=color, facecolor=fc, alpha=0.95))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold", wrap=True)


def _arrow(ax, x1, y1, x2, y2, color="#555", lw=2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18,
                                 linewidth=lw, color=color))


def master_flowchart():
    fig, ax = plt.subplots(figsize=(13.3, 7.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    # input
    _box(ax, 32, 91, 36, 7, "건물 기본정보 + 재난 시나리오 입력\n(층수·면적·구조·HRR / 강우·유역)", C["in"], 11)
    # two hazard columns
    fx, wx = 8, 38; gx = 54
    _arrow(ax, 42, 91, 27, 84); _arrow(ax, 58, 91, 73, 84)
    # FIRE chain
    _box(ax, fx, 78, wx, 6, "① CFAST / FDS  —  가스온도 T_g(t)", C["fire"], 10)
    _box(ax, fx, 69, wx, 6, "② 1D 단면 열전도 (FTMI-lite) — 철근온도\n(가스→대류·복사→두께방향 전도)", C["fire"], 9)
    _box(ax, fx, 60, wx, 6, "③ OpenSees-thermal  —  열-구조 해석", C["fire"], 10)
    _arrow(ax, fx + wx / 2, 78, fx + wx / 2, 75); _arrow(ax, fx + wx / 2, 69, fx + wx / 2, 66)
    # FLOOD chain
    _box(ax, gx, 78, wx, 6, "① SWMM  —  강우·관망 월류량 Q(t)", C["flood"], 10)
    _box(ax, gx, 69, wx, 6, "② 2D 천수방정식 (자체 솔버) — 침수심·유속\n(건물 footprint 장애물, HEC-RAS 동급)", C["flood"], 9)
    _box(ax, gx, 60, wx, 6, "③ ASCE 7-22 하중 → OpenSees 구조해석", C["flood"], 10)
    _arrow(ax, gx + wx / 2, 78, gx + wx / 2, 75); _arrow(ax, gx + wx / 2, 69, gx + wx / 2, 66)
    # GT
    _arrow(ax, fx + wx / 2, 60, 46, 53); _arrow(ax, gx + wx / 2, 60, 54, 53)
    _box(ax, 28, 46, 44, 6.5, "4등급 손상 Ground-Truth\nnormal / damage / high_risk / collapse", C["gt"], 11)
    # validation + datasets side
    _box(ax, 2, 46, 22, 6.5, "검증: Steckler·FDS×2.23\nRitter·Stoker·ISO-834", C["val"], 8.5)
    _box(ax, 76, 46, 22, 6.5, "데이터셋: real_fire/flood_1000\n+ 전파 collapse(76)", C["data"], 8.5)
    _arrow(ax, 24, 49, 28, 49); _arrow(ax, 76, 49, 72, 49)
    # PINN stage 1
    _arrow(ax, 50, 46, 50, 40)
    _box(ax, 22, 32, 56, 7, "PINN Stage-1 : 강도 포어캐스팅 (물리잔차 soft-constraint)\n온도 T(t)=에너지보존 · 수심 h(t)=질량보존 | MLP/Fourier/SIREN | 화재 +50~70%", C["pinn"], 9.5)
    _arrow(ax, 50, 32, 50, 26)
    # Stage 2
    _box(ax, 26, 18, 48, 6.5, "Stage-2 : 확률 손상모델 (softmax)\nP(4등급) + 기대손상률 E[r] | acc 0.96", C["s2"], 10)
    _arrow(ax, 50, 18, 50, 12)
    # output
    _box(ax, 20, 4, 60, 6.5, "손상등급 확률 + 손상률  →  (그림 2.27)  피해액 · 복구시간 산정", C["out"], 11)
    ax.text(50, 99, "재난→구조손상 예측 시뮬레이터 + 2단계 PINN  전체 파이프라인",
            ha="center", va="top", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = FIG / "master_flowchart.png"
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"saved {out}")
    return out


# ---------------------------------------------------------------------------
# PPTX deck
# ---------------------------------------------------------------------------
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

NAVY = RGBColor(0x1A, 0x23, 0x7E); DARK = RGBColor(0x26, 0x32, 0x38)
GRAY = RGBColor(0x55, 0x55, 0x55); ACC = RGBColor(0xC6, 0x28, 0x28)


def _title(slide, prs, text, sub=None):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9))
    p = tb.text_frame.paragraphs[0]; r = p.add_run(); r.text = text
    r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = NAVY
    if sub:
        tb2 = slide.shapes.add_textbox(Inches(0.5), Inches(1.05), Inches(12.3), Inches(0.5))
        p2 = tb2.text_frame.paragraphs[0]; r2 = p2.add_run(); r2.text = sub
        r2.font.size = Pt(13); r2.font.color.rgb = GRAY
    ln = slide.shapes.add_shape(1, Inches(0.5), Inches(1.5), Inches(12.3), Inches(0.04))
    ln.fill.solid(); ln.fill.fore_color.rgb = NAVY; ln.line.fill.background()


def _bullets(slide, items, x=0.6, y=1.7, w=6.0, h=5.4, size=14):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True
    for i, (lvl, txt, *clr) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = lvl; r = p.add_run(); r.text = txt
        r.font.size = Pt(size - lvl * 2); r.font.color.rgb = clr[0] if clr else DARK
        if lvl == 0:
            r.font.bold = True
        p.space_after = Pt(5)


def _img(slide, path, x, y, w=None, h=None):
    if Path(path).exists():
        kw = {}
        if w: kw["width"] = Inches(w)
        if h: kw["height"] = Inches(h)
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def build_deck(flowchart_png):
    prs = Presentation(); prs.slide_width = Inches(13.33); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 1 Title
    s = prs.slides.add_slide(blank)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.7), Inches(2.0))
    p = tb.text_frame.paragraphs[0]; r = p.add_run()
    r.text = "재난(화재·홍수) → 구조손상 예측 시뮬레이터\n+ 2단계 PINN 포어캐스팅"
    r.font.size = Pt(36); r.font.bold = True; r.font.color.rgb = NAVY
    tb2 = s.shapes.add_textbox(Inches(0.8), Inches(4.6), Inches(11.7), Inches(1.2))
    p2 = tb2.text_frame.paragraphs[0]; r2 = p2.add_run()
    r2.text = ("검증된 실 시뮬레이터(CFAST/FDS/SWMM + OpenSees)로 손상 GT 생성  →  "
               "PINN으로 강도 포어캐스팅  →  확률 손상모델\nETRI · PINN_CODEX")
    r2.font.size = Pt(15); r2.font.color.rgb = GRAY

    # 2 Master flowchart
    s = prs.slides.add_slide(blank)
    _title(s, prs, "전체 파이프라인 플로우차트", "입력 → 화재/홍수 시뮬레이션 → 손상 GT → PINN 2단계 → 피해 산정")
    _img(s, flowchart_png, 0.7, 1.65, w=12.0)

    # 3 Motivation / why PINN
    s = prs.slides.add_slide(blank)
    _title(s, prs, "문제의식 — 왜 PINN인가", "실재난 데이터가 거의 없는데 건물 손상을 어떻게 예측하나")
    _bullets(s, [
        (0, "① 실재난 손상 데이터는 희소", ACC),
        (1, "한 건물이 실제로 불타거나 침수돼 부재별로 점검한 기록은 거의 없음"),
        (0, "② 해결: 검증된 시뮬레이터로 물리기반 GT 생성"),
        (1, "CFAST/FDS(화재)·SWMM(홍수) + OpenSees(구조) → 손상유형·손상률·손상부재"),
        (0, "③ PINN으로 빠르게 포어캐스팅 + 외삽"),
        (1, "물리법칙(에너지·질량보존)을 손실항으로 → 데이터 희소해도 외삽 안정"),
        (1, "관측 일부만으로 미래 온도·수심 예측 → 손상 확률"),
        (0, "④ 우리 역할 = 표준 피해산정 체계(그림 2.27)의 가장 어려운 Input 생성", NAVY),
    ], w=12.0, size=15)

    # 4 Fire chain
    s = prs.slides.add_slide(blank)
    _title(s, prs, "화재 시뮬레이션 체인 (상세)", "CFAST/FDS → 1D 열전도 → OpenSees-thermal")
    _bullets(s, [
        (0, "① CFAST/FDS — 가스온도 T_g(t)"),
        (1, "다구획 화재, HRR·환기 조건 입력 → 구획 상부층 온도"),
        (1, "FDS 대비 ×2.23 보정(화재실 과소평가) — Steckler·FDS로 검증"),
        (0, "② 1D 단면 열전도 (FTMI-lite, 신규)"),
        (1, "가스→대류·복사 경계→두께방향 전도→철근온도 (후방오일러 음해)"),
        (1, "ISO-834 90분: 가스 1006°C → 철근@40mm 543°C (지연·저온, EC2 정합)"),
        (0, "③ OpenSees-thermal — 열-구조"),
        (1, "Steel01/Concrete02 Thermal, FiberThermal, eleLoad -beamThermal"),
        (1, "층간변위·기둥축력 DCR·열폭주 → 4등급 손상"),
    ], w=6.3, size=13)
    _img(s, FIG / "fire_heat_conduction.png", 6.9, 1.9, w=6.1)

    # 5 Flood chain
    s = prs.slides.add_slide(blank)
    _title(s, prs, "홍수 시뮬레이션 체인 (상세)", "SWMM → 2D 천수방정식 → ASCE 7-22 하중 → OpenSees")
    _bullets(s, [
        (0, "① SWMM — 강우·관망 월류량 Q(t)"),
        (1, "설계강우(IDF)·SCS-CN → 저류노드 침수심"),
        (0, "② 2D 천수방정식 (자체 솔버, 신규)"),
        (1, "HEC-RAS 2D와 동일 지배방정식, Rusanov FV, 건물 footprint 장애물"),
        (1, "건물 풍상면 런업 + 모서리 가속 + 후류 → depth·velocity 場"),
        (1, "Froude 폐합 대체: 강수형(감속) vs 하천형(가속) 물리적 구분"),
        (0, "③ ASCE 7-22 하중 → OpenSees"),
        (1, "정수압+동수압(½ρCd v²)+충격하중 → RC 프레임 전단 DCR·부력"),
    ], w=6.3, size=13)
    _img(s, FIG / "flood_2d_building_field.png", 6.9, 2.2, w=6.2)

    # 6 Validation fire
    s = prs.slides.add_slide(blank)
    _title(s, prs, "검증 ① 화재 — 실화재·FDS 대조", "CFAST가 실제 화재를 재현하는가")
    _bullets(s, [
        (0, "Steckler(NIST) 실측 구획화재 재현"),
        (1, "공개 실험데이터와 −0.6°C 일치 (CFAST 공식정확도 범위 내)"),
        (0, "FDS vs CFAST 보정계수 = 2.23"),
        (1, "CFAST가 화재실 온도를 ×2.2 과소평가 → 구조해석 전 보정"),
        (1, "보정 후 high_risk 분포 현실화"),
    ], w=6.0, size=14)
    _img(s, FIG / "steckler_validation.png", 6.7, 1.9, w=6.3)

    # 7 Validation flood 2D
    s = prs.slides.add_slide(blank)
    _title(s, prs, "검증 ② 홍수 2D — 해석해 교차검증 (HEC-RAS 동급)", "Ritter(건상) + Stoker(습윤상 충격파)")
    _bullets(s, [
        (0, "Ritter 댐붕괴(건상 rarefaction)"),
        (1, "깊이 L2 오차 0.95% (격자 세분화 수렴)"),
        (0, "Stoker 댐붕괴(습윤상 — 이동 충격파)"),
        (1, "깊이 L2 1.09%, 충격파 위치 1.49% — 충격 포착 정확"),
        (0, "→ dry/wet 양대 해석해 통과 = HEC-RAS 2D 동급 정합", NAVY),
        (1, "실 HEC-RAS 런 대조는 설치 시 추가(myhome 한정)"),
    ], w=5.6, size=13)
    _img(s, FIG / "flood_2d_stoker_validation.png", 6.3, 2.2, w=6.7)

    # 8 Damage class + collapse realism
    s = prs.slides.add_slide(blank)
    _title(s, prs, "손상 등급 + collapse 현실화", "단일구획 화재는 전체 붕괴가 아니다")
    _bullets(s, [
        (0, "4등급: normal / damage / high_risk / collapse"),
        (0, "문제: 단일구획 화재가 27층 전체 collapse로 오라벨"),
        (1, "방화구획 안전설계 전제상 비현실 — 국부손상이 옳음"),
        (0, "수정: 범위 인지 damage_state"),
        (1, "collapse = 여러 층(≥2) 동시 ≥500°C 내력상실 OR post-flashover 기둥압괴"),
        (1, "단일구획 → high_risk 상한 / 전파(다층) → collapse"),
        (0, "전파(travelling) collapse 데이터셋 신규 생성", NAVY),
        (1, "floor-by-floor 상향 전파 화재 80개 → collapse 76 (95%)"),
        (1, "기존 collapse_fire 재라벨: 79 → 44 (가짜 35개 교정)"),
    ], w=12.0, size=14)

    # 9 Datasets
    s = prs.slides.add_slide(blank)
    _title(s, prs, "데이터셋 요약", "검증된 시뮬레이터로 생성한 손상 GT")
    rows = [["데이터셋", "엔진", "규모", "용도"],
            ["real_fire_1000", "CFAST→OpenSees", "1000", "화재 손상 GT(보정)"],
            ["real_flood_1000", "SWMM 2D→OpenSees", "1000", "홍수 손상 GT"],
            ["collapse_fire_travelling", "전파 CFAST→OpenSees", "80 (collapse 76)", "진짜 붕괴 표본"],
            ["real_fire_fds", "FDS", "subset", "고정밀 보정"],
            ["myhome", "CFAST/SWMM", "10", "실건물 시각화"]]
    tbl = s.shapes.add_table(len(rows), 4, Inches(0.7), Inches(1.9), Inches(11.9), Inches(3.6)).table
    for ci, wdt in enumerate([3.6, 3.4, 2.6, 3.3]):
        tbl.columns[ci].width = Inches(wdt)
    for ri, row in enumerate(rows):
        for cii, val in enumerate(row):
            cell = tbl.cell(ri, cii); cell.text = val
            for para in cell.text_frame.paragraphs:
                para.runs[0].font.size = Pt(13)
                if ri == 0:
                    para.runs[0].font.bold = True; para.runs[0].font.color.rgb = RGBColor(255,255,255)
            if ri == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = NAVY

    # 10 PINN stage-1 method
    s = prs.slides.add_slide(blank)
    _title(s, prs, "PINN Stage-1 — 강도 포어캐스팅 (방법)", "건물+시나리오 → 온도/수심 미래 궤적, 물리잔차 soft-constraint")
    _bullets(s, [
        (0, "물리 응답변수 & 지배법칙 (autograd 잔차)"),
        (1, "화재 온도 T(t) — 에너지보존 dT/dt = c₁q_src − c₂(T−T_amb)"),
        (1, "홍수 수심 h(t) — 질량보존 dh/dt = a·i_in(t) − m·k·h^(5/3)"),
        (1, "물리상수는 GT에 최소제곱 캘리브레이션 (데이터 정합)"),
        (0, "설정: per-trajectory 희소관측 외삽"),
        (1, "이른 구간만 관측 → 나머지 미래 예측 (데이터 희소 = PINN의 가치)"),
        (0, "여러 아키텍처에 동일 PINN 구조: MLP / Fourier / SIREN"),
        (0, "교차검증: 5-fold, 물리 ON vs OFF 비교", NAVY),
    ], w=12.0, size=14)

    # 11 PINN results
    s = prs.slides.add_slide(blank)
    _title(s, prs, "PINN 결과 — 물리 ON vs OFF (교차검증)", "화재 +50~70% / 홍수 중립 — 정직한 결론")
    _img(s, FIG / "pinn_multimodel_cv_bars.png", 0.5, 1.7, w=7.5)
    _bullets(s, [
        (0, "화재: PINN 압승", RGBColor(0x2E,0x7D,0x32)),
        (1, "MLP +67% · Fourier +70% · SIREN +50%"),
        (1, "관측창 밖 데이터-only는 발산, 물리가 외삽 앵커"),
        (0, "홍수: 중립"),
        (1, "저류 grey-box가 SWMM 라우팅 대비 거침"),
        (1, "희소관측(10%)선 +1.8%로 전환(원리 확인)"),
        (0, "핵심: PINN 이득 ∝ 물리가 시뮬레이터를 재현하는 정도", NAVY),
    ], x=8.2, w=4.9, size=12.5)

    # 12 Stage-2
    s = prs.slides.add_slide(blank)
    _title(s, prs, "Stage-2 — 확률 손상모델", "예측 강도 + 건물특징 → 4등급 확률 + 기대손상률")
    _img(s, FIG / "stage2_damage_model.png", 0.5, 1.75, w=8.0)
    _bullets(s, [
        (0, "softmax 분류 (클래스 가중)"),
        (1, "5-fold CV, 실 GT 학습"),
        (0, "화재: acc 0.963 / F1 0.966", RGBColor(0x2E,0x7D,0x32)),
        (1, "collapse 표본은 전파 데이터셋"),
        (0, "홍수: acc 0.961", RGBColor(0x2E,0x7D,0x32)),
        (1, "희소 클래스로 macro-F1 0.73"),
        (0, "손상률 MAE 0.01"),
        (0, "→ 그림2.27 피해액 입력", NAVY),
    ], x=8.6, w=4.5, size=12.5)

    # 13 Figure 2.27 mapping
    s = prs.slides.add_slide(blank)
    _title(s, prs, "표준 피해산정 체계(그림 2.27)와의 관계", "우리 시뮬레이터 = 그림의 가장 어려운 Input 생성 엔진")
    _bullets(s, [
        (0, "그림 2.27: Input → 등급화 → 계수 → 피해액/복구시간"),
        (1, "오른쪽 3단계는 입력만 있으면 결정론적 계산"),
        (1, "유일한 난점 = 맨 왼쪽 Input(손상유형·손상률·손상부재 수)"),
        (0, "우리가 그 Input을 물리기반으로 생성", NAVY),
        (1, "손상부재 수 = OpenSees FE의 직접 출력 (추측 아님)"),
        (1, "DamageGrade(4등급)·DamageRatio → 피해액 V×r×w 투입"),
        (0, "상호보완: 우리=상류(생성) / 타기관=하류(환산)"),
    ], w=12.0, size=15)

    # 14 Honest limits + future
    s = prs.slides.add_slide(blank)
    _title(s, prs, "정직한 한계 & 후속 과제", "")
    _bullets(s, [
        (0, "정직한 한계"),
        (1, "PINN 홍수 이득은 marginal (저류물리가 거침)"),
        (1, "1D 열전도·전파 데이터셋은 신규 — 전체 1000건 재라벨은 미적용"),
        (1, "HEC-RAS·FDS 실런 대조는 설치/연산비용으로 subset 한정"),
        (0, "후속 과제", NAVY),
        (1, "(a) 전체 1000건 1D 열전도 재라벨"),
        (1, "(b) 홍수 저류 ODE → 2D 천수 reduced-order(POD)로 PINN 이득 ↑"),
        (1, "(c) HEC-RAS 2D 실런 교차검증 (myhome)"),
        (1, "(d) FTMI/SAFIR 정식 열전달, 그림2.27 피해액 연동"),
    ], w=12.0, size=15)

    # 15 Summary
    s = prs.slides.add_slide(blank)
    _title(s, prs, "요약", "")
    _bullets(s, [
        (0, "시뮬레이터: 홍수 2D 천수 솔버(Ritter·Stoker 검증), 화재 1D 열전도, 전파 collapse(76)"),
        (0, "데이터 현실화: 화재 collapse 범위게이트 + 재라벨, 시각화 온도기준 통일"),
        (0, "PINN: 다중 아키텍처 교차검증(화재 +50~70%), 2단계 확률 손상모델(acc 0.96)"),
        (0, "검증: Steckler·FDS×2.23·Ritter·Stoker·ISO-834"),
        (0, "위치: 표준 피해산정(그림2.27)의 Input 생성 엔진", NAVY),
    ], w=12.0, size=16)

    out = SL / "PINN_full_presentation.pptx"
    prs.save(str(out)); print(f"saved {out}")
    return out


if __name__ == "__main__":
    fc = master_flowchart()
    build_deck(fc)
