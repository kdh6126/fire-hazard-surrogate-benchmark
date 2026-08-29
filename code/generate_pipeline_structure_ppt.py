# -*- coding: utf-8 -*-
"""Pipeline-STRUCTURE deck: the fire/flood coupling chains as WE implement them,
mirroring the standard-diagram layout, with match/differ status vs the standard.
(Structure only — no data generation.)

  python code/generate_pipeline_structure_ppt.py
  -> figures/pipeline_structure.png
  -> slides/pipeline_structure_v2.pptx
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; SL = ROOT / "slides"; SL.mkdir(exist_ok=True)
for cand in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"]:
    if Path(cand).exists():
        fm.fontManager.addfont(cand); plt.rcParams["font.family"] = fm.FontProperties(fname=cand).get_name(); break
plt.rcParams["axes.unicode_minus"] = False

FIRE = "#E65100"; FLOOD = "#1565C0"; OK = "#2E7D32"; PART = "#EF6C00"


def _step(ax, x, y, w, h, num, title, tool, desc, status, scolor, accent):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                linewidth=1.6, edgecolor=accent, facecolor="white"))
    ax.text(x + 0.6, y + h - 1.8, num, fontsize=16, fontweight="bold", color=accent, alpha=0.5)
    ax.text(x + 0.6, y + h - 4.6, title, fontsize=11.5, fontweight="bold", color="#222")
    ax.text(x + 0.6, y + h - 6.6, tool, fontsize=9.5, fontweight="bold", color=accent)
    ax.text(x + 0.6, y + 2.0, desc, fontsize=8.3, color="#444", va="bottom")
    # status tag (strip emoji that matplotlib can't render; colour conveys status)
    status = status.replace("✅ ", "").replace("🟡 ", "")
    ax.add_patch(FancyBboxPatch((x + 0.5, y + 0.5), w - 1.0, 1.6,
                                boxstyle="round,pad=0.02,rounding_size=0.02",
                                linewidth=0, facecolor=scolor, alpha=0.16))
    ax.text(x + w / 2, y + 1.3, status, ha="center", va="center", fontsize=8.0,
            color=scolor, fontweight="bold")


def _arr(ax, x1, y, x2, color):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=20,
                                 linewidth=2.5, color=color))


def flowchart():
    fig, ax = plt.subplots(figsize=(13.3, 7.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(2, 97, "화재 파이프라인", fontsize=13, fontweight="bold", color=FIRE)
    fy, fh, fw = 70, 22, 27
    fire = [("01", "화재 시뮬레이션", "CFAST / FDS", "HRR·환기 입력\n→ 상부층 가스온도 ULT\n(FDS ×2.23 보정)", "✅ 일치 (AST 대신 ULT)", PART),
            ("02", "열전달 해석", "1D 단면 열전도", "가스→대류·복사 경계\n→ 두께방향 전도→철근온도", "🟡 모듈 완성·통합 보류", PART),
            ("03", "열-구조 해석", "OpenSees for Fire", "Steel01/Concrete02 Thermal\neleLoad -beamThermal", "✅ 일치 (재료명 차이)", OK)]
    xs = [3, 36.5, 70]
    for (n, t, tl, d, st, sc), x in zip(fire, xs):
        _step(ax, x, fy, fw, fh, n, t, tl, d, st, sc, FIRE)
    _arr(ax, 30.5, fy + fh / 2, 36, FIRE); _arr(ax, 64, fy + fh / 2, 69.5, FIRE)

    ax.text(2, 47, "홍수 파이프라인", fontsize=13, fontweight="bold", color=FLOOD)
    gy, gh, gw = 20, 22, 20.5
    flood = [("01", "강우-관망", "SWMM", "설계강우(IDF/SCS-CN)\n→ 저류노드 침수심", "✅ 일치", OK),
             ("02", "2D 침수 모델", "자체 2D 천수 솔버", "건물 footprint 장애물\n→ 침수심 h·유속 v\nRitter·Stoker 검증", "🟡 HEC-RAS 동급, DEM 미사용", PART),
             ("03", "하중 산정", "ASCE 7-22", "정수압 F_s·동수압 F_d\n·충격 F_i·부력", "✅ 일치 (부력 추가)", OK),
             ("04", "구조 해석", "OpenSees", "등가 노드/요소 하중\n→ 전단 DCR·부력", "✅ 일치", OK)]
    gxs = [3, 27, 51, 75]
    for (n, t, tl, d, st, sc), x in zip(flood, gxs):
        _step(ax, x, gy, gw, gh, n, t, tl, d, st, sc, FLOOD)
    for x1, x2 in [(23.5, 26.5), (47.5, 50.5), (71.5, 74.5)]:
        _arr(ax, x1, gy + gh / 2, x2, FLOOD)
    fig.tight_layout()
    out = FIG / "pipeline_structure.png"; fig.savefig(out, dpi=145, bbox_inches="tight"); plt.close(fig)
    print(f"saved {out}"); return out


from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
NAVY = RGBColor(0x1A, 0x23, 0x7E); DARK = RGBColor(0x26, 0x32, 0x38); GRY = RGBColor(0x55, 0x55, 0x55)
GRN = RGBColor(0x2E, 0x7D, 0x32); AMB = RGBColor(0xE6, 0x6C, 0x00)
FIRE_R = RGBColor(0xE6, 0x51, 0x00); FLOOD_R = RGBColor(0x15, 0x65, 0xC0)


def _title(s, t, sub=None):
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = t
    r.font.size = Pt(27); r.font.bold = True; r.font.color.rgb = NAVY
    if sub:
        t2 = s.shapes.add_textbox(Inches(0.5), Inches(1.04), Inches(12.3), Inches(0.5))
        r2 = t2.text_frame.paragraphs[0].add_run(); r2.text = sub
        r2.font.size = Pt(13); r2.font.color.rgb = GRY
    ln = s.shapes.add_shape(1, Inches(0.5), Inches(1.48), Inches(12.3), Inches(0.035))
    ln.fill.solid(); ln.fill.fore_color.rgb = NAVY; ln.line.fill.background()


def _table(s, rows, x, y, w, h, widths, headcolor=NAVY):
    tbl = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for ci, wd in enumerate(widths):
        tbl.columns[ci].width = Inches(wd)
    for ri, row in enumerate(rows):
        for cii, val in enumerate(row):
            cell = tbl.cell(ri, cii); cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.runs[0].font.size = Pt(11.5)
                if ri == 0:
                    p.runs[0].font.bold = True; p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
            if ri == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = headcolor
    return tbl


def _bullets(s, items, x=0.6, y=1.7, w=12.0, size=15):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5.4)); tf = tb.text_frame; tf.word_wrap = True
    for i, (lvl, txt, *clr) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.level = lvl
        r = p.add_run(); r.text = txt; r.font.size = Pt(size - lvl * 2)
        r.font.color.rgb = clr[0] if clr else DARK
        if lvl == 0: r.font.bold = True
        p.space_after = Pt(5)


def build(fc):
    prs = Presentation(); prs.slide_width = Inches(13.33); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    # 1 title
    s = prs.slides.add_slide(blank)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.6), Inches(11.7), Inches(1.6))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = "재난→구조손상 시뮬레이터\n파이프라인 구조 정리"
    r.font.size = Pt(38); r.font.bold = True; r.font.color.rgb = NAVY
    t2 = s.shapes.add_textbox(Inches(0.8), Inches(4.7), Inches(11.7), Inches(0.8))
    r2 = t2.text_frame.paragraphs[0].add_run()
    r2.text = "표준 커플링 체인(화재·홍수) 대비 — 구현 구조 및 일치/차이  ·  ETRI · PINN_CODEX"
    r2.font.size = Pt(14); r2.font.color.rgb = GRY
    # 2 structure flowchart
    s = prs.slides.add_slide(blank)
    _title(s, "전체 파이프라인 구조", "화재 3단계 · 홍수 4단계  (✅ 일치 / 🟡 부분·차이)")
    s.shapes.add_picture(str(fc), Inches(0.5), Inches(1.6), width=Inches(12.3))
    # 3 fire detail
    s = prs.slides.add_slide(blank)
    _title(s, "화재 파이프라인 — 표준 대비", "FDS/CFAST → 열전달 → OpenSees")
    _table(s, [["단계", "표준 다이어그램", "우리 구현", "상태"],
               ["01 화재시뮬", "FDS/CFAST → 가스온도 T_g 또는 AST", "CFAST+FDS → 상부층 가스온도+×2.23", "🟡 AST 대신 ULT"],
               ["02 열전달", "ABAQUS·SAFIR·FTMI → 내부온도 T(x,t)", "자체 1D 단면 열전도 (모듈 완성)", "🟡 통합 보류"],
               ["03 열-구조", "OpenSees: Steel02/ConcreteECThermal", "OpenSees: Steel01/Concrete02Thermal", "✅ 일치(명칭차)"]],
           0.6, 1.8, 12.1, 3.0, [2.4, 4.3, 4.0, 2.0], FIRE_R)
    _bullets(s, [(0, "핵심: 흐름은 표준과 동일. 열전달(02) 1D 모듈은 만들었으나 본 1000건 라벨엔 ×2.23 직접적용 중(통합 보류).", AMB)],
             y=5.1, size=13)
    # 4 flood detail
    s = prs.slides.add_slide(blank)
    _title(s, "홍수 파이프라인 — 표준 대비", "SWMM → 2D 천수 → ASCE 하중 → OpenSees")
    _table(s, [["단계", "표준 다이어그램", "우리 구현", "상태"],
               ["01 강우-관망", "SWMM → 노드 월류량 Q", "SWMM → 저류노드 침수심", "✅ 일치"],
               ["02 2D 침수", "MIKE21·HEC-RAS 2D (DEM+footprint)", "자체 2D 천수 솔버(건물 장애물)", "🟡 DEM 미사용"],
               ["03 하중 산정", "ASCE 7-22: F_s·F_d·F_i", "동일 + 부력(flotation)", "✅ 일치"],
               ["04 구조 해석", "OpenSees: 등가 하중", "OpenSees: RC 프레임·전단 DCR", "✅ 일치"]],
           0.6, 1.8, 12.1, 3.4, [2.4, 4.3, 4.0, 2.0], FLOOD_R)
    _bullets(s, [(0, "핵심: 2D(02)는 지배방정식·검증(Ritter·Stoker) HEC-RAS 동급. 단 실지형 DEM 미사용(평면+건물 장애물).", AMB)],
             y=5.5, size=13)
    # 5 differences summary
    s = prs.slides.add_slide(blank)
    _title(s, "표준 체인 대비 — 차이 요약", "흐름은 일치, 차이는 3가지")
    _bullets(s, [
        (0, "흐름(파이프라인 구조)은 표준 다이어그램과 일치", GRN),
        (0, "차이 ① 화재 열전달 — 모듈만, 통합 보류", AMB),
        (1, "1D 열전도 구현·검증(ISO834 가스1006→철근543°C)했으나 본 라벨은 아직 ×2.23 직접적용"),
        (1, "통합 시 라벨 재생성 cascade 필요 → 현재 보류"),
        (0, "차이 ② 홍수 2D — DEM 미사용", AMB),
        (1, "자체 솔버(HEC-RAS 동급, Ritter·Stoker 검증), 평면+건물 장애물 (실지형 X)"),
        (0, "차이 ③ 명칭·도구 (사소)", GRY),
        (1, "Steel01 vs Steel02 · ULT vs AST · 자체솔버 vs MIKE21 — 기능 동등"),
    ], size=15)
    # 6 status / hold
    s = prs.slides.add_slide(blank)
    _title(s, "통합 현황 & 보류 항목", "")
    _table(s, [["항목", "상태", "비고"],
               ["화재 1D 열전도", "🟡 모듈 완성 · 통합 보류", "통합 시 전체 재라벨 cascade"],
               ["홍수 2D 천수 솔버", "✅ 구현·검증·결합", "DEM은 미적용(합성데이터 실익 낮음)"],
               ["재료명/AST", "— 유지", "기능 동등, 변경 불필요"],
               ["DEM 실지형", "⏸ 보류", "실건물 적용 단계에서"]],
           0.7, 1.9, 11.9, 3.0, [3.4, 3.6, 4.9], NAVY)
    _bullets(s, [(0, "결론: 구조는 표준과 일치. 생성/통합 작업은 보류(킵). 필요 시 화재 열전도 통합부터.", NAVY)],
             y=5.2, size=14)
    out = SL / "pipeline_structure_v2.pptx"; prs.save(str(out)); print(f"saved {out}"); return out


if __name__ == "__main__":
    build(flowchart())
