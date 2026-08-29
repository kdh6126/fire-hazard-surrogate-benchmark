# -*- coding: utf-8 -*-
"""Facility-type physical-response parameter SYSTEM (development direction 2).
Concept figure + report deck. Definition only (no simulation)."""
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


def concept():
    fig, ax = plt.subplots(figsize=(13.0, 6.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    # left: facility types (swappable parameter layer)
    facs = [("건축물", "부재온도·철근강도 / 침수심·부력", "#2E7D32"),
            ("교량", "거더온도·처짐 / 세굴심·양압력", "#EF6C00"),
            ("도로·제방", "— / 포화도·사면 FS", "#6A1B9A"),
            ("터널", "라이닝온도·폭렬 / 침수·부력", "#C62828"),
            ("제방·댐", "— / 월류·파이핑(i/i_cr)", "#00695C")]
    y0 = 86; dy = 17
    for i, (nm, par, c) in enumerate(facs):
        y = y0 - i * dy
        ax.add_patch(FancyBboxPatch((2, y - 6), 34, 12, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    linewidth=1.6, edgecolor=c, facecolor=c, alpha=0.10))
        ax.text(4, y + 2.2, nm, fontsize=12, fontweight="bold", color=c)
        ax.text(4, y - 3.0, par, fontsize=8.2, color="#333")
        ax.add_patch(FancyArrowPatch((36, y), (47, 60), arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.3, color=c, alpha=0.55))
    ax.text(2, 97, "시설물 유형 (물리응답 파라미터 = 교체 가능)", fontsize=12, fontweight="bold", color="#333")
    # center pipeline (common)
    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.5",
                                    linewidth=2, edgecolor=c, facecolor=c, alpha=0.92))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=11.5, color="white", fontweight="bold")
    box(47, 52, 40, 14, "L1  물리응답 예측 (PINN)\n지배물리 잔차 = 유형별 교체", "#283593")
    ax.add_patch(FancyArrowPatch((67, 52), (67, 44), arrowstyle="-|>", mutation_scale=18, linewidth=2.5, color="#555"))
    box(49, 30, 36, 12, "L2  손상 예측 (확률)\n수요-내력 DCR → 손상등급", "#AD1457")
    ax.add_patch(FancyArrowPatch((67, 30), (67, 22), arrowstyle="-|>", mutation_scale=18, linewidth=2.5, color="#555"))
    box(50, 8, 34, 12, "손상등급(5) + 손상률\n→ 피해액·복구시간", "#455A64")
    ax.text(67, 70, "구조(L1→L2)는 공통 · 물리법칙/내력지표만 교체", ha="center", fontsize=11,
            fontweight="bold", color="#283593")
    fig.tight_layout()
    out = FIG / "facility_parameter_concept.png"; fig.savefig(out, dpi=145, bbox_inches="tight"); plt.close(fig)
    print(f"saved {out}"); return out


from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
NAVY = RGBColor(0x1A, 0x23, 0x7E); DARK = RGBColor(0x26, 0x32, 0x38); GRY = RGBColor(0x55, 0x55, 0x55)
GRN = RGBColor(0x2E, 0x7D, 0x32); AMB = RGBColor(0xE6, 0x6C, 0x00)


def _title(s, t, sub=None):
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = t
    r.font.size = Pt(26); r.font.bold = True; r.font.color.rgb = NAVY
    if sub:
        t2 = s.shapes.add_textbox(Inches(0.5), Inches(1.02), Inches(12.3), Inches(0.5))
        r2 = t2.text_frame.paragraphs[0].add_run(); r2.text = sub
        r2.font.size = Pt(13); r2.font.color.rgb = GRY
    ln = s.shapes.add_shape(1, Inches(0.5), Inches(1.46), Inches(12.3), Inches(0.035))
    ln.fill.solid(); ln.fill.fore_color.rgb = NAVY; ln.line.fill.background()


def _table(s, rows, x, y, w, h, widths, headcolor=NAVY, fs=11):
    tbl = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for ci, wd in enumerate(widths):
        tbl.columns[ci].width = Inches(wd)
    for ri, row in enumerate(rows):
        for cii, val in enumerate(row):
            cell = tbl.cell(ri, cii); cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.runs[0].font.size = Pt(fs)
                if ri == 0:
                    p.runs[0].font.bold = True; p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
            if ri == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = headcolor
    return tbl


def _bullets(s, items, x=0.6, y=1.7, w=12.0, size=14):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5.2)); tf = tb.text_frame; tf.word_wrap = True
    for i, (lvl, txt, *clr) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.level = lvl
        r = p.add_run(); r.text = txt; r.font.size = Pt(size - lvl * 2)
        r.font.color.rgb = clr[0] if clr else DARK
        if lvl == 0: r.font.bold = True
        p.space_after = Pt(5)


def build(concept_png):
    prs = Presentation(); prs.slide_width = Inches(13.33); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    # 1 title
    s = prs.slides.add_slide(blank)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.6), Inches(11.7), Inches(1.6))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = "주요 시설물 유형별\n물리 응답 파라미터 체계"
    r.font.size = Pt(38); r.font.bold = True; r.font.color.rgb = NAVY
    t2 = s.shapes.add_textbox(Inches(0.8), Inches(4.8), Inches(11.7), Inches(0.7))
    r2 = t2.text_frame.paragraphs[0].add_run()
    r2.text = "개발방향 ② — 건축물 구현완료 · 교량/도로/터널/제방 체계 정의  ·  ETRI · PINN_CODEX"
    r2.font.size = Pt(14); r2.font.color.rgb = GRY
    # 2 concept
    s = prs.slides.add_slide(blank)
    _title(s, "공통 계층구조 + 유형별 파라미터 교체", "구조(L1→L2)는 공통, 물리법칙·내력지표만 교체")
    s.shapes.add_picture(str(concept_png), Inches(0.6), Inches(1.6), width=Inches(12.1))
    # 3 building (done)
    s = prs.slides.add_slide(blank)
    _title(s, "① 건축물 (RC 라멘조) — 구현 완료", "")
    _table(s, [["재해", "물리응답 변수 (L1)", "지배 물리법칙", "수요-내력 지표 (L2)"],
               ["화재", "부재온도 T(t), 철근강도 fy(T)", "에너지보존 + 1D 열전도", "기둥 축력 DCR, 층간변위 IDR, 열폭주"],
               ["홍수", "침수심 h(t), 유속 v", "질량보존 + 2D 천수 + ASCE", "전단 DCR, 부력비(flotation)"]],
           0.6, 1.8, 12.1, 2.4, [1.3, 4.0, 3.4, 3.4], GRN)
    _bullets(s, [(0, "손상등급: 정상/손상/고위험/붕괴 — CFAST·SWMM·2D → OpenSees로 구현·검증·학습 완료", GRN)], y=4.5, size=14)
    # 4 bridge
    s = prs.slides.add_slide(blank)
    _title(s, "② 교량 (Bridge) — 체계 정의", "세굴이 붕괴 주원인")
    _table(s, [["재해", "물리응답 변수 (L1)", "지배 물리법칙", "수요-내력 지표 (L2)"],
               ["화재", "거더/받침 온도, 처짐 δ", "열전달 + 열응력·열처짐", "거더 휨/전단 DCR, 처짐비, 받침변위"],
               ["홍수", "수위 h, 유속 v, 세굴심 d_s", "세굴(HEC-18), 양압력·부력", "세굴심/기초근입 비, 교각 횡변위"]],
           0.6, 1.8, 12.1, 2.4, [1.3, 4.0, 3.4, 3.4], RGBColor(0xEF,0x6C,0x00))
    _bullets(s, [(0, "핵심 파라미터: 세굴심 d_s (HEC-18), 유목 충격, 양압력 / 손상: 정상·경미·세굴주의·기초세굴·유실", AMB)], y=4.5, size=13)
    # 5 road + tunnel
    s = prs.slides.add_slide(blank)
    _title(s, "③ 도로·제방  /  ④ 터널 — 체계 정의", "")
    _table(s, [["유형·재해", "물리응답 변수 (L1)", "지배 물리법칙", "수요-내력 지표 (L2)"],
               ["도로·제방(홍수)", "침수심 h, 포화도 S, 세굴", "침투(Darcy) + 사면안정 + 세굴", "사면 안전율 FS, CBR저하, 월류수심"],
               ["터널(화재)", "라이닝온도 T(x,t), 폭렬깊이", "열전도 + 폭렬 + 열응력", "라이닝 압축/휨 DCR, 폭렬/피복 비"],
               ["터널(홍수)", "유입량 Q, 침수심, 부력", "유입-배수 질량수지 + 부력", "침수심/한계, 배수여유, 부력 안전율"]],
           0.6, 1.8, 12.1, 3.0, [2.3, 3.5, 3.4, 2.9], RGBColor(0x6A,0x1B,0x9A))
    _bullets(s, [(0, "도로/제방 손상: 노면침수·노체포화·세굴유실·제체붕괴 / 터널: 표면손상·폭렬·라이닝손상·붕락", AMB)], y=5.1, size=12.5)
    # 6 matrix
    s = prs.slides.add_slide(blank)
    _title(s, "종합 매트릭스 (시설물 × 재해)", "핵심 물리응답 파라미터 + 구현 상태")
    _table(s, [["시설물", "화재 핵심응답", "홍수 핵심응답", "공통 손상지표", "상태"],
               ["건축물", "부재온도·철근강도", "침수심·유속·부력", "축력/전단 DCR, IDR", "구현"],
               ["교량", "거더온도·처짐", "세굴심·양압력", "휨/전단 DCR, 세굴비", "정의"],
               ["도로·제방", "(작음)", "포화도·사면 FS", "사면 FS, 유실", "정의"],
               ["터널", "라이닝온도·폭렬", "침수·부력", "라이닝 DCR, 폭렬깊이", "정의"],
               ["제방·댐", "—", "월류·파이핑(i/i_cr)", "i/i_cr, 사면 FS", "정의"]],
           0.6, 1.8, 12.1, 3.3, [1.8, 2.9, 2.9, 3.0, 1.5], NAVY, fs=11)
    # 7 PINN apply + status
    s = prs.slides.add_slide(blank)
    _title(s, "PINN 적용 방식 + 상태", "유형 공통: 구조·코드 재사용, 물리함수만 교체")
    _bullets(s, [
        (0, "PINN 적용 (유형 공통)", NAVY),
        (1, "각 유형 지배물리(세굴·침투·열전도·폭렬·사면)를 PINN 잔차항으로 사용"),
        (1, "교량 세굴률 ODE, 도로 Richards 침투, 터널 열전도(건물 모듈 재사용)"),
        (1, "L1/L2 구조·코드 재사용 → 물리법칙 함수·내력지표만 교체하면 유형 확장"),
        (0, "상태 (개발방향 ②)", NAVY),
        (1, "5개 주요 유형 파라미터 체계 정립 완료 (본 자료)", GRN),
        (1, "건축물: 구현·검증·학습 완료", GRN),
        (1, "교량·도로·터널·제방: 체계 정의 → 후속 구현", AMB),
    ], size=15)
    out = SL / "facility_parameter_system.pptx"; prs.save(str(out)); print(f"saved {out}"); return out


if __name__ == "__main__":
    build(concept())
