# -*- coding: utf-8 -*-
"""PINN forecasting deck: target variables, backbones, PINN application,
performance + convergence, best model. Bundles existing figures."""
from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures" / "pinn"; SL = ROOT / "slides"; SL.mkdir(exist_ok=True)
NAVY = RGBColor(0x1A, 0x23, 0x7E); DARK = RGBColor(0x26, 0x32, 0x38); GRY = RGBColor(0x55, 0x55, 0x55)
GRN = RGBColor(0x2E, 0x7D, 0x32); AMB = RGBColor(0xE6, 0x6C, 0x00); RED = RGBColor(0xC6, 0x28, 0x28)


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


def _table(s, rows, x, y, w, h, widths, headcolor=NAVY, fs=12, hl=None):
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
            elif hl and ri == hl:
                cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xE8, 0xF0, 0xFE)
    return tbl


def _bul(s, items, x=0.6, y=1.7, w=12.0, size=15):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5.2)); tf = tb.text_frame; tf.word_wrap = True
    for i, (lvl, txt, *clr) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.level = lvl
        r = p.add_run(); r.text = txt; r.font.size = Pt(size - lvl * 2)
        r.font.color.rgb = clr[0] if clr else DARK
        if lvl == 0: r.font.bold = True
        p.space_after = Pt(5)


def _img(s, name, x, y, w):
    p = FIG / name
    if p.exists(): s.shapes.add_picture(str(p), Inches(x), Inches(y), width=Inches(w))


def build():
    prs = Presentation(); prs.slide_width = Inches(13.33); prs.slide_height = Inches(7.5)
    bl = prs.slide_layouts[6]
    # 1 title
    s = prs.slides.add_slide(bl)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.6), Inches(11.7), Inches(1.6))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = "PINN 포어캐스팅 모델\n— 변수·백본·성능·수렴 비교"
    r.font.size = Pt(36); r.font.bold = True; r.font.color.rgb = NAVY
    t2 = s.shapes.add_textbox(Inches(0.8), Inches(4.8), Inches(11.7), Inches(0.7))
    r2 = t2.text_frame.paragraphs[0].add_run()
    r2.text = "L1 물리응답 예측 — 무엇을 예측하고, 어떤 모델에 PINN을 붙였으며, 결과는  ·  ETRI · PINN_CODEX"
    r2.font.size = Pt(14); r2.font.color.rgb = GRY
    # 2 what/why predict
    s = prs.slides.add_slide(bl)
    _title(s, "무엇을 · 왜 예측하나", "손상은 물리응답 강도가 좌우 → 초기 일부 관측으로 미래 강도 예측")
    _bul(s, [
        (0, "화재 — 구획/부재 온도 T(t)", RGBColor(0xE6,0x51,0x00)),
        (1, "온도가 강재·콘크리트 강도저하 fy(T)를 구동 → 손상의 직접 원인"),
        (1, "보조 응답변수: 연기층 z(t), 열변형 ε(t)"),
        (0, "홍수 — 침수심 h(t)", RGBColor(0x15,0x65,0xC0)),
        (1, "깊이·유속이 정수압·동수압·부력 하중을 구동 → 손상의 직접 원인"),
        (0, "예측 방식: per-trajectory 희소관측 외삽", NAVY),
        (1, "사건 초기(화재 25%·홍수 20%)만 관측 → 나머지 미래 궤적 예측"),
        (1, "데이터 희소 → 물리 제약(PINN)이 외삽을 안정화하는 구간"),
    ], size=15)
    # 3 backbones + PINN table
    s = prs.slides.add_slide(bl)
    _title(s, "백본 모델 × 응답변수 × PINN 적용", "모든 백본에 동일 물리잔차 soft-constraint 부착")
    _table(s, [["백본 모델", "적용 응답변수", "적용 PINN 물리잔차"],
               ["MLP / Fourier / SIREN", "화재 온도 T(t)", "에너지보존 dT/dt = c₁·q_src − c₂·(T−T_amb)"],
               ["MLP / Fourier / SIREN", "홍수 침수심 h(t)", "질량보존 dh/dt = a·i_in(t) − m·k·h^(5/3)"],
               ["MLP/DLinear/NLinear/PatchTST (LTSF)", "화재 T(t)·홍수 h(t)", "동일(유한차분 잔차)"]],
           0.6, 1.8, 12.1, 2.7, [4.3, 3.0, 4.8], NAVY, fs=12)
    _bul(s, [(0, "손실 = L_data + λ·‖d(상태)/dt − f_physics‖²  (autograd 잔차, λ=0.5)", DARK),
             (0, "백본: 좌표망(MLP·Fourier·SIREN) = 본 결과 / LTSF(DLinear·PatchTST 등) = 추가 검증", GRY)],
         y=4.7, size=13)
    # 4 performance + convergence (key figure)
    s = prs.slides.add_slide(bl)
    _title(s, "성능 + 로스 수렴속도", "PINN이 더 빠르고 낮게 수렴")
    _img(s, "forecast_performance_convergence.png", 0.3, 1.8, 12.7)
    _bul(s, [(0, "화재: no-PINN ~0.48 정체 → PINN epoch 100에 0.15 급수렴 / 홍수: PINN 0.29로 더 빠른 수렴", DARK)],
         y=6.4, size=12)
    # 5 backbone bars + trajectory
    s = prs.slides.add_slide(bl)
    _title(s, "백본별 성능 + 궤적 예측 비교", "")
    _img(s, "pinn_multimodel_cv_bars.png", 0.3, 1.7, 7.3)
    _img(s, "pinn_multimodel_traj_fire.png", 7.8, 2.2, 5.3)
    _bul(s, [(0, "좌: 백본별 nRMSE(화재 +50~70%, 홍수 중립)", DARK), (0, "우: 관측창 이후 PINN(파랑)이 GT 추종", DARK)],
         x=7.8, y=5.4, w=5.3, size=11)
    # 6 BEST fire model
    s = prs.slides.add_slide(bl)
    _title(s, "화재 최적 모델 (실험 기준)", "per-trajectory + PINN 기준 nRMSE")
    _table(s, [["모델", "PINN nRMSE", "순위", "비고"],
               ["MLP", "0.154", "1위 (최적)", "가장 단순·빠름·수렴빠름(epoch~100)"],
               ["Fourier", "0.156", "2위 (동급)", "급변동 포착, MLP와 사실상 동급"],
               ["SIREN", "0.287", "3위", "본 과제엔 부적합"]],
           0.6, 1.9, 12.1, 2.6, [2.2, 2.6, 2.8, 4.5], RGBColor(0xE6,0x51,0x00), fs=13, hl=1)
    _bul(s, [(0, "결론: 화재 최적 = MLP + PINN (nRMSE 0.154)", GRN),
             (1, "정확도 최상 + 가장 단순·빠름 → 실배포 권장"),
             (1, "Fourier는 동급 대안, SIREN은 제외")],
         y=4.9, size=15)
    # 7 application condition — model selection by data regime
    s = prs.slides.add_slide(bl)
    _title(s, "적용 조건 — 데이터 레짐별 모델 선택", "본 과제는 희소관측 레짐 → PINN+좌표망이 최적")
    _bul(s, [
        (0, "레짐 A — 희소관측·미지 시설물 (본 과제)", GRN),
        (1, "학습 이력 없는 건물을 부분 관측만으로 외삽 → PINN이 결정적(+50~70%)"),
        (1, "권장: MLP/Fourier/SIREN + PINN"),
        (0, "레짐 B — 풍부한 파라미터화 코퍼스", GRY),
        (1, "유사 사건 데이터가 많으면 LTSF(DLinear·PatchTST) 데이터-only도 우수(nRMSE 0.13~0.23)"),
        (1, "이 경우 물리잔차의 추가 이득은 작음 → 데이터 양에 따라 선택"),
        (0, "정리: 데이터가 적을수록 PINN, 많을수록 LTSF — 본 과제는 전자", NAVY),
    ], size=15)
    # 8 summary
    s = prs.slides.add_slide(bl)
    _title(s, "요약", "")
    _bul(s, [
        (0, "예측 변수: 화재 온도 T(t)[에너지보존] · 홍수 수심 h(t)[질량보존]"),
        (0, "백본: MLP·Fourier·SIREN(좌표망) + LTSF(DLinear·PatchTST) 검증"),
        (0, "PINN 효과: 희소관측 외삽 안정화 — 화재 +50~70%, 더 빠른 수렴", GRN),
        (0, "화재 최적 모델: MLP + PINN (nRMSE 0.154)", GRN),
        (0, "적용 조건: 데이터 희소·미지 시설물일 때 PINN이 결정적", NAVY),
    ], size=16)
    out = SL / "pinn_forecasting_models.pptx"; prs.save(str(out)); print(f"saved {out}"); return out


if __name__ == "__main__":
    build()
