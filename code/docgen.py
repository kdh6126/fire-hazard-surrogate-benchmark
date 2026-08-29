# -*- coding: utf-8 -*-
"""ETRI 근거문서 공용 docx 헬퍼 — 일관 스타일(맑은 고딕, 표지·제목·표)."""
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

NAVY = RGBColor(0x1F, 0x38, 0x64)
ACC = RGBColor(0xC0, 0x39, 0x21)
GREY = RGBColor(0x55, 0x55, 0x55)
FONT = "맑은 고딕"


def _kfont(run, name=FONT):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts'); rpr.append(rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        rf.set(qn(a), name)


def new_doc():
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = FONT; st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = Inches(0.9)
        sec.left_margin = sec.right_margin = Inches(0.9)
    return doc


def cover(doc, docno, title, subtitle=""):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(f"문서 {docno}"); _kfont(r); r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = ACC
    p = doc.add_paragraph(); r = p.add_run(title); _kfont(r); r.font.size = Pt(20); r.font.bold = True; r.font.color.rgb = NAVY
    if subtitle:
        p = doc.add_paragraph(); r = p.add_run(subtitle); _kfont(r); r.font.size = Pt(11.5); r.font.color.rgb = GREY
    p = doc.add_paragraph(); r = p.add_run("ETRI · 복합재난 피해 예측 · 2026-08 · v0.1 (평가 근거문서)")
    _kfont(r); r.font.size = Pt(9.5); r.font.color.rgb = GREY
    _hr(doc)


def _hr(doc):
    p = doc.add_paragraph(); pPr = p._p.get_or_add_pPr()
    b = OxmlElement('w:pBdr'); bot = OxmlElement('w:bottom')
    bot.set(qn('w:val'), 'single'); bot.set(qn('w:sz'), '12'); bot.set(qn('w:space'), '1')
    bot.set(qn('w:color'), '1F3864'); b.append(bot); pPr.append(b)


def h1(doc, text):
    p = doc.add_paragraph(); p.space_before = Pt(10)
    r = p.add_run(text); _kfont(r); r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = NAVY
    return p


def h2(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text); _kfont(r); r.font.size = Pt(11.5); r.font.bold = True; r.font.color.rgb = ACC
    return p


def para(doc, text, size=10.5):
    p = doc.add_paragraph(); r = p.add_run(text); _kfont(r); r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(4); return p


def bullet(doc, text, level=0, size=10.5):
    p = doc.add_paragraph(style='List Bullet' if level == 0 else 'List Bullet 2')
    r = p.add_run(text); _kfont(r); r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(2); return p


def table(doc, rows, widths=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Light Grid Accent 1'
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ""
            p = c.paragraphs[0]; r = p.add_run(str(val)); _kfont(r)
            r.font.size = Pt(9 if i else 9.5); r.font.bold = (i == 0)
            if i == 0: r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    if widths:
        for j, w in enumerate(widths):
            for i in range(len(rows)):
                t.cell(i, j).width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def img(doc, path, width=6.0):
    import os
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))


def save(doc, path):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(path); print("saved:", path)
