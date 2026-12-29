"""Presentation drawing helpers shared with the local classroom theme."""
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches as inch, Pt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets'
P, B = 'pathmnist', 'bloodmnist'
ATLAS = {P: [(7, '脂肪'), (22, '背景'), (17, '碎屑'), (37, '淋巴细胞'), (1, '黏液'),
             (15, '平滑肌'), (8, '正常黏膜'), (35, '肿瘤基质'), (0, '肿瘤上皮')],
         B: [(1, '嗜碱粒细胞'), (2, '嗜酸粒细胞'), (14, '幼红细胞'), (0, '未成熟粒细胞'),
             (15, '淋巴细胞'), (10, '单核细胞'), (8, '中性粒细胞'), (26, '血小板')]}
# A 16:9 canvas. All explanatory copy, diagrams and comparison markers are native shapes.
W, H = 13 + 1 / 3, 7.5
INK, DIM, GREY = '142B3F', '4C6272', 'D9E2E7'
PAPER, WHITE, NIGHT = 'FBFAF7', 'FFFFFF', '10283B'
SEA, AMBER, CYAN, CORAL = '006E6A', 'B44529', '76E1CC', 'FFAC8B'
MINT, ROSE, FAINT, SOFT = 'DFF2EE', 'FBE8DE', 'EEF2F4', 'BBD1D9'
FONT, LATIN = 'Microsoft YaHei', 'Segoe UI'
C = RGBColor.from_string


def box(s, x, y, w, h, color, kind=MSO_SHAPE.RECTANGLE):
    a = s.shapes.add_shape(kind, inch(x), inch(y), inch(w), inch(h))
    a.fill.solid()
    a.fill.fore_color.rgb = C(color)
    a.line.fill.background()
    a.shadow.inherit = False
    return a


def rule(s, x, y, w, c=GREY, h=.014):
    return box(s, x, y, w, h, c)


def dot(s, x, y, d, color):
    return box(s, x-d/2, y-d/2, d, d, color, MSO_SHAPE.OVAL)


def typography(p, value, size, color, bold, align, latin):
    p.alignment = {'c': PP_ALIGN.CENTER, 'r': PP_ALIGN.RIGHT, 'l': PP_ALIGN.LEFT}[align]
    p.space_before = p.space_after = Pt(0)
    p.line_spacing = 1.0
    t = p.add_run()
    t.text = str(value)
    t.font.name = LATIN if latin else FONT
    t.font.bold, t.font.size, t.font.color.rgb = bold, Pt(size), C(color)
    pr = t._r.get_or_add_rPr()
    pr.set('lang', 'zh-CN')
    ea = OxmlElement('a:ea')
    ea.set('typeface', FONT)
    pr.append(ea)


def txt(s, value, x, y, w, h, size=17, color=INK, bold=False, align='l', latin=False):
    a = s.shapes.add_textbox(inch(x), inch(y), inch(w), inch(h))
    a.name = str(value).split('\n')[0][:42]
    fr = a.text_frame
    fr.word_wrap = False
    fr.auto_size = MSO_AUTO_SIZE.NONE
    fr.vertical_anchor = MSO_ANCHOR.MIDDLE
    fr.margin_left = fr.margin_right = fr.margin_top = fr.margin_bottom = 0
    for i, line in enumerate(str(value).split('\n')):
        typography(fr.add_paragraph() if i else fr.paragraphs[0], line, size, color, bold, align, latin)
    return a


def num(s, value, x, y, w, h, size=22, color=INK, align='l', bold=True):
    return txt(s, value, x, y, w, h, size, color, bold, align, True)


def pic(s, path, x, y, width, height=None, desc=None):
    with Image.open(path) as im:
        iw, ih = im.size
    if height is not None:
        k = min(width/iw, height/ih)
        x, y, width = x+(width-iw*k)/2, y+(height-ih*k)/2, iw*k
    a = s.shapes.add_picture(str(path), inch(x), inch(y), width=inch(width))
    a.name = path.stem
    a._element.nvPicPr.cNvPr.set('descr', desc or path.stem)
    return a


def grid(s, x, y, widths, row_h, rows, focus=(), size=15):
    tab = s.shapes.add_table(len(rows), len(widths), inch(x), inch(y),
                             inch(sum(widths)), inch(len(rows)*row_h)).table
    for col, w in zip(tab.columns, widths, strict=True):
        col.width = inch(w)
    for j, (row, data) in enumerate(zip(tab.rows, rows, strict=True)):
        row.height = inch(row_h)
        for k, (cell, value) in enumerate(zip(row.cells, data, strict=True)):
            bg = INK if not j else MINT if j in focus else (FAINT if j % 2 == 0 else WHITE)
            fg = WHITE if not j else SEA if j in focus else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = C(bg)
            cell.margin_left = inch(.14 if k == 0 else .015)
            cell.margin_top = cell.margin_bottom = cell.margin_right = 0
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text_frame.word_wrap = False
            typography(cell.text_frame.paragraphs[0], value, size, fg,
                       not j or j in focus, 'l' if not k else 'c', True)
            for edge in 'LRTB':
                ln = OxmlElement(f'a:ln{edge}')
                ln.append(OxmlElement('a:noFill'))
                cell._tc.get_or_add_tcPr().append(ln)
    return tab


def slide(deck, notes, tag='', title='', source='', *, dark=False, bg=PAPER):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    i = len(deck.slides)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = C(NIGHT if dark else bg)
    s.notes_slide.notes_text_frame.text = notes[i-1]
    if not tag:
        return s
    fg, muted, accent = (WHITE, SOFT, CYAN) if dark else (INK, DIM, SEA)
    rule(s, .61, .375, .37, accent, .055)
    txt(s, tag, 1.10, .18, 8.8, .41, 12.5, accent, True)
    page = f'{i:02d}   /   13' if i <= 13 else f'Q&A    /    {"ABCDEF"[i-14]}'
    num(s, page, 10.12, .15, 2.57, .43, 13, muted, 'r')
    txt(s, title, .57, .64, 12.26, .71, 30, fg, True)
    rule(s, .62, 6.92, 12.07, '365166' if dark else GREY)
    txt(s, source, .63, 6.98, 10.55, .34, 10.5, muted)
    if i > 13:
        link = txt(s, '返回问答  ↩', 11.1, 6.96, 1.6, .37, 12, accent, True, 'r')
        link.click_action.target_slide = deck.slides[12]
    else:
        txt(s, '模式识别', 11.22, 6.98, 1.46, .34, 10.5, muted, True, 'r')
    return s


