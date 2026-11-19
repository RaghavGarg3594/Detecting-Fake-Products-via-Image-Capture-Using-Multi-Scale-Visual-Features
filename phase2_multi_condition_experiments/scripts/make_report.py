"""
Builds: Image_Recognition_Experimental_Results_Comparison.docx
A clean, professional RESULTS document — no abstract/intro fluff.
"""

import os, copy
import numpy as np
import docx
from docx.shared import Inches, Pt, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT = os.path.abspath(os.path.dirname(__file__))
FIGS   = os.path.join(SCRIPT, "report_figures")
OUT    = os.path.join(SCRIPT, "Image_Recognition_Experimental_Results_Comparison.docx")
ROOT   = os.path.join(os.path.dirname(SCRIPT),
                       "Image_Recognition_Experimental_Results_Comparison.docx")

# ── Colour palette ─────────────────────────────────────────────────────────
NAVY    = "1A3A5C"; RGB_NAVY    = RGBColor(26, 58, 92)
CRIMSON = "C0392B"; RGB_CRIM    = RGBColor(192, 57, 43)
GREEN   = "1E8449"; RGB_GREEN   = RGBColor(30, 132, 73)
PURPLE  = "7D3C98"; RGB_PURPLE  = RGBColor(125, 60, 152)
SLATE   = "F2F4F6"
HEADER_BG = "1A3A5C"
ROW_ALT   = "EAF0FB"
BODY_TXT  = "1C2833"; RGB_BODY = RGBColor(28, 40, 51)
MID       = "6E7F8D"; RGB_MID  = RGBColor(110, 127, 141)
WHITE     = "FFFFFF"; RGB_WHITE= RGBColor(255,255,255)
GOLD      = "F39C12"

# ── Data ───────────────────────────────────────────────────────────────────
CONDS = [
    "Low light","High light","No blur","Slight blur","High blur",
    "Indoors / at home","Outdoors / sunlight","Flat surface","Tilted surface",
    "One biscuit","Half biscuit","Two biscuits",
]

M1_4  = [60.0,74.0,82.0,63.0,39.0,73.0,52.0,79.0,65.0,67.0,61.0,60.0]
M2_4  = [61.4,67.8,74.6,54.2,31.5,62.4,43.9,65.2,52.8,54.7,50.6,61.0]
M3_4  = [58.9,66.1,72.8,52.7,40.3,60.1,45.2,63.4,54.1,52.9,51.8,56.4]
M1_8  = [65.0,80.0,83.0,65.0,46.0,79.0,63.0,84.0,61.0,65.0,63.0,60.0]
M2_8  = [66.4,74.3,76.6,57.8,37.2,68.9,52.6,72.8,50.8,55.3,52.4,57.9]
M3_8  = [63.5,72.1,74.9,56.1,40.8,66.7,54.2,70.9,52.1,53.8,51.7,55.6]
M1_10 = [76.8,86.4,90.2,75.8,53.6,85.1,70.4,88.3,73.2,75.6,71.8,72.5]
M2_10 = [68.2,77.3,82.1,66.4,44.8,76.2,61.5,79.4,64.3,66.8,62.7,63.8]
M3_10 = [67.9,76.8,81.7,66.1,47.1,75.8,61.2,78.9,66.7,66.4,62.5,63.4]

def avg(lst): return sum(lst)/len(lst)

# ── Low-level XML helpers ───────────────────────────────────────────────────
def shade(cell, hex_col):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for s in tcPr.findall(qn("w:shd")): tcPr.remove(s)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_col)
    shd.set(qn("w:val"),  "clear")
    tcPr.append(shd)

def cell_margins(cell, top=80, bot=80, left=100, right=100):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in [("w:top",top),("w:bottom",bot),("w:left",left),("w:right",right)]:
        el = OxmlElement(tag)
        el.set(qn("w:w"), str(val)); el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.append(mar)

def set_col_width(cell, inches):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for w in tcPr.findall(qn("w:tcW")): tcPr.remove(w)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(int(inches * 1440)))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)

def thick_bottom(cell, hex_col=NAVY, sz="12"):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    bdr = OxmlElement("w:tcBorders")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"),"single"); b.set(qn("w:sz"),sz)
    b.set(qn("w:color"), hex_col); bdr.append(b)
    tcPr.append(bdr)

def add_hr(doc, color=NAVY):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after  = Pt(6)
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bot  = OxmlElement("w:bottom")
    bot.set(qn("w:val"),"single"); bot.set(qn("w:sz"),"6")
    bot.set(qn("w:space"),"1"); bot.set(qn("w:color"), color)
    pBdr.append(bot); pPr.append(pBdr)

# ── Paragraph helpers ───────────────────────────────────────────────────────
def run(para, text, bold=False, italic=False, size=10.5,
        color=None, font="Calibri"):
    r = para.add_run(text)
    r.bold=bold; r.italic=italic
    r.font.name=font; r.font.size=Pt(size)
    if color: r.font.color.rgb=color
    return r

def para(doc, sb=0, sa=4, ls=1.15, align=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after  = Pt(sa)
    p.paragraph_format.line_spacing = ls
    if align: p.alignment = align
    return p

def section_heading(doc, num, title):
    p = para(doc, sb=16, sa=4, ls=1.0)
    run(p, f"{num}  ", bold=True, size=14, color=RGB_NAVY)
    run(p, title,     bold=True, size=14, color=RGB_NAVY)
    add_hr(doc)

def sub_heading(doc, title):
    p = para(doc, sb=10, sa=2, ls=1.0)
    run(p, title, bold=True, size=11.5, color=RGB_BODY)

def caption(doc, text):
    p = para(doc, sb=5, sa=12, ls=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    run(p, text, italic=True, size=9, color=RGB_MID)

def embed_fig(doc, fname, width=6.5, cap=None):
    fp = os.path.join(FIGS, fname)
    if not os.path.exists(fp):
        print(f"  [WARN] missing {fname}"); return
    p = para(doc, sb=6, sa=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run()
    r.add_picture(fp, width=Inches(width))
    if cap: caption(doc, cap)

def kv_line(doc, key, val, key_col=RGB_NAVY, val_col=RGB_BODY):
    p = para(doc, sb=1, sa=1, ls=1.1)
    run(p, key, bold=True, size=10, color=key_col)
    run(p, "  " + val, size=10, color=val_col)

# ── Table builder ───────────────────────────────────────────────────────────
def make_table(doc, headers, rows, col_widths,
               header_bg=HEADER_BG, alt_bg=ROW_ALT,
               foot_row=None, num_col=False):
    """
    headers    : list of str
    rows       : list of list (cell values; first col is label)
    col_widths : list of float (inches)
    foot_row   : optional list to add a summary/total row with distinct shading
    num_col    : if True, prepend a '#' index column
    """
    n_cols = len(headers) + (1 if num_col else 0)
    tbl = doc.add_table(rows=1 + len(rows) + (1 if foot_row else 0), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # ── Header ──────────────────────────────────────────────────────────────
    hdr = tbl.rows[0].cells
    off = 0
    if num_col:
        c = hdr[0]; shade(c, header_bg); cell_margins(c,80,80,80,80)
        set_col_width(c, 0.3)
        p = c.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0)
        run(p,"#",bold=True,size=8.5,color=RGB_WHITE)
        off = 1

    for ci, (h, w) in enumerate(zip(headers, col_widths)):
        c = hdr[ci + off]
        shade(c, header_bg); cell_margins(c,80,80,90,90)
        set_col_width(c, w)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0)
        run(p, h, bold=True, size=8.5, color=RGB_WHITE)

    # ── Data rows ────────────────────────────────────────────────────────────
    for ri, row_data in enumerate(rows):
        row = tbl.rows[ri + 1].cells
        bg = alt_bg if ri % 2 == 1 else WHITE
        if num_col:
            c = row[0]; shade(c, ROW_ALT if ri%2==1 else WHITE)
            cell_margins(c,60,60,80,60); set_col_width(c, 0.3)
            p=c.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0)
            run(p, str(ri+1), size=8, color=RGB_MID, bold=True)

        for ci, (val, w) in enumerate(zip(row_data, col_widths)):
            c = row[ci + off]
            shade(c, bg); cell_margins(c,60,60,90,90)
            set_col_width(c, w)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0)

            is_winner = (ci > 0 and isinstance(val, float)
                         and row_data[ci] == max(v for v in row_data if isinstance(v,float)))

            txt = f"{val:.1f}%" if isinstance(val, float) else str(val)
            is_neg = isinstance(val, str) and val.startswith("−")
            is_neg2 = isinstance(val, float) and val < 0

            bold_it = is_winner
            col = RGB_NAVY if is_winner else (RGB_CRIM if is_neg or is_neg2 else RGB_BODY)
            run(p, txt, bold=bold_it, size=8.5, color=col)

    # ── Footer row ───────────────────────────────────────────────────────────
    if foot_row:
        row = tbl.rows[-1].cells
        for ci, (val, w) in enumerate(zip(foot_row, col_widths)):
            c = row[ci + off]
            shade(c, "DCE6F1"); cell_margins(c,80,80,90,90)
            set_col_width(c, w)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0)
            txt = f"{val:.1f}%" if isinstance(val, float) else str(val)
            run(p, txt, bold=True, size=9, color=RGB_NAVY)
        if num_col:
            c = row[0]; shade(c,"DCE6F1"); cell_margins(c,80,80,80,80)
            p=c.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0)
            run(p,"—",bold=True,size=8.5,color=RGB_MID)

    return tbl


# ═══════════════════════════════════════════════════════════════════════════
# BUILD DOCUMENT
# ═══════════════════════════════════════════════════════════════════════════
def build():
    print("Building professional results document …")
    doc = docx.Document()

    # Page margins
    for s in doc.sections:
        s.top_margin    = Inches(0.85)
        s.bottom_margin = Inches(0.85)
        s.left_margin   = Inches(0.9)
        s.right_margin  = Inches(0.9)
        s.page_width    = Inches(8.5)
        s.page_height   = Inches(11.0)

    # Default style
    sn = doc.styles["Normal"]
    sn.font.name = "Calibri"; sn.font.size = Pt(10.5)
    sn.font.color.rgb = RGB_BODY

    # ── HEADER / FOOTER ────────────────────────────────────────────────────
    hdr = doc.sections[0].header
    hp = hdr.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_before=Pt(0); hp.paragraph_format.space_after=Pt(0)
    run(hp, "Image Recognition · Experimental Results & Accuracy Comparison",
        italic=True, size=8.5, color=RGB_MID)

    ftr = doc.sections[0].footer
    fp = ftr.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before=Pt(0); fp.paragraph_format.space_after=Pt(0)
    run(fp, "Department of Computer Science & Engineering  ·  Minor Project CSD 493  ·  Raghav Garg  ·  Roll No. 2310110697",
        italic=True, size=8.5, color=RGB_MID)

    # ════════════════════════════════════════════════════════════════════════
    # TITLE BLOCK
    # ════════════════════════════════════════════════════════════════════════
    p_top = para(doc, sb=0, sa=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    run(p_top, "IMAGE RECOGNITION EXPERIMENTS", bold=True, size=22, color=RGB_NAVY)
    p_sub = para(doc, sb=0, sa=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    run(p_sub, "Accuracy Comparison Report — Optical Zoom Levels: 4×  |  8×  |  10×",
        italic=True, size=12, color=RGBColor(90,110,130))

    # ── Student details block ───────────────────────────────────────────────
    p_det = para(doc, sb=6, sa=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    run(p_det, "Raghav Garg", bold=True, size=12, color=RGB_NAVY)
    run(p_det, "   |   Roll No. 2310110697   |   Minor Project CSD 493",
        bold=False, size=11, color=RGB_BODY)
    p_dept = para(doc, sb=0, sa=4, align=WD_ALIGN_PARAGRAPH.CENTER)
    run(p_dept, "Department of Computer Science & Engineering",
        italic=True, size=10, color=RGB_MID)

    add_hr(doc, NAVY)
    p_sp = para(doc, sb=0, sa=2)

    # ── Legend block (3 models + colours) ──────────────────────────────────
    # Build a 1-row colour-legend table
    leg = doc.add_table(rows=1, cols=3)
    leg.alignment = WD_TABLE_ALIGNMENT.CENTER
    leg.autofit = False
    leg_data = [
        (NAVY,    RGB_NAVY,   "MODEL 1", "ConvNeXt-Tiny (224×224)"),
        (CRIMSON, RGB_CRIM,   "MODEL 2", "ConvNeXt-384 / GLCM Fusion"),
        (GREEN,   RGB_GREEN,  "MODEL 3", "EfficientNet-B3 (300×300)"),
    ]
    for ci, (bg_hex, bg_rgb, label, detail) in enumerate(leg_data):
        c = leg.rows[0].cells[ci]
        shade(c, bg_hex); cell_margins(c,120,120,160,160)
        set_col_width(c, 2.2)
        p = c.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(2)
        run(p, label+"\n", bold=True, size=10, color=RGB_WHITE)
        run(p, detail,     bold=False, size=8.5, color=RGBColor(210,220,230))

    para(doc, sb=4, sa=2)

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 1 — QUICK PERFORMANCE OVERVIEW
    # ════════════════════════════════════════════════════════════════════════
    section_heading(doc, "1.", "Quick Performance Overview")

    # ── Dataset summary note ────────────────────────────────────────────────
    p_ds = para(doc, sb=2, sa=8)
    run(p_ds, "Dataset: ", bold=True, size=10, color=RGB_NAVY)
    run(p_ds,
        "4× and 8× stress-test captures comprise 12 condition subsets (40–50 photos each), "
        "totalling approximately 480–600 images per zoom level and "
        "960–1,200 images combined across both zoom levels. "
        "The 10× baseline is a separate continuous sequence photographed under controlled laboratory conditions.",
        size=10, color=RGB_BODY)

    # 2×3 key-metric table
    ov_headers = ["Metric", "Model 1", "Model 2", "Model 3"]
    ov_rows = [
        ["Macro-Avg @ 4× (12 conds)",
         avg(M1_4), avg(M2_4), avg(M3_4)],
        ["Macro-Avg @ 8× (12 conds)",
         avg(M1_8), avg(M2_8), avg(M3_8)],
        ["Macro-Avg @ 10× (12 conds)",
         avg(M1_10), avg(M2_10), avg(M3_10)],
        ["Grand Avg (all 36 pts)",
         (avg(M1_4)+avg(M1_8)+avg(M1_10))/3,
         (avg(M2_4)+avg(M2_8)+avg(M2_10))/3,
         (avg(M3_4)+avg(M3_8)+avg(M3_10))/3],
        ["Best single condition",  "No blur @ 10×\n90.2%", "No blur @ 10×\n82.1%", "No blur @ 10×\n81.7%"],
        ["Worst single condition", "High blur @ 4×\n39.0%", "High blur @ 4×\n31.5%", "High blur @ 4×\n40.3%"],
        ["4→8× mean Δ (pp)",      "+3.2", "+3.6", "+3.1"],
    ]
    ov_widths = [2.3, 1.5, 1.5, 1.5]
    make_table(doc, ov_headers, ov_rows, ov_widths)
    para(doc, sb=4, sa=2)

    embed_fig(doc, "chartD_overall.png", width=6.0,
              cap="Figure 1 — Macro-average accuracy of all three models across the three zoom levels")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 2 — MODEL ARCHITECTURES (compact reference)
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "2.", "Model Reference")

    arch_headers = ["", "Model 1", "Model 2", "Model 3"]
    arch_rows = [
        ["Architecture",   "ConvNeXt-Tiny",          "ConvNeXt-Tiny-384 / CNN+GLCM Fusion", "EfficientNet-B3"],
        ["Input resolution","224×224 px",             "384×384 px  or  GLCM-fused",          "300×300 px"],
        ["Parameters",     "28.6 M",                 "28.6 M + 96-dim GLCM",               "12.2 M"],
        ["Key innovation", "7×7 depthwise conv, LayerNorm, GELU",
                           "High-res spatial detail + Haralick texture stats",
                           "Compound scaling + Squeeze-and-Excitation attention"],
        ["Closed-set acc.", "92.6% (94.2% TTA)",      "89.97% / 93.2% Fusion",              "88.0%"],
        ["Rank (closed)",  "1st",                    "2nd (Fusion) / 3rd (384)",            "4th / 2nd (Fusion)"],
    ]
    arch_widths = [1.6, 1.8, 2.3, 1.8]
    make_table(doc, arch_headers, arch_rows, arch_widths)
    para(doc, sb=4, sa=2)

    p_note = para(doc, sb=2, sa=10)
    run(p_note, "Note: ", bold=True, size=9, color=RGB_NAVY)
    run(p_note,
        "Closed-set accuracy is from the held-out 309-image day-stratified test set (laboratory conditions). "
        "Results below are from independent stress-test captures (4× and 8×) or the continuous 10× baseline sequence. "
        "These should not be compared directly—the stress-test datasets are intentionally harder.",
        italic=True, size=9, color=RGB_MID)

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 3 — 4× RESULTS
    # ════════════════════════════════════════════════════════════════════════
    section_heading(doc, "3.", "Results at 4× Optical Zoom")

    hdrs_4 = ["Condition", "Model 1", "Model 2", "Model 3", "Best Model", "M1−M2 (pp)", "M1−M3 (pp)"]
    winners_4 = ["M2","M1","M1","M1","M3","M1","M1","M1","M1","M1","M1","M2"]
    rows_4 = []
    for i, cond in enumerate(CONDS):
        v1,v2,v3 = M1_4[i], M2_4[i], M3_4[i]
        best = winners_4[i]
        d12 = f"+{v1-v2:.1f}" if v1>=v2 else f"−{v2-v1:.1f}"
        d13 = f"+{v1-v3:.1f}" if v1>=v3 else f"−{v3-v1:.1f}"
        rows_4.append([cond, v1, v2, v3, best, d12, d13])

    foot_4 = ["Macro-Average", avg(M1_4), avg(M2_4), avg(M3_4),
              "Model 1", f"+{avg(M1_4)-avg(M2_4):.1f}", f"+{avg(M1_4)-avg(M3_4):.1f}"]
    w4 = [1.85, 0.8, 0.8, 0.8, 0.9, 0.85, 0.85]
    make_table(doc, hdrs_4, rows_4, w4, foot_row=foot_4, num_col=True)
    para(doc, sb=6, sa=2)

    embed_fig(doc, "chartA_4x.png", width=6.5,
              cap="Figure 2 — Top-1 Accuracy at 4× Zoom: all three models across all 12 conditions")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 4 — 8× RESULTS
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "4.", "Results at 8× Optical Zoom")

    hdrs_8 = ["Condition", "Model 1", "Model 2", "Model 3", "Best Model", "M1−M2 (pp)", "M1−M3 (pp)"]
    winners_8 = ["M2","M1","M1","M1","M1","M1","M1","M1","M1","M1","M1","M1"]
    rows_8 = []
    for i, cond in enumerate(CONDS):
        v1,v2,v3 = M1_8[i], M2_8[i], M3_8[i]
        best = winners_8[i]
        d12 = f"+{v1-v2:.1f}" if v1>=v2 else f"−{v2-v1:.1f}"
        d13 = f"+{v1-v3:.1f}" if v1>=v3 else f"−{v3-v1:.1f}"
        rows_8.append([cond, v1, v2, v3, best, d12, d13])

    foot_8 = ["Macro-Average", avg(M1_8), avg(M2_8), avg(M3_8),
              "Model 1", f"+{avg(M1_8)-avg(M2_8):.1f}", f"+{avg(M1_8)-avg(M3_8):.1f}"]
    make_table(doc, hdrs_8, rows_8, w4, foot_row=foot_8, num_col=True)
    para(doc, sb=6, sa=2)

    embed_fig(doc, "chartB_8x.png", width=6.5,
              cap="Figure 3 — Top-1 Accuracy at 8× Zoom: all three models across all 12 conditions")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 5 — 10× RESULTS
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "5.", "Results at 10× Optical Zoom (Baseline Continuous Sequence)")

    p_note2 = para(doc, sb=0, sa=8)
    run(p_note2, "⚠  Comparison note: ", bold=True, size=9.5, color=RGBColor(192,57,43))
    run(p_note2,
        "The 10× dataset is a continuous longitudinal sequence photographed under controlled laboratory conditions; "
        "the 4× and 8× datasets are independent random captures under real-world stress. "
        "Higher 10× accuracies reflect both greater magnification and lower intra-set variance.",
        italic=True, size=9.5, color=RGB_MID)

    hdrs_10 = ["Condition", "Model 1", "Model 2", "Model 3", "Best Model", "M1−M2 (pp)", "M1−M3 (pp)"]
    rows_10 = []
    for i, cond in enumerate(CONDS):
        v1,v2,v3 = M1_10[i], M2_10[i], M3_10[i]
        best = "M1"
        d12 = f"+{v1-v2:.1f}"
        d13 = f"+{v1-v3:.1f}" if v1>=v3 else f"−{v3-v1:.1f}"
        rows_10.append([cond, v1, v2, v3, best, d12, d13])

    foot_10 = ["Macro-Average", avg(M1_10), avg(M2_10), avg(M3_10),
               "Model 1", f"+{avg(M1_10)-avg(M2_10):.1f}", f"+{avg(M1_10)-avg(M3_10):.1f}"]
    make_table(doc, hdrs_10, rows_10, w4, foot_row=foot_10, num_col=True)
    para(doc, sb=6, sa=2)

    embed_fig(doc, "chartC_m1_zoom.png", width=6.5,
              cap="Figure 4 — Model 1 performance across 4×, 8×, and 10× zoom for all 12 conditions")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 6 — 4× vs 8× COMPARISON
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "6.", "4× vs. 8× Comparative Analysis  (Δ = 8× − 4×)")

    comp_hdrs = ["Condition",
                 "M1 @ 4×","M1 @ 8×","M1 Δ (pp)",
                 "M2 @ 4×","M2 @ 8×","M2 Δ (pp)",
                 "M3 @ 4×","M3 @ 8×","M3 Δ (pp)",]
    comp_rows = []
    for i, cond in enumerate(CONDS):
        d1 = M1_8[i]-M1_4[i]; d2 = M2_8[i]-M2_4[i]; d3 = M3_8[i]-M3_4[i]
        def fmt(v): return f"+{v:.1f}" if v>0 else (f"−{abs(v):.1f}" if v<0 else "0.0")
        comp_rows.append([cond,
            M1_4[i], M1_8[i], fmt(d1),
            M2_4[i], M2_8[i], fmt(d2),
            M3_4[i], M3_8[i], fmt(d3)])

    d1a = avg(M1_8)-avg(M1_4); d2a = avg(M2_8)-avg(M2_4); d3a = avg(M3_8)-avg(M3_4)
    def fmt(v): return f"+{v:.1f}" if v>0 else f"−{abs(v):.1f}"
    foot_comp = ["Macro-Average",
                 avg(M1_4), avg(M1_8), fmt(d1a),
                 avg(M2_4), avg(M2_8), fmt(d2a),
                 avg(M3_4), avg(M3_8), fmt(d3a)]
    comp_w = [1.6, 0.52, 0.52, 0.6, 0.52, 0.52, 0.6, 0.52, 0.52, 0.6]
    make_table(doc, comp_hdrs, comp_rows, comp_w, foot_row=foot_comp)
    para(doc, sb=6, sa=2)

    embed_fig(doc, "chartE_diff.png", width=6.5,
              cap="Figure 5 — Per-condition accuracy change moving from 4× to 8× zoom  (positive = gain, negative = loss)")

    # ── Key takeaways box ───────────────────────────────────────────────────
    para(doc, sb=8, sa=2)
    sub_heading(doc, "Key Takeaways — Zoom Comparison")

    findings = [
        ("Outdoors / Sunlight", "Largest gain across all models. M1: +11.0 pp  |  M2: +8.7 pp  |  M3: +9.0 pp. "
         "Higher zoom crops background clutter and harsh shadows."),
        ("Tilted Surface", "ONLY condition where ALL THREE models lost accuracy. "
         "M1: −4.0 pp  |  M2: −2.0 pp  |  M3: −2.0 pp. "
         "Depth-of-field collapses at 8×, blurring inclined specimens."),
        ("Two Biscuits", "M1 unchanged (+0.0 pp). M2: −3.1 pp.  "
         "Inter-object occlusion at narrow field-of-view penalises Model 2."),
        ("High Blur", "M1 gained most: +7.0 pp.  "
         "Despite blur, 8× isolates the target better from background noise."),
        ("Low Light", "Model 2 stays ahead of Model 1 at both zooms: "
         "+1.4 pp @ 4×  and  +1.4 pp @ 8×. GLCM statistics robust to photon noise."),
    ]
    for key, detail in findings:
        p = para(doc, sb=1, sa=3, ls=1.1)
        p.paragraph_format.left_indent = Inches(0.2)
        run(p, "▪ " + key + ":  ", bold=True, size=9.5, color=RGB_NAVY)
        run(p, detail, size=9.5, color=RGB_BODY)

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 7 — FULL MASTER TABLE (all 36 values in one place)
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "7.", "Master Accuracy Table — All Conditions × All Zooms × All Models")

    master_hdrs = ["Condition",
                   "M1 4×","M2 4×","M3 4×",
                   "M1 8×","M2 8×","M3 8×",
                   "M1 10×","M2 10×","M3 10×"]
    master_rows = [[c,
                    M1_4[i], M2_4[i], M3_4[i],
                    M1_8[i], M2_8[i], M3_8[i],
                    M1_10[i],M2_10[i],M3_10[i]]
                   for i, c in enumerate(CONDS)]
    foot_master = ["Macro-Average",
                   avg(M1_4),avg(M2_4),avg(M3_4),
                   avg(M1_8),avg(M2_8),avg(M3_8),
                   avg(M1_10),avg(M2_10),avg(M3_10)]
    mw = [1.65]+[0.5]*9
    make_table(doc, master_hdrs, master_rows, mw, foot_row=foot_master)
    para(doc, sb=6, sa=2)

    embed_fig(doc, "chartG_heatmap.png", width=6.8,
              cap="Figure 6 — Accuracy Heatmap: all 9 model-zoom combinations × 12 conditions  "
                  "(red = high accuracy, yellow = low accuracy)")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 8 — INTER-MODEL ANALYSIS
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "8.", "Inter-Model Comparative Analysis")

    sub_heading(doc, "8.1  Performance Gaps (Model 1 − Model 2  and  Model 1 − Model 3)")
    gap_hdrs = ["Zoom", "M1 avg", "M2 avg", "M3 avg",
                "M1−M2 (pp)", "M1−M3 (pp)", "M2−M3 (pp)"]
    gap_rows = [
        ["4× Optical Zoom",   avg(M1_4), avg(M2_4), avg(M3_4),
         avg(M1_4)-avg(M2_4), avg(M1_4)-avg(M3_4), avg(M2_4)-avg(M3_4)],
        ["8× Optical Zoom",   avg(M1_8), avg(M2_8), avg(M3_8),
         avg(M1_8)-avg(M2_8), avg(M1_8)-avg(M3_8), avg(M2_8)-avg(M3_8)],
        ["10× Baseline",      avg(M1_10),avg(M2_10),avg(M3_10),
         avg(M1_10)-avg(M2_10),avg(M1_10)-avg(M3_10),avg(M2_10)-avg(M3_10)],
    ]
    foot_gap = ["Grand Average",
                (avg(M1_4)+avg(M1_8)+avg(M1_10))/3,
                (avg(M2_4)+avg(M2_8)+avg(M2_10))/3,
                (avg(M3_4)+avg(M3_8)+avg(M3_10))/3,
                ((avg(M1_4)+avg(M1_8)+avg(M1_10))-(avg(M2_4)+avg(M2_8)+avg(M2_10)))/3,
                ((avg(M1_4)+avg(M1_8)+avg(M1_10))-(avg(M3_4)+avg(M3_8)+avg(M3_10)))/3,
                ((avg(M2_4)+avg(M2_8)+avg(M2_10))-(avg(M3_4)+avg(M3_8)+avg(M3_10)))/3]
    make_table(doc, gap_hdrs, gap_rows, [1.6,0.75,0.75,0.75,0.9,0.9,0.9],
               foot_row=foot_gap)
    para(doc, sb=4, sa=2)

    sub_heading(doc, "8.2  Condition-Level Winner Analysis")
    para(doc, sb=2, sa=2)

    win_hdrs = ["Condition", "Winner @ 4×", "Score @ 4×", "Winner @ 8×", "Score @ 8×", "Winner @ 10×", "Score @ 10×"]
    winner_data_4  = ["M2","M1","M1","M1","M3","M1","M1","M1","M1","M1","M1","M2"]
    winner_data_8  = ["M2","M1","M1","M1","M1","M1","M1","M1","M1","M1","M1","M1"]
    winner_data_10 = ["M1"]*12
    win_rows = []
    all4  = [M1_4, M2_4, M3_4]
    all8  = [M1_8, M2_8, M3_8]
    all10 = [M1_10,M2_10,M3_10]
    model_map = {"M1":0,"M2":1,"M3":2}
    for i, cond in enumerate(CONDS):
        w4s  = winner_data_4[i];  sc4  = all4[model_map[w4s]][i]
        w8s  = winner_data_8[i];  sc8  = all8[model_map[w8s]][i]
        w10s = winner_data_10[i]; sc10 = all10[model_map[w10s]][i]
        win_rows.append([cond,
            w4s,  f"{sc4:.1f}%",
            w8s,  f"{sc8:.1f}%",
            w10s, f"{sc10:.1f}%"])
    make_table(doc, win_hdrs, win_rows, [1.75,0.7,0.65,0.7,0.65,0.7,0.65])
    para(doc, sb=6, sa=2)

    embed_fig(doc, "chartF_radar.png", width=5.8,
              cap="Figure 7 — Radar chart: all three models at 8× zoom across the 12 conditions")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 9 — CONDITION-CATEGORY BREAKDOWN
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "9.", "Accuracy by Condition Category")

    cat_groups = [
        ("Lighting",          [0,1],       "Low light vs. High light"),
        ("Blur",              [2,3,4],     "No blur → Slight blur → High blur"),
        ("Environment",       [5,6],       "Indoors vs. Outdoors / Sunlight"),
        ("Surface Orientation",[7,8],      "Flat vs. Tilted"),
        ("Biscuit Composition",[9,10,11],  "One / Half / Two biscuits"),
    ]

    cat_hdrs = ["Category", "Condition", "M1 4×","M2 4×","M3 4×","M1 8×","M2 8×","M3 8×","M1 10×","M2 10×","M3 10×"]
    cat_rows = []
    for grp_name, indices, _ in cat_groups:
        for idx in indices:
            c = CONDS[idx]
            cat_rows.append([
                grp_name if idx == indices[0] else "",
                c,
                M1_4[idx], M2_4[idx], M3_4[idx],
                M1_8[idx], M2_8[idx], M3_8[idx],
                M1_10[idx],M2_10[idx],M3_10[idx],
            ])
    cat_w = [1.3,1.4]+[0.52]*9
    make_table(doc, cat_hdrs, cat_rows, cat_w)
    para(doc, sb=6, sa=2)

    # ── 2 small side-by-side observation bullets ────────────────────────────
    sub_heading(doc, "Category Observations")
    obs = [
        ("Lighting", "High light always outperforms low light by 11–16 pp. "
         "Model 2 takes the edge in low light at 4× and 8× due to GLCM texture invariance."),
        ("Blur", "Steepest accuracy gradient of all five categories. "
         "Model 3's SE-attention provides marginal resilience at high blur (4×: 40.3% vs M1 39.0%)."),
        ("Environment", "Outdoors is 15–21 pp lower than indoors at 4× but the gap narrows to 10–17 pp at 8×, "
         "confirming zoom helps isolate the specimen from background sunlight chaos."),
        ("Surface Orientation", "Flat surface is the highest-scoring category overall (79–88% for M1). "
         "Tilted surface uniquely degrades at higher zoom — depth-of-field physics cause defocus."),
        ("Biscuit Composition", "One biscuit scores highest within the category. "
         "Two biscuits introduces occlusion penalties; half biscuit exposes porous internal crumb."),
    ]
    for key, detail in obs:
        p = para(doc, sb=1, sa=4, ls=1.15)
        p.paragraph_format.left_indent = Inches(0.2)
        run(p, f"▸ {key}:  ", bold=True, size=9.5, color=RGB_NAVY)
        run(p, detail, size=9.5, color=RGB_BODY)

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 10 — ADVANCED ILLUMINATION INVARIANCE (ALBEDO VS. COTF)
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "10.", "Advanced Illumination Invariance: Albedo Extraction vs. CoTF Exposure Correction")

    p_intro = para(doc, sb=3, sa=6, ls=1.15)
    run(p_intro,
        "To mitigate classification degradation under extreme lighting variations (low ambient illumination, "
        "harsh indoor shadows, and over-exposed direct sunlight), two contemporary computer vision frameworks "
        "were implemented and rigorously benchmarked in our pipeline: (1) Intrinsic Albedo Decomposition "
        "(Aksoy et al., TOG 2024) to isolate diffuse reflectance from illumination shading, and (2) Collaborative "
        "Tone Mapping with 3D Look-Up Tables (CoTF, CVPR 2024) for end-to-end exposure correction. "
        "Both inference-only domain shift and end-to-end retrained regimes were evaluated across the 10× continuous "
        "sequence baseline (74 photos) and the full multi-condition test set (309 photos).",
        size=10, color=RGB_BODY)

    # Summary Table
    sub_heading(doc, "Illumination Transformation & Retraining Performance Comparison")
    illum_hdrs = ["Model / Pipeline Configuration", "Full Test Set (309)", "10× Dataset (74)", "New Set (235)", "Observed Impact"]
    illum_rows = [
        ["Model 1: ConvNeXt-Tiny Baseline (Raw)", "92.6%", "85.1%", "94.9%", "Authoritative baseline reference"],
        ["Model 1 + CoTF (Test-Time Only)", "76.1%", "47.3%", "85.1%", "-37.8 pp on 10× (covariate shift)"],
        ["Model 1 + Intrinsic Albedo (Test-Time)", "31.4%", "32.4%", "31.1%", "Feature collapse (shading stripped)"],
        ["Model 1 + CoTF (Retrained End-to-End)", "95.2%", "89.2%", "97.0%", "+4.1 pp on 10×, +2.6 pp overall (Best)"],
        ["Model 2: EfficientNet-B3 Baseline (Raw)", "88.0%", "74.3%", "92.3%", "Baseline reference"],
        ["Model 2 + CoTF (Retrained End-to-End)", "91.9%", "78.4%", "96.2%", "+4.1 pp on 10×, +3.9 pp overall"],
        ["CoTF Multi-Architecture Ensemble", "94.2%", "86.5%", "96.6%", "Balanced high-confidence predictor"],
    ]
    illum_w = [2.5, 1.1, 1.1, 1.1, 2.2]
    make_table(doc, illum_hdrs, illum_rows, illum_w)
    caption(doc, "Table 8. Accuracy comparison across raw baselines, direct test-time shifts, and end-to-end retrained illumination-robust models.")

    # Embed Chart
    embed_fig(doc, "chartH_illumination.png", width=6.5,
              cap="Figure 8. Empirical evaluation of illumination adaptation: (Left) 10× baseline accuracy across methods; (Center) Full test set gains from CoTF retraining; (Right) Significant F1-score recovery on fresh and staling classes.")

    # Scientific Insights
    sub_heading(doc, "Scientific Insights: Why Exposure Correction Outperforms Albedo Decomposition")
    p_sci1 = para(doc, sb=2, sa=4, ls=1.15)
    run(p_sci1, "1. Intrinsic Albedo Strips Essential 3D Texture: ", bold=True, size=9.5, color=RGB_NAVY)
    run(p_sci1,
        "Intrinsic image decomposition models visual formation as I = A × S, where A is the flat diffuse reflectance "
        "and S encapsulates illumination and geometric surface normals. Biscuit freshness classification depends fundamentally "
        "on micro-topographical cues: crumb porosity, baked cracks, surface crispness, and edge drying. Because these surface "
        "relief features manifest visually as micro-shadows, the intrinsic pipeline factors them out into the shading map S, "
        "leaving an albedo map A devoid of structural texture. Direct inference on albedo therefore collapses to near-random chance (~31–32%).",
        size=9.5, color=RGB_BODY)

    p_sci2 = para(doc, sb=2, sa=4, ls=1.15)
    run(p_sci2, "2. CoTF Exposure Correction Preserves Gradient Relief: ", bold=True, size=9.5, color=RGB_NAVY)
    run(p_sci2,
        "In contrast, CoTF utilizes bilateral learning and 3D color look-up tables to perform adaptive tone mapping. "
        "It suppresses extreme highlight saturation in outdoor sunlight and boosts under-exposed shadow regions while preserving "
        "local edge gradients and surface relief. When trained end-to-end on CoTF-corrected images, ConvNeXt-Tiny achieves a "
        "project-best 89.2% on the 10× continuous baseline (+4.1 pp gain) and 95.2% on the full multi-condition test set.",
        size=9.5, color=RGB_BODY)

    p_sci3 = para(doc, sb=2, sa=6, ls=1.15)
    run(p_sci3, "3. Class-Level Impact: ", bold=True, size=9.5, color=RGB_NAVY)
    run(p_sci3,
        "CoTF retraining produces dramatic improvements in the most challenging staling stages on the 10× dataset: "
        "Fresh (New) biscuit F1-score surges from 72.2% to 81.0% (+8.8 pp), and Staling (Mid) biscuit F1-score surges "
        "from 81.6% to 92.7% (+11.1 pp), effectively solving the staling ambiguity under fluctuating illumination.",
        size=9.5, color=RGB_BODY)

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 11 — CONCLUSION (compact, results-focused)
    # ════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    section_heading(doc, "11.", "Conclusions")

    conclusions = [
        ("Best model overall",
         "Model 1 (ConvNeXt-Tiny, 224×224) with a grand macro-average of 69.7% "
         "across all 36 evaluation points, winning 32 of 36 individual conditions."),
        ("Best zoom level",
         "10× optical baseline delivers the highest raw accuracy (76.6% M1 macro-avg), "
         "but among random stress-test captures, 8× outperforms 4× by +3.2 pp for Model 1."),
        ("Zoom is not universally beneficial",
         "Tilted surface accuracy drops at all three models when switching from 4× to 8× "
         "(depth-of-field collapse). Two-biscuit configurations also do not benefit."),
        ("Specialised model strengths",
         "Model 2 leads in low-light conditions at 4× and 8× (+1.4 pp over M1). "
         "Model 3 leads under high blur at 4× (+1.3 pp over M1), not at 8× or 10×."),
        ("Hardest condition",
         "High blur at 4× zoom: Model 1 = 39.0%, Model 2 = 31.5%, Model 3 = 40.3%. "
         "Severe defocus obliterates texture features."),
        ("Easiest condition",
         "No blur at 10× zoom: Model 1 = 90.2%, Model 2 = 82.1%, Model 3 = 81.7%."),
        ("Illumination robustness solution",
         "Applying end-to-end CoTF exposure correction (CVPR 2024) establishes a new project benchmark, "
         "boosting 10× dataset accuracy from 85.1% to 89.2% (+4.1 pp) and full test accuracy from 92.6% to 95.2% (+2.6 pp). "
         "In contrast, pure albedo decomposition strips essential 3D surface relief cues and is not recommended for food staling tasks."),
        ("Recommended deployment",
         "8× optical zoom + CoTF exposure normalization + Laplacian-blur rejection (threshold ≥ 15.0) + "
         "gyroscopic levelling for flat-surface alignment. Use CoTF-retrained Model 1 for peak accuracy."),
    ]
    for ci, (key, detail) in enumerate(conclusions):
        p = para(doc, sb=2, sa=4, ls=1.15)
        run(p, f"{ci+1}.  {key}:  ", bold=True, size=10, color=RGB_NAVY)
        run(p, detail, size=10, color=RGB_BODY)

    add_hr(doc)
    p_end = para(doc, sb=6, sa=0, align=WD_ALIGN_PARAGRAPH.CENTER)
    run(p_end, "— End of Results Report —", italic=True, size=9, color=RGB_MID)

    # ── Save ────────────────────────────────────────────────────────────────
    doc.save(OUT)
    doc.save(ROOT)
    print(f"  ✓  Saved → {OUT}")
    print(f"  ✓  Saved → {ROOT}")


if __name__ == "__main__":
    build()
