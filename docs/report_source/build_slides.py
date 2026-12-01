"""Build the final presentation and its speaker-notes document.

  python docs/report_source/build_slides.py
Writes docs/presentation/FakeProductDetection_Sumit_Panel3.pptx and ..._SpeakerNotes.docx. Figures come from
docs/figures, numbers from results/report_numbers (same values as the report).
"""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path

from lxml import etree
from PIL import Image, ImageOps
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE.parent / "figures"
NUM = ROOT / "results" / "report_numbers"
OUT = HERE.parent / "presentation"
NAME = "FakeProductDetection_Sumit_Panel3"
TITLE = "Detecting Fake Products via Image Capture Using Multi-Scale Visual Features"
DATE = "28/11/2026"
R, S = "Raghav Garg", "Shashwat Rajan"

NAVY, BLUE, ORANGE = RGBColor(0x1B, 0x2A, 0x41), RGBColor(0x2A, 0x78, 0xD6), RGBColor(0xEB, 0x68, 0x34)
GREY, INK, LIGHT, LINE = RGBColor(0x5A, 0x64, 0x72), RGBColor(0x22, 0x2B, 0x38), RGBColor(0xF1, 0xF4, 0xF9), RGBColor(0xD5, 0xDC, 0xE6)
GREEN, RED, WHITE = RGBColor(0x1A, 0x9A, 0x6C), RGBColor(0xC0, 0x39, 0x2B), RGBColor(0xFF, 0xFF, 0xFF)
GREEN_T, RED_T = RGBColor(0xE3, 0xF4, 0xEC), RGBColor(0xFB, 0xE6, 0xE3)

pc = json.load(open(NUM / "final_per_class.json"))
a10 = json.load(open(NUM / "adidas_10x.json"))
ext = json.load(open(NUM / "ext.json"))
MET = ext["metrics"]


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


A = {z: (pct(pc["adidas"][z]["real"]["acc"]), pct(pc["adidas"][z]["fake"]["acc"])) for z in ("2x", "5x")}
A["10x"] = (pct(a10["accuracy"]["real"], 2), pct(a10["accuracy"]["fake"], 2))
J = {z: (pct(pc["jockey"][z]["real"]["acc"]), pct(pc["jockey"][z]["fake"]["acc"])) for z in ("3x", "6x", "10x")}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
NOTES: list[tuple[str, str, int, str]] = []  # (title, presenter, seconds, text)


# ============================================================================ helpers
def rect(sl, x, y, w, h, fill=None, line=None, lw=1.0, shape=MSO_SHAPE.RECTANGLE):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(lw)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    return s


def text(sl, x, y, w, h, paras, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullet=False, space=6, font="Calibri"):
    """paras: str or list of str; '**x**' marks bold; a leading '• ' makes a bullet line."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(paras, str):
        paras = [paras]
    for i, ptxt in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        is_b = bullet or ptxt.startswith("• ")
        ptxt = ptxt[2:] if ptxt.startswith("• ") else ptxt
        if is_b:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.25)))); pPr.set("indent", str(-int(Inches(0.22))))
            bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
        for k, part in enumerate(ptxt.split("**")):
            if not part:
                continue
            r = p.add_run(); r.text = part
            f = r.font; f.size = Pt(size); f.name = font; f.color.rgb = color; f.bold = bold or (k % 2 == 1)
    return tb


def picture(sl, path, x, y, w, h):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio, centred."""
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    return sl.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


SAMPLES = ROOT / "data" / "samples"


def photo(sl, path, x, y, w, h, border=None, focus=(0.5, 0.5), crop=None):
    """Fill the box (x, y, w, h) with a photograph, centre-cropped to the box shape (no stretching).
    crop: optional (l, t, r, b) fractions of the image to use first, e.g. the bottom strip of a figure."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if crop:
        W, H = im.size
        im = im.crop((int(crop[0] * W), int(crop[1] * H), int(crop[2] * W), int(crop[3] * H)))
    iw, ih = im.size
    tr = w / h
    if iw / ih > tr:
        cw, ch = int(ih * tr), ih
    else:
        cw, ch = iw, int(iw / tr)
    l = int((iw - cw) * focus[0]); t = int((ih - ch) * focus[1])
    im = im.crop((l, t, l + cw, t + ch))
    im.thumbnail((int(w * 200), int(h * 200)))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=88); buf.seek(0)
    pic = sl.shapes.add_picture(buf, Inches(x), Inches(y), Inches(w), Inches(h))
    if border is not None:
        pic.line.color.rgb = border; pic.line.width = Pt(2.25)
    return pic


def table(sl, x, y, w, rows, colw, size=14, rowh=0.42, head_fill=NAVY, first_bold=False, hl_rows=()):
    t = sl.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    tblPr = t._tbl.tblPr
    for k in ("bandRow", "firstRow"):
        tblPr.set(k, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # 'No Style, Table Grid'
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = head_fill if i == 0 else (LIGHT if i in hl_rows or i % 2 == 0 else WHITE)
            tf = c.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            parts = str(val).split("**")
            for k, part in enumerate(parts):
                if not part:
                    continue
                r = p.add_run(); r.text = part
                r.font.size = Pt(size); r.font.name = "Calibri"
                r.font.bold = i == 0 or (first_bold and j == 0) or k % 2 == 1
                r.font.color.rgb = WHITE if i == 0 else INK
            # light grid lines
            tcPr = c._tc.get_or_add_tcPr()
            for k, side in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):  # borders must precede the cell fill
                ln = etree.Element(qn(side)); ln.set("w", "6350")
                sf = etree.SubElement(ln, qn("a:solidFill")); clr = etree.SubElement(sf, qn("a:srgbClr")); clr.set("val", "D5DCE6")
                tcPr.insert(k, ln)
    return t


def bar_chart(sl, x, y, w, h, cats, series, colors, maxv=100, fmt='0.0"%"', legend=True, size=12):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size); ch.legend.font.color.rgb = INK
    va = ch.value_axis; va.maximum_scale = maxv; va.minimum_scale = 0
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xE6, 0xE9, 0xEF)
    va.tick_labels.font.size = Pt(size - 1); va.tick_labels.font.color.rgb = GREY; va.format.line.fill.background()
    ca = ch.category_axis; ca.tick_labels.font.size = Pt(size); ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = LINE
    plot = ch.plots[0]; plot.gap_width = 70; plot.overlap = -10
    for s_, col in zip(plot.series, colors):
        s_.format.fill.solid(); s_.format.fill.fore_color.rgb = col
        s_.data_labels.show_value = True; s_.data_labels.number_format = fmt; s_.data_labels.number_format_is_linked = False
        s_.data_labels.font.size = Pt(size - 1); s_.data_labels.font.color.rgb = INK
        s_.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    return ch


def slide(title, presenter, secs, notes, number=True):
    sl = prs.slides.add_slide(BLANK)
    idx = len(prs.slides)
    text(sl, 0.55, 0.28, 12.2, 0.75, title, size=30, color=NAVY, bold=True)
    rect(sl, 0.60, 1.05, 1.30, 0.06, BLUE); rect(sl, 1.90, 1.05, 0.50, 0.06, ORANGE)
    rect(sl, 0.0, 7.05, 13.333, 0.012, LINE)
    text(sl, 0.55, 7.08, 10.0, 0.35, f"{TITLE}  |  Panel 3", size=11, color=GREY)
    if number:
        text(sl, 12.0, 7.08, 0.8, 0.35, str(idx), size=12, color=GREY, bold=True, align=PP_ALIGN.RIGHT)
    NOTES.append((title, presenter, secs, notes))
    sl.notes_slide.notes_text_frame.text = f"[~{secs} seconds]  Presenter: {presenter}\n\n{notes}"
    return sl


def divider(title, part, presenter, notes, secs=3, photos=(), caption=""):
    """photos: up to two (path, border colour) shown as a large panel on the right."""
    sl = prs.slides.add_slide(BLANK)
    rect(sl, 0.0, 0.0, 0.42, 7.5, NAVY)
    text(sl, 1.1, 2.55, 6.6, 0.5, f"PART {part}", size=16, color=GREY, bold=True)
    text(sl, 1.1, 3.0, 6.6, 1.2, title, size=40 if len(title) > 16 else 48, color=NAVY, bold=True)
    rect(sl, 1.15, 4.25, 1.6, 0.08, BLUE); rect(sl, 2.75, 4.25, 0.6, 0.08, ORANGE)
    if photos:
        n = len(photos); gap = 0.15; w = (4.9 - gap * (n - 1)) / n
        for k, (pth, col) in enumerate(photos):
            photo(sl, pth, 7.95 + k * (w + gap), 0.85, w, 5.55, border=col)
        if caption:
            text(sl, 7.95, 6.5, 4.9, 0.4, caption, size=12, color=GREY, align=PP_ALIGN.CENTER)
    text(sl, 0.55, 7.08, 10.0, 0.35, f"{TITLE}  |  Panel 3", size=11, color=GREY)
    NOTES.append((f"Section: {title}", presenter, secs, notes))
    sl.notes_slide.notes_text_frame.text = f"[~{secs} seconds]  Presenter: {presenter}\n\n{notes}"
    return sl


def card(sl, x, y, w, h, head, body, accent=BLUE, fill=WHITE, head_size=17, body_size=14):
    rect(sl, x, y, w, h, fill, LINE)
    rect(sl, x, y, 0.09, h, accent)
    text(sl, x + 0.22, y + 0.08, w - 0.32, 0.45, head, size=head_size, color=NAVY, bold=True)
    return text(sl, x + 0.22, y + 0.50, w - 0.32, h - 0.55, body, size=body_size, color=INK)


# ---------------------------------------------------------------- animations (real PowerPoint effects)
_P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def animate(sl, steps):
    """steps: list of clicks; each click is a list of (shape, effect) with effect 'fade' or 'wipe'.
    The first shape of a click starts on the mouse click, the others start with it."""
    nid = [3]

    def new_id():
        nid[0] += 1
        return str(nid[0])

    def E(tag, **kw):
        el = etree.Element(qn(f"p:{tag}"))
        for k, v in kw.items():
            el.set(k, str(v))
        return el

    timing = E("timing"); tnl = etree.SubElement(timing, qn("p:tnLst")); par = etree.SubElement(tnl, qn("p:par"))
    root = etree.SubElement(par, qn("p:cTn"), id="1", dur="indefinite", restart="never", nodeType="tmRoot")
    rcl = etree.SubElement(root, qn("p:childTnLst"))
    seq = etree.SubElement(rcl, qn("p:seq"), concurrent="1", nextAc="seek")
    main = etree.SubElement(seq, qn("p:cTn"), id="2", dur="indefinite", nodeType="mainSeq")
    mcl = etree.SubElement(main, qn("p:childTnLst"))
    built = []
    for step in steps:
        p1 = etree.SubElement(mcl, qn("p:par"))
        c1 = etree.SubElement(p1, qn("p:cTn"), id=new_id(), fill="hold")
        sc = etree.SubElement(c1, qn("p:stCondLst")); etree.SubElement(sc, qn("p:cond"), delay="indefinite")
        cl1 = etree.SubElement(c1, qn("p:childTnLst"))
        p2 = etree.SubElement(cl1, qn("p:par")); c2 = etree.SubElement(p2, qn("p:cTn"), id=new_id(), fill="hold")
        sc2 = etree.SubElement(c2, qn("p:stCondLst")); etree.SubElement(sc2, qn("p:cond"), delay="0")
        cl2 = etree.SubElement(c2, qn("p:childTnLst"))
        for k, (shp, eff) in enumerate(step):
            spid = str(shp.shape_id)
            preset, sub, filt = ("10", "0", "fade") if eff == "fade" else ("22", "8", "wipe(left)")
            p3 = etree.SubElement(cl2, qn("p:par"))
            c3 = etree.SubElement(p3, qn("p:cTn"), id=new_id(), presetID=preset, presetClass="entr",
                                  presetSubtype=sub, fill="hold", grpId="0",
                                  nodeType="clickEffect" if k == 0 else "withEffect")
            sc3 = etree.SubElement(c3, qn("p:stCondLst")); etree.SubElement(sc3, qn("p:cond"), delay="0")
            cl3 = etree.SubElement(c3, qn("p:childTnLst"))
            st = etree.SubElement(cl3, qn("p:set")); cb = etree.SubElement(st, qn("p:cBhvr"))
            ct = etree.SubElement(cb, qn("p:cTn"), id=new_id(), dur="1", fill="hold")
            sc4 = etree.SubElement(ct, qn("p:stCondLst")); etree.SubElement(sc4, qn("p:cond"), delay="0")
            te = etree.SubElement(cb, qn("p:tgtEl")); etree.SubElement(te, qn("p:spTgt"), spid=spid)
            an = etree.SubElement(cb, qn("p:attrNameLst")); a_ = etree.SubElement(an, qn("p:attrName")); a_.text = "style.visibility"
            to = etree.SubElement(st, qn("p:to")); etree.SubElement(to, qn("p:strVal"), val="visible")
            ae = etree.SubElement(cl3, qn("p:animEffect"), transition="in", filter=filt)
            cb2 = etree.SubElement(ae, qn("p:cBhvr")); etree.SubElement(cb2, qn("p:cTn"), id=new_id(), dur="500")
            te2 = etree.SubElement(cb2, qn("p:tgtEl")); etree.SubElement(te2, qn("p:spTgt"), spid=spid)
            if shp._element.tag == qn("p:sp"):
                built.append(spid)
    pcl = etree.SubElement(seq, qn("p:prevCondLst")); pc_ = etree.SubElement(pcl, qn("p:cond"), evt="onPrev", delay="0")
    t1 = etree.SubElement(pc_, qn("p:tgtEl")); etree.SubElement(t1, qn("p:sldTgt"))
    ncl = etree.SubElement(seq, qn("p:nextCondLst")); nc_ = etree.SubElement(ncl, qn("p:cond"), evt="onNext", delay="0")
    t2 = etree.SubElement(nc_, qn("p:tgtEl")); etree.SubElement(t2, qn("p:sldTgt"))
    if built:
        bl = etree.SubElement(timing, qn("p:bldLst"))
        for spid in dict.fromkeys(built):
            etree.SubElement(bl, qn("p:bldP"), spid=spid, grpId="0", animBg="1")
    sld = sl._element
    ext_ = sld.find(qn("p:extLst"))
    if ext_ is not None:
        ext_.addprevious(timing)
    else:
        sld.append(timing)


# ============================================================================ slides
# 1 Title -----------------------------------------------------------------------------------------------
sl = prs.slides.add_slide(BLANK)
rect(sl, 0, 0, 13.333, 0.18, NAVY); rect(sl, 0, 7.32, 13.333, 0.18, NAVY)
text(sl, 1.0, 1.55, 11.33, 1.6, ["Detecting Fake Products via Image Capture Using", "Multi-Scale Visual Features"],
     size=38, color=NAVY, bold=True, align=PP_ALIGN.CENTER, space=0)
rect(sl, 5.67, 3.35, 1.40, 0.06, BLUE); rect(sl, 7.07, 3.35, 0.60, 0.06, ORANGE)
text(sl, 1.0, 3.6, 11.33, 0.5, "Minor Project  ·  B.Tech, Department of Computer Science and Engineering", size=20,
     color=GREY, align=PP_ALIGN.CENTER)
text(sl, 1.5, 4.45, 5.0, 1.6, ["Presented by", "**Raghav Garg  (2310110697)**", "**Shashwat Rajan  (2510111019)**"],
     size=17, color=GREY, align=PP_ALIGN.CENTER, space=2)
text(sl, 6.83, 4.45, 5.0, 1.6, ["Under the supervision of", "**Sumit Shekhar**", "Panel 3"], size=17, color=GREY,
     align=PP_ALIGN.CENTER, space=2)
text(sl, 1.0, 6.3, 11.33, 0.6, f"Shiv Nadar University, Delhi NCR   ·   {DATE}", size=18, color=GREY, align=PP_ALIGN.CENTER)
NOTES.append(("Title", R, 15, ""))
sl.notes_slide.notes_text_frame.text = (
    f"[~15 seconds]  Presenter: {R}\n\nGood morning. We are Raghav Garg and Shashwat Rajan, and our minor project, guided "
    "by Sumit Shekhar, is titled Detecting Fake Products via Image Capture Using Multi-Scale Visual Features. Over the "
    "next twelve minutes we will show how an ordinary phone camera can help tell a real product from a fake one.")
NOTES[-1] = ("Title", R, 15, sl.notes_slide.notes_text_frame.text.split("\n\n", 1)[1])

# 2 Divider ------------------------------------------------------------------------------------------------
divider("Introduction", 1, R, "We start with the idea behind the project and the problem it addresses.",
        photos=[(SAMPLES / "biscuit" / "old.jpg", None), (SAMPLES / "jockey" / "fake_10x.jpg", ORANGE)],
        caption="A stale biscuit and a fake Jockey sock, both through a phone camera")

# 3 Introduction ----------------------------------------------------------------------------------------------
sl = slide("Introduction", R, 30,
           "Our goal is to tell a real product from a counterfeit using only an ordinary smartphone camera, with no extra "
           "hardware and no tag on the product. The idea is that genuine and fake goods differ in their microstructure: the "
           "regularity of the knit, the shape of the yarn loops and the quality of the print. These differences look "
           "different at different magnifications, so we photograph each product at several zoom levels and look at every "
           "photo at several scales. We built this up in five phases, shown at the bottom, from biscuits that go stale to "
           "real and fake socks, and finally a web application.")
text(sl, 0.6, 1.35, 7.6, 3.4, [
    "• **Goal:** tell a real product from a counterfeit with an ordinary smartphone camera, no extra hardware",
    "• **Idea:** genuine and fake goods differ in their **microstructure**: knit regularity, shape of yarn loops, print quality",
    "• These differences appear differently at **different magnifications**",
    "• **Approach:** several zoom levels  →  several scales per photo  →  DINOv2 features  →  simple classifier"],
    size=17, space=8)
for k, (pth, lab, col) in enumerate(((SAMPLES / "biscuit" / "new.jpg", "Fresh biscuit", None),
                                     (SAMPLES / "biscuit" / "old.jpg", "Stale biscuit", None),
                                     (SAMPLES / "jockey" / "real_10x.jpg", "Real Jockey, 10x", BLUE),
                                     (SAMPLES / "jockey" / "fake_10x.jpg", "Fake Jockey, 10x", ORANGE))):
    px, py = 8.45 + (k % 2) * 2.2, 1.35 + (k // 2) * 1.72
    photo(sl, pth, px, py, 2.05, 1.38, border=col)
    text(sl, px, py + 1.38, 2.05, 0.3, lab, size=11, color=col or GREY, bold=True, align=PP_ALIGN.CENTER)
phases = [("Phase 1", "Cookie and biscuit\nageing (7 days)"), ("Phase 2", "Stress test and\nexposure correction"),
          ("Phase 3", "Real vs fake\nAdidas"), ("Phase 4", "Real vs fake\nJockey"), ("Phase 5", "Local web\napplication")]
for i, (h, b) in enumerate(phases):
    x = 0.6 + i * 2.47
    hl = i in (2, 3)
    rect(sl, x, 4.95, 2.2, 1.65, LIGHT, BLUE if hl else LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(sl, x, 5.05, 2.2, 0.45, h, size=18, color=BLUE if hl else NAVY, bold=True, align=PP_ALIGN.CENTER)
    text(sl, x, 5.5, 2.2, 1.0, b.split("\n"), size=15, align=PP_ALIGN.CENTER, space=0)
    if i < 4:
        text(sl, x + 2.17, 5.5, 0.33, 0.5, "›", size=26, color=GREY, bold=True)

# 4 Problem statement ------------------------------------------------------------------------------------------
sl = slide("Problem Statement: Counterfeits Reach the Buyer", R, 40,
           "Counterfeiting is one of the largest illicit trades in the world. The latest OECD and EUIPO study puts trade in "
           "fakes at up to 467 billion US dollars in 2021, 2.3 percent of world imports. Clothing and footwear are the goods "
           "seized most often, and 79 percent of seizures are small parcels sent straight to buyers, so the final check now "
           "falls on the consumer. In India, about 35 percent of urban consumers came across counterfeits in a year. "
           "This is a real industry problem. Ennoventure, a brand-protection company where our advisor has worked, "
           "tackles it by embedding an invisible signature in the packaging that any smartphone can verify; it is live in "
           "more than 160 countries, according to the company. That protects the pack, but it has to be added by the brand. "
           "So our problem statement, highlighted at the bottom, is whether the phone camera alone can read the product "
           "itself.")
stats = [("USD 467 bn", "trade in fakes in 2021,\n2.3% of world imports [1]"),
         ("21.6% · 21.4%", "of customs seizures:\nclothing · footwear [1]"),
         ("79%", "of seizures are small\nparcels sent to buyers [1]"),
         ("35%", "of urban Indians met fakes;\n31% for apparel [3]")]
for i, (big, small) in enumerate(stats):
    x = 0.6 + i * 3.06
    rect(sl, x, 1.35, 2.85, 1.85, LIGHT, None)
    rect(sl, x, 1.35, 2.85, 0.07, ORANGE if i == 0 else BLUE)
    text(sl, x, 1.5, 2.85, 0.75, big, size=30, color=ORANGE if i == 0 else NAVY, bold=True, align=PP_ALIGN.CENTER)
    text(sl, x, 2.25, 2.85, 0.9, small.split("\n"), size=14, color=INK, align=PP_ALIGN.CENTER, space=0)
# real-world connection
rect(sl, 0.6, 3.4, 12.12, 1.75, WHITE, LINE)
rect(sl, 0.6, 3.4, 0.09, 1.75, GREEN)
text(sl, 0.85, 3.47, 3.2, 0.45, "Real-world connection", size=17, color=GREEN, bold=True)
text(sl, 0.85, 3.9, 7.6, 1.2, [
    "**Ennoventure** embeds an invisible cryptographic signature in a product's packaging that any smartphone can "
    "verify; live in 160+ countries, including luxury goods and apparel [5]",
    "It protects the pack, but the brand has to add it at manufacture"], size=14, space=4)
# small diagram: pack -> phone -> verified
for k, (lbl, col) in enumerate((("Packaging\n+ signature", NAVY), ("Phone\nscan", BLUE), ("Genuine\npack?", GREEN))):
    x = 8.75 + k * 1.33
    b = rect(sl, x, 3.75, 1.08, 1.08, LIGHT, col, 1.5, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(sl, x, 3.92, 1.08, 0.8, lbl.split("\n"), size=12, color=col, bold=True, align=PP_ALIGN.CENTER, space=0)
    if k < 2:
        text(sl, x + 1.05, 4.0, 0.3, 0.5, "›", size=24, color=GREY, bold=True)
# problem statement banner (stands out)
rect(sl, 0.6, 5.35, 12.12, 1.5, NAVY)
text(sl, 0.85, 5.43, 3.0, 0.4, "PROBLEM STATEMENT", size=14, color=RGBColor(0xF3, 0xA6, 0x86), bold=True)
text(sl, 0.85, 5.8, 11.7, 1.0, "Can an ordinary smartphone camera, at several zoom levels, capture the microstructural "
     "differences between real and fake products well enough to tell them apart, without any tag or extra hardware?",
     size=20, color=WHITE, bold=True)

# 5 Motivation ------------------------------------------------------------------------------------------------
sl = slide("Motivation: The Phone Camera Instead of a Microscope", R, 30,
           "Our motivation is simple. About 4.7 billion people use mobile internet on their own phone, so the camera is the "
           "one inspection tool almost every buyer already carries. Today, microscope-based checks need a clip-on "
           "microscope and a paid subscription. Modern phones, however, offer built-in zoom that resolves individual knit "
           "loops and print edges at close range. If that is enough to capture the differences, a free and instant first "
           "check becomes possible for anyone. That is the idea in the highlighted line: the phone camera instead of a "
           "microscope.")


def phone_icon(sl, x, y, scale=1.0, clip=False):
    rect(sl, x, y, 1.0 * scale, 1.9 * scale, WHITE, NAVY, 2.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(sl, x + 0.12 * scale, y + 0.22 * scale, 0.76 * scale, 1.35 * scale, LIGHT, None)
    rect(sl, x + 0.38 * scale, y + 1.66 * scale, 0.24 * scale, 0.1 * scale, NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    if clip:
        rect(sl, x + 0.62 * scale, y - 0.38 * scale, 0.62 * scale, 0.62 * scale, ORANGE, NAVY, 1.5, shape=MSO_SHAPE.OVAL)
        rect(sl, x + 0.79 * scale, y - 0.21 * scale, 0.28 * scale, 0.28 * scale, WHITE, NAVY, 1.0, shape=MSO_SHAPE.OVAL)
    else:
        for k in range(2):
            rect(sl, x + (0.2 + 0.3 * k) * scale, y + 0.05 * scale, 0.14 * scale, 0.14 * scale, NAVY, shape=MSO_SHAPE.OVAL)


rect(sl, 0.6, 1.4, 5.5, 3.75, LIGHT, None)
phone_icon(sl, 1.0, 2.25, 1.1, clip=True)
text(sl, 2.55, 1.6, 3.4, 0.5, "Microscope check today", size=19, color=NAVY, bold=True)
text(sl, 2.55, 2.15, 3.45, 2.9, ["• Clip-on microscope, 200–300x [6]", "• Paid subscription, from about USD 139 "
     "per month [7]", "• Extra device for every check"], size=16, space=8)
rect(sl, 7.22, 1.4, 5.5, 3.75, WHITE, BLUE, 1.5)
photo(sl, SAMPLES / "jockey" / "fake_10x.jpg", 7.42, 1.7, 1.6, 2.65, border=NAVY)
text(sl, 7.3, 4.4, 1.85, 0.6, ["Phone, built-in 10x:", "knit loops visible"], size=11, color=GREY, bold=True,
     align=PP_ALIGN.CENTER, space=0)
text(sl, 9.17, 1.6, 3.4, 0.5, "Our idea", size=19, color=BLUE, bold=True)
text(sl, 9.17, 2.15, 3.45, 2.9, ["• The phone camera alone, with its built-in zoom (2x–10x)",
     "• About **4.7 billion** people use mobile internet on their own phone [4]", "• Free, instant first check for "
     "any buyer"], size=16, space=8)
arr = rect(sl, 6.25, 2.95, 0.85, 0.6, ORANGE, shape=MSO_SHAPE.RIGHT_ARROW)
rect(sl, 0.6, 5.4, 12.12, 1.4, WHITE, ORANGE, 2.0)
text(sl, 0.85, 5.55, 11.7, 1.2, ["Use the phone camera instead of a microscope:",
     "can built-in zoom capture enough microstructure to tell real from fake?"], size=22, color=NAVY, bold=True,
     align=PP_ALIGN.CENTER, space=2)

# 6 Divider ----------------------------------------------------------------------------------------------------
divider("Literature Review", 2, R, "Next, what others have done, and where the gap is.",
        photos=[(SAMPLES / "adidas" / "real_2x.jpg", BLUE), (SAMPLES / "adidas" / "fake_2x.jpg", ORANGE)],
        caption="Real (blue) and fake (orange) Adidas at 2x zoom")

# 7 Related work -------------------------------------------------------------------------------------------------
sl = slide("Literature Review: Related Work", R, 30,
           "This table summarises the related work. Tags such as holograms, QR codes and RFID must be added at manufacture "
           "and can be copied. Ennoventure, which we just saw, also relies on a signature that the brand prints on the pack. "
           "Expert authentication is accurate but slow and paid per item. Paper fingerprinting identifies one individual "
           "item and needs a stored reference, and smartphone detectors for banknotes and handbags depend on large printed "
           "marks or logos. The common thread is in the line at the bottom: none of them reads the product's own "
           "microstructure with nothing more than a phone camera.")
table(sl, 0.6, 1.35, 12.12, [
    ["Approach", "Imaging", "Signal used", "Limitation for our setting"],
    ["Holograms, QR codes, RFID", "Eye, phone or reader", "Added tag", "Must be added at manufacture; can be copied"],
    ["Ennoventure [5]", "Phone camera", "Invisible signature on the packaging", "Added by the brand; checks the pack"],
    ["Expert authentication", "Human inspection", "Workmanship", "Paid per item; slow"],
    ["Paper fingerprinting; Wong & Wu [8]", "Laser, microscope or phone", "Fibre pattern of paper",
     "Identifies one item; needs a stored reference"],
    ["Banknote [9] and handbag [10] detectors", "Phone camera", "Printed patterns and logos", "Depends on large printed marks"],
], [3.3, 2.5, 3.0, 3.32], size=14, rowh=0.62, first_bold=True)
rect(sl, 0.6, 5.55, 12.12, 1.15, LIGHT, BLUE, 1.5)
text(sl, 0.85, 5.62, 11.7, 1.0, "But none of the related work reads the product's own microstructure with nothing "
     "more than a phone camera.", size=21, color=BLUE, bold=True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)

# 8 Entrupy (animated) -----------------------------------------------------------------------------------------------
sl = slide("Literature Review: Entrupy versus Our Approach", R, 45,
           "The closest prior work is Entrupy. Entrupy is a company that authenticates goods such as leather goods and "
           "jerseys for resellers, retailers and authentication services. It attaches a handheld microscope to a phone, "
           "with a field of view of about one square centimetre at 200 to 300 times magnification, and its neural "
           "networks reach 95 to 98.8 percent per image. "
           "[Click] Their features appear first. Green marks a strength for distinguishing real from fake, red a weakness: "
           "microscopic texture and high accuracy are strengths, while the extra device, the subscription and the limited "
           "access are weaknesses. "
           "[Click] Now our features appear next to them: the phone camera alone, no cost beyond the phone, any phone owner "
           "can use it, and a multi-scale view of layout, knit and fine texture. Our accuracy, 53.4 to 94.3 percent per "
           "class and zoom level, is lower, which we mark in red. Entrupy is more accurate because a microscope sees finer "
           "detail; our aim is to see how far the camera people already own can go.")
text(sl, 0.6, 1.3, 12.12, 0.95, [
    "**Who they are:** Entrupy is a commercial authentication service used by resellers, retailers and authentication "
    "services. **What they do:** a handheld microscope on a phone (about 1 cm² at 200–300x) and neural networks that reach "
    "95–98.8% per image on leather, fabric, plastic, paper, jerseys and pills [6]."], size=15)
rows = [("Capture hardware", "Microscope attachment, 200–300x", False, "Phone camera, built-in zoom", True),
        ("Cost to user", "Subscription, from ~USD 139 / month [7]", False, "Nothing beyond the phone", True),
        ("Who can use it", "Resellers, retailers, services", False, "Any phone owner", True),
        ("What it reads", "Microscopic surface texture", True, "Layout, knit and fine texture (multi-scale)", True),
        ("Reported accuracy", "95–98.8% per image", True, "53.4–94.3% per class and zoom", False),
        ("Scalability", "Device needed for every check", False, "Software only", True)]
x0, y0, rh = 0.6, 2.35, 0.6
cw = (2.6, 4.7, 4.82)
hdr = [("Feature", NAVY), ("Entrupy", NAVY), ("Our approach", BLUE)]
xs = [x0, x0 + cw[0], x0 + cw[0] + cw[1]]
for (h, col), x, w in zip(hdr, xs, cw):
    rect(sl, x, y0, w, 0.5, col)
    text(sl, x + 0.12, y0 + 0.04, w - 0.2, 0.42, h, size=16, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
ent_cells, ent_marks, our_cells, our_marks = [], [], [], []
for i, (feat, e, eg, o, og) in enumerate(rows):
    y = y0 + 0.5 + i * rh
    rect(sl, xs[0], y, cw[0], rh, LIGHT if i % 2 == 0 else WHITE, LINE, 0.5)
    text(sl, xs[0] + 0.12, y + 0.05, cw[0] - 0.2, rh - 0.1, feat, size=15, color=NAVY, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    for x, w, val, good, cells, marks in ((xs[1], cw[1], e, eg, ent_cells, ent_marks),
                                         (xs[2], cw[2], o, og, our_cells, our_marks)):
        box = rect(sl, x, y, w, rh, WHITE, LINE, 0.5)
        cells.append(box)
        tint = rect(sl, x + 0.02, y + 0.02, w - 0.04, rh - 0.04, GREEN_T if good else RED_T)
        bar = rect(sl, x + 0.02, y + 0.02, 0.11, rh - 0.04, GREEN if good else RED)
        tb = text(sl, x + 0.24, y + 0.05, w - 0.85, rh - 0.1, val, size=15, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        sym = text(sl, x + w - 0.55, y + 0.05, 0.45, rh - 0.1, "✓" if good else "✗", size=20,
                   color=GREEN if good else RED, bold=True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
        cells.append(tb)
        marks += [tint, bar, sym]
        # keep the text above the colour reveal
        tb._element.getparent().remove(tb._element); sl.shapes._spTree.append(tb._element)
legend_y = y0 + 0.5 + len(rows) * rh + 0.08
text(sl, 0.6, legend_y, 12.12, 0.35, "Green = strength for telling real from fake   ·   Red = weakness", size=13,
     color=GREY, align=PP_ALIGN.RIGHT)
# Click 1: Entrupy's features; click 2: our features. Each cell fades in with its red/green mark wiping in.
animate(sl, [[(s, "fade") for s in ent_cells] + [(m, "wipe") for m in ent_marks],
             [(s, "fade") for s in our_cells] + [(m, "wipe") for m in our_marks]])

# 9 Research gap and novelty -------------------------------------------------------------------------------------------
sl = slide("Research Gaps and Novelty", R, 30,
           "From this review we found clear gaps. Micro-texture authentication needs microscope hardware, tag and signature "
           "systems need a mark added at manufacture, phone systems rely on logos or on a stored reference image, and there "
           "is little evidence that low-cost garments can be classified from ordinary phone photos, or which zoom level "
           "carries the useful information. [Click] Our novelty: our features are multi-scale in two ways, since every "
           "product is photographed at several zoom levels and every photo is read as global, mid, fine and micro crops, "
           "as the picture shows on a real sock. "
           "We carry what we learned from food deterioration over to counterfeits, and the whole method needs only the "
           "phone camera and software.")
rect(sl, 0.6, 1.4, 5.9, 5.4, LIGHT)
text(sl, 0.8, 1.5, 5.5, 0.5, "Research gaps", size=20, color=ORANGE, bold=True)
text(sl, 0.8, 2.05, 5.5, 4.6, ["• Micro-texture authentication needs **microscope hardware**",
     "• Tag and signature systems need a **mark added at manufacture**",
     "• Phone systems rely on **logos** or a stored **reference image** of one item",
     "• Little evidence that **low-cost garments** can be classified from ordinary phone photos",
     "• Unknown **which zoom level** carries the useful information"], size=17, space=10)
nb = rect(sl, 6.85, 1.4, 5.9, 5.4, WHITE, BLUE, 1.5)
n1 = text(sl, 7.05, 1.5, 5.5, 0.5, "Our novelty", size=20, color=BLUE, bold=True)
n2 = text(sl, 7.05, 2.05, 5.5, 4.6, [
    "• Our features are **multi-scale in two ways**: every product is photographed at several zoom levels, and every "
    "photo is read as global, mid, fine and micro crops",
    "• Knowledge carried from **deterioration microstructure** (food ageing) to **counterfeits**",
    "• **Phone-camera friendly:** no microscope, no tags, software only"], size=16, space=7)
n3 = picture(sl, FIG / "crops.png", 7.05, 4.4, 5.5, 2.32)
animate(sl, [[(nb, "fade"), (n1, "fade"), (n2, "fade"), (n3, "fade")]])

# 10 Divider: Methodology ----------------------------------------------------------------------------------------------
divider("Methodology", 3, R, "Now the methodology, told as the story of how the project grew, one phase at a time.",
        photos=[(SAMPLES / "biscuit" / "new.jpg", None), (SAMPLES / "biscuit" / "old.jpg", None)],
        caption="Phase 1: a fresh (left) and a stale (right) biscuit")

# 11 Phase 1 idea -------------------------------------------------------------------------------------------------------
sl = slide("Phase 1: Can a Phone See Microstructure Change?", R, 35,
           "We first had to know whether a phone can see microstructural change at all. Food is a convenient test case: a "
           "cookie or biscuit absorbs moisture and goes stale over a few days, so its surface changes in a known direction "
           "and the label is simply the day the photo was taken. We photographed a cookie and a biscuit twice a day for "
           "seven days with a clip-on 10x macro lens, giving 3,119 images, labelled new, mid and old. On the right you see one "
           "photo of each age and, below it, a zoomed-in view of its centre: the fresh surface is smooth, and as the biscuit "
           "goes stale the crumb becomes grainier and rougher. That surface change is what the model has to pick up.")
text(sl, 0.6, 1.35, 5.6, 5.4, [
    "• **Why food?** A biscuit's surface changes predictably as it absorbs moisture and goes stale, so the true label is "
    "known from the day",
    "• **Data:** a cookie and a biscuit, twice a day for **7 days**, 10x macro lens, **3,119 images**",
    "• **Classes:** new (days 1–2), mid (days 3–4), old (days 5–7)",
    "• **Split:** 466 validation and **309 held-out test** images",
    "• **What changes:** smooth surface → grainier, rougher crumb"], size=17, space=10)
picture(sl, FIG / "p1_photos.png", 6.4, 1.3, 6.35, 5.6)

# 12 Phase 1 model and reading the output ------------------------------------------------------------------------------
sl = slide("Phase 1: How the Models Tell the Ages Apart", R, 35,
           "Each photo is turned into a description by a vision model. ConvNeXt is a convolutional network trained on our "
           "labels; DINOv2 is a self-supervised vision transformer whose features we use without retraining it. A classifier "
           "then gives a probability for new, mid and old, and the class with the highest probability is the answer. "
           "The two best models were ConvNeXt-Tiny with test-time augmentation, 94.17 percent, and DINOv2, 93.20 percent; "
           "texture features alone reached 79.94 percent. Reading the output level by level, old items are almost always "
           "right, every mid item is found, and new items are the hardest. On new photos taken at 6x and 10x, five of seven "
           "were correct, and both errors were mid items called new, on the boundary between neighbouring ages.")
text(sl, 0.6, 1.3, 6.4, 0.4, "Test accuracy of the top four models", size=17, color=NAVY, bold=True)
picture(sl, FIG / "p1_models.png", 0.45, 1.75, 6.6, 2.85)
text(sl, 0.6, 4.8, 6.4, 2.2, [
    "• Output: a probability for **new**, **mid** and **old**; the highest one is the answer",
    "• Top 2 models: **ConvNeXt-Tiny + TTA 94.17%** and **DINOv2 93.20%** (309 test images)",
    "• Texture alone reaches about 80%: the age is in the surface"], size=15, space=6)
text(sl, 7.35, 1.35, 5.4, 0.45, "Reading the output at each level", size=17, color=NAVY, bold=True)
pcl = ext["p1_conv"]["per_class"]
table(sl, 7.35, 1.85, 5.4, [["Age class", "Correctly found", "Test images"]] +
      [[c.capitalize(), pct(pcl[c]["recall"]), str(int(pcl[c]["support"]))] for c in ("new", "mid", "old")],
      [1.8, 2.0, 1.6], size=14, rowh=0.42)
text(sl, 7.35, 3.65, 5.4, 0.4, "New photos at other zoom levels", size=17, color=NAVY, bold=True)
rnd = ext["p1_random"]
table(sl, 7.35, 4.1, 5.4, [["Zoom", "Photos", "Correct", "Errors"]] +
      [[z, str(sum(r["zoom"] == z for r in rnd)), str(sum(r["zoom"] == z and r["correct"] for r in rnd)),
        ", ".join(f"{r['true_class']} → {r['pred_class']}" for r in rnd if r["zoom"] == z and not r["correct"]) or "–"]
       for z in ("6x", "10x")], [1.0, 1.1, 1.2, 2.1], size=14, rowh=0.42)
text(sl, 7.35, 5.45, 5.4, 1.4, "Per-class values from the best model (ConvNeXt-Tiny). Errors sit on the boundary "
     "between neighbouring ages.", size=13, color=GREY)

# 13 Phase 2 stress test -----------------------------------------------------------------------------------------------
sl = slide("Phase 2: Stress Testing under Harsh Lighting", R, 35,
           "In Phase 2 we stress-tested the Phase 1 models on a different set of biscuit images, taken at 4x and 8x zoom "
           "under twelve conditions: light, blur, environment, surface and composition, with a controlled 10x sequence as "
           "reference. ConvNeXt is the base model of this phase. Averaged over the twelve conditions it reached 64.6 percent "
           "at 4x, 67.8 at 8x and 76.6 at 10x. The chart shows what went wrong with lighting: at every zoom level, low light "
           "and outdoor sunlight fall well below the indoor and well-lit photos, down to 52 percent outdoors at 4x. "
           "Blur was the other big problem, with 39 percent at high blur and 4x.")
picture(sl, FIG / "p2_stress.png", 0.45, 1.3, 7.3, 4.2)
text(sl, 0.6, 5.55, 7.1, 1.4, "Base model ConvNeXt-Tiny on a different set of biscuit images; 12 conditions, "
     "40–50 photos each", size=14, color=GREY)
table(sl, 7.95, 1.4, 4.8, [["Average over 12 conditions", "4x", "8x", "10x"],
                           ["ConvNeXt-Tiny (base)", "64.6%", "67.8%", "76.6%"],
                           ["DINOv2", "56.7%", "60.2%", "67.8%"],
                           ["EfficientNet-B3", "56.2%", "59.4%", "67.9%"]], [2.1, 0.9, 0.9, 0.9], size=13, rowh=0.45)
text(sl, 7.95, 3.4, 4.8, 3.4, [
    "• **Harsh light hurts:** outdoors in sunlight 52.0% and low light 60.0% at 4x",
    "• **Blur hurts most:** high blur at 4x 39.0%; no blur at 10x 90.2%",
    "• **Zoom helps:** 4x → 8x +3.2 points on average",
    "• **Tilted surface** gets worse at 8x: shallow depth of field"], size=15, space=8)

# 14 Phase 2 exposure correction ------------------------------------------------------------------------------------------
sl = slide("Phase 2: Exposure Correction Recovers the Accuracy", R, 40,
           "To fix the lighting problem we used CoTF exposure correction, published at CVPR 2024, which brightens dark "
           "regions and tones down over-exposed ones. It gave outstanding results: retraining ConvNeXt end-to-end on "
           "CoTF-corrected images raised our 10x dataset accuracy from 85.14 to 89.19 percent, plus 4.05 points, and our "
           "overall test accuracy from 92.56 to 95.15 percent, plus 2.59 points, with clear F1 gains for staling biscuits; "
           "on the different image set it rose from 94.89 to 97.02 percent. [Click] We also tried intrinsic albedo "
           "extraction, from TOG 2024. It dropped to about 31 percent, because staling lives in the 3D surface relief: crumb "
           "porosity, micro-cracks and roughness. Removing the shading left a flat, featureless texture.")
picture(sl, FIG / "p2_cotf.png", 0.45, 1.3, 7.6, 4.0)
text(sl, 8.2, 1.35, 4.55, 0.45, "CoTF exposure correction (CVPR 2024) [13]", size=16, color=GREEN, bold=True)
text(sl, 8.2, 1.85, 4.55, 2.6, [
    "• Retrained end-to-end on CoTF-corrected images",
    "• 10x dataset: **85.14% → 89.19%** (+4.05 pp)",
    "• Overall test: **92.56% → 95.15%** (+2.59 pp)",
    "• Staling (mid) F1 on the 10x set: 81.6% → 92.7%"], size=15, space=6)
alb_box = rect(sl, 0.6, 5.45, 12.12, 1.4, RED_T, RED, 1.5)
alb_txt = text(sl, 0.85, 5.52, 11.7, 1.3, [
    "**Intrinsic albedo (TOG 2024) [14] did not work: about 31%.**",
    "Staling depends on 3D surface relief (crumb porosity, micro-cracks, roughness); removing the shading left a flat, "
    "featureless texture."], size=16, color=INK, space=4)
animate(sl, [[(alb_box, "fade"), (alb_txt, "fade")]])

# 15 Bridge: top 2 models to real vs fake ---------------------------------------------------------------------------------
sl = slide("From Biscuits to Real versus Fake", R, 30,
           "Having seen that microstructural change can be learnt from phone photos, we took the top two models from the "
           "cookie and biscuit work, ConvNeXt and DINOv2, and applied them to real and fake products. Real and fake goods "
           "also differ in their microstructure, so the same understanding carries over. On real versus fake, ConvNeXt came "
           "out lower than DINOv2: as a frozen feature extractor it reached 62.9 percent for Adidas and 70.0 for Jockey, "
           "against up to 79.4 and 76.9 percent for DINOv2. So DINOv2 became the model for the rest of the project.")
for i, (h, b, col) in enumerate((("Phase 1 top 2", "ConvNeXt-Tiny + TTA 94.17%\nDINOv2 93.20%", NAVY),
                                 ("Applied to", "Real vs fake Adidas\nand Jockey", BLUE),
                                 ("Result", "DINOv2 ahead;\nConvNeXt lower", GREEN))):
    y = 1.45 + i * 1.75
    rect(sl, 0.6, y, 4.2, 1.35, LIGHT, col, 1.5, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(sl, 0.8, y + 0.08, 3.9, 0.45, h, size=17, color=col, bold=True)
    text(sl, 0.8, y + 0.5, 3.9, 0.85, b.split("\n"), size=15, space=0)
    if i < 2:
        rect(sl, 2.45, y + 1.38, 0.5, 0.35, GREY, shape=MSO_SHAPE.DOWN_ARROW)
enc = ext["encoders"]
bar_chart(sl, 5.2, 1.3, 7.55, 4.9, ["Adidas", "Jockey"],
          [("ConvNeXt-Tiny", (enc["ConvNeXt-Tiny"]["adidas"], enc["ConvNeXt-Tiny"]["jockey"])),
           ("DINOv2-B", (enc["DINOv2-B"]["adidas"], enc["DINOv2-B"]["jockey"])),
           ("DINOv2-L", (enc["DINOv2-L"]["adidas"], enc["DINOv2-L"]["jockey"]))],
          [RGBColor(0x9A, 0xA3, 0xAD), BLUE, NAVY], size=13)
text(sl, 5.2, 6.25, 7.55, 0.6, "Balanced accuracy on real versus fake, frozen features with the same classifier",
     size=13, color=GREY, align=PP_ALIGN.CENTER)

# 16 Phase 3 and 4 method -------------------------------------------------------------------------------------------------
sl = slide("Phases 3 and 4: Real versus Fake Adidas and Jockey", S, 30,
           "Thank you, Raghav. In Phases 3 and 4 we applied this to two kinds of socks. Adidas socks carry a knitted or "
           "printed logo, and the fake logo differs in letter shape and placement; we photographed them at 2x, 5x and 10x. "
           "Jockey socks show no logo in the photographed regions, so real and fake differ only in knit structure, yarn "
           "texture and finishing, which makes Jockey the harder product; we photographed them at 3x, 6x and 10x. Here you "
           "see real socks in blue frames and fake socks in orange frames at each zoom level. Both products use exactly the "
           "same pipeline, with no product-specific tuning.")
picture(sl, FIG / "samples_adidas.png", 0.5, 1.3, 3.4, 5.3)
picture(sl, FIG / "samples_jockey.png", 4.0, 1.3, 5.3, 5.3)
card(sl, 9.5, 1.4, 3.25, 2.45, "Phase 3: Adidas", ["Knitted or printed logo; the fake logo differs in letter shape and "
     "placement", "Zoom: 2x, 5x, 10x"], accent=BLUE, body_size=14)
card(sl, 9.5, 4.05, 3.25, 2.45, "Phase 4: Jockey", ["No logo: real and fake differ only in knit, yarn and finishing",
     "Zoom: 3x, 6x, 10x"], accent=ORANGE, body_size=14)
text(sl, 0.5, 6.75, 8.8, 0.3, "Real (blue frame) and fake (orange frame) samples; Adidas shown at 2x and 5x, Jockey at "
     "3x, 6x and 10x", size=11, color=GREY)

# 17 Pipeline --------------------------------------------------------------------------------------------------------------
sl = slide("Methodology: Multi-Scale Detection Pipeline", S, 40,
           "This is our multi-scale pipeline. Each photo is rotated, resized to 2048 pixels and converted to normalised "
           "grayscale, so colour casts from different lights and phones do not matter. It is then cut into 23 views at four "
           "scales: one global view of the whole layout, six mid crops, eight fine crops and eight micro crops of the knit and "
           "yarn, as the picture on the right shows on a real sock. Two frozen DINOv2 models, Base and Large, describe every view. The global description is joined with the "
           "average of the 16 fine and micro crops, the features are standardised for each camera and zoom level, and a "
           "class-balanced ridge classifier gives the probability that the product is fake. The two models' probabilities "
           "are averaged, and the photo is called fake at 0.5 or above.")
picture(sl, FIG / "pipeline_vertical.png", 0.6, 1.3, 4.2, 5.65)
picture(sl, FIG / "crops.png", 5.1, 1.25, 7.7, 3.05)
text(sl, 5.2, 4.4, 7.55, 2.6, [
    "• **Pre-processing:** orientation fix, 2048 px, white balance, luminance standardisation, grayscale",
    "• **23 views:** 1 global, 6 mid (1/2), 8 fine (1/4), 8 micro (1/8 of the shorter side)",
    "• **Features:** frozen DINOv2-B and -L; global view + mean of the 16 fine and micro crops",
    "• **Standardised** per camera and zoom; **class-balanced ridge**; fake if P ≥ 0.5"],
    size=15, space=5)

# 18 Phase 5 web app -----------------------------------------------------------------------------------------------------
sl = slide("Phase 5: Local Web Application", S, 30,
           "In Phase 5 we built a local web application in Python with Streamlit. The user chooses the product and the zoom "
           "level and uploads photos; the app runs exactly the same pre-processing, 23 crops, DINOv2 features, "
           "standardisation and classifiers, and shows Real or Fake with the probability of fake. Adidas now has a 10x option "
           "as well: a photo taken at 10x goes through the same path as the 5x option. The phone is read from the photo "
           "itself, so the user never has to say which phone was used.")
picture(sl, FIG / "app_samples.jpg", 0.5, 1.3, 8.3, 5.6)
text(sl, 9.05, 1.35, 3.7, 5.5, [
    "**Workflow**",
    "1. Choose product and zoom level (Adidas 2x, 5x, **10x**; Jockey 3x, 6x, 10x)",
    "2. Upload one or more photos",
    "3. Same pre-processing, 23 crops, DINOv2-B and -L, standardisation, classifiers",
    "4. Verdict **Real / Fake** with the probability of fake",
    "**Adidas 10x:** analysed through the same path as the 5x option",
    "**Automatic calibration:** the phone is read from the photo's stored information"], size=15, space=7)

# 19 Divider: Product and Dataset ---------------------------------------------------------------------------------------
divider("Product and Dataset", 4, S, "Next, the products and the dataset.",
        photos=[(SAMPLES / "jockey" / "real_6x.jpg", BLUE), (SAMPLES / "jockey" / "fake_6x.jpg", ORANGE)],
        caption="Real (blue) and fake (orange) Jockey at 6x zoom")

# 20 Product and dataset ---------------------------------------------------------------------------------------------------
cnt = ext["counts"]
drows = [["Product", "Zoom", "Real", "Fake", "Total"]]
tr = tf_ = 0
for b, zs in (("Adidas", ("2x", "5x", "10x")), ("Jockey", ("3x", "6x", "10x"))):
    for z in zs:
        c = a10["photos"] if (b, z) == ("Adidas", "10x") else cnt[f"{b.lower()}_{z}"]
        tr += c["real"]; tf_ += c["fake"]
        drows.append([b, z, f"{c['real']:,}", f"{c['fake']:,}", f"{c['real'] + c['fake']:,}"])
drows.append(["**Total**", "", f"**{tr:,}**", f"**{tf_:,}**", f"**{tr + tf_:,}**"])
sl = slide("Product and Dataset", S, 30,
           f"Both of us photographed the socks with our own phones, a CMF by Nothing Phone 1 and a Samsung Galaxy S23, "
           f"indoors, by hand, using the built-in zoom. Adidas was photographed at 2x, 5x and 10x and Jockey at 3x, 6x and "
           f"10x, giving {tr + tf_:,} distinct photographs, with the two classes close to balanced at every zoom level. "
           f"Duplicates were removed, and every photo was rotated to a common orientation.")
table(sl, 0.6, 1.4, 6.3, drows, [1.5, 1.0, 1.25, 1.25, 1.3], size=14, rowh=0.44)
text(sl, 0.6, 5.1, 6.3, 1.8, ["• **Phones:** CMF by Nothing Phone 1 and Samsung Galaxy S23",
     "• Indoors, hand-held, built-in zoom; duplicates removed",
     "• Real and fake close to balanced at every zoom level"], size=15, space=6)
picture(sl, FIG / "dataset_counts.png", 7.1, 1.35, 5.65, 2.3)
picture(sl, FIG / "samples_adidas.png", 7.35, 3.8, 2.1, 3.1)
picture(sl, FIG / "samples_jockey.png", 9.6, 3.8, 3.1, 3.1)

# 21 Divider: Results --------------------------------------------------------------------------------------------------
divider("Results and Evaluation", 5, S, "Now the results for real versus fake.",
        photos=[(SAMPLES / "jockey" / "real_10x.jpg", BLUE), (SAMPLES / "jockey" / "fake_10x.jpg", ORANGE)],
        caption="Real (blue) and fake (orange) Jockey at 10x zoom")

# 22 Results Adidas ------------------------------------------------------------------------------------------------------
sl = slide("Results: Phase 3, Real versus Fake Adidas", S, 35,
           f"These are the final results for Adidas. Each value is the percentage of photos of that class that the system "
           f"labels correctly when a photo is uploaded and checked. At 2x, real Adidas is recognised {A['2x'][0]} of the time "
           f"and fake Adidas {A['2x'][1]}; at 5x, {A['5x'][0]} and {A['5x'][1]}. The 10x zoom level, with 507 real and 514 fake "
           f"photos, is the best: {A['10x'][0]} for real and {A['10x'][1]} for fake, with a precision of {100 * a10['metrics']['precision']:.1f} percent and an F1-score of {100 * a10['metrics']['f1']:.2f} percent. The closer view of the knit clearly adds "
           f"information beyond the logo and layout at 2x, where fake Adidas is the hardest case.")
table(sl, 0.6, 1.45, 5.8, [["Class", "2x zoom", "5x zoom", "10x zoom"],
                           ["Real Adidas", A["2x"][0], A["5x"][0], f"**{A['10x'][0]}**"],
                           ["Fake Adidas", A["2x"][1], A["5x"][1], f"**{A['10x'][1]}**"]], [1.9, 1.3, 1.3, 1.3],
      size=16, rowh=0.55, first_bold=True)
text(sl, 0.6, 3.35, 5.8, 3.5, [
    "• Value = % of photos of that class labelled correctly",
    "• **10x is best** for both classes: 507 real and 514 fake photos",
    "• 5x beats 2x: many more fakes recognised",
    f"• **10x:** precision {100 * a10['metrics']['precision']:.1f}%, F1 {100 * a10['metrics']['f1']:.2f}%",
    f"• Hardest case: fake Adidas at 2x ({A['2x'][1]})"], size=16, space=8)
picture(sl, FIG / "final_adidas.png", 6.7, 1.35, 6.05, 5.5)

# 23 Results Jockey -------------------------------------------------------------------------------------------------------
mj = MET["jockey"]
sl = slide("Results: Phase 4, Real versus Fake Jockey", S, 35,
           f"For Jockey, the 10x zoom level stands out: real Jockey reaches {J['10x'][0]} and fake Jockey {J['10x'][1]}, with "
           f"an AUC of {mj['10x']['auc']:.2f}. At 3x the classifier leans towards fake, finding {J['3x'][1]} of fake socks but "
           f"only {J['3x'][0]} of real ones, and 6x is the hardest level. Most wrong decisions come from the 3x and 6x photos, "
           f"where the difference in the knit is only a few pixels wide. Over all zoom levels the balanced accuracy is "
           f"{mj['all']['bal']:.1f} percent.")
table(sl, 0.6, 1.45, 6.0, [["Class", "3x zoom", "6x zoom", "10x zoom"],
                           ["Real Jockey", J["3x"][0], J["6x"][0], f"**{J['10x'][0]}**"],
                           ["Fake Jockey", J["3x"][1], J["6x"][1], f"**{J['10x'][1]}**"]], [1.9, 1.35, 1.35, 1.4],
      size=16, rowh=0.55, first_bold=True)
err_low = sum(mj[z]["fp"] + mj[z]["fn"] for z in ("3x", "6x")); err_all = mj["all"]["fp"] + mj["all"]["fn"]
text(sl, 0.6, 3.35, 6.0, 3.5, [
    f"• **10x stands out:** AUC {mj['10x']['auc']:.2f} ({mj['6x']['auc']:.2f} at 6x)",
    f"• At 3x the classifier leans towards fake (recall {J['3x'][1]}, specificity {J['3x'][0]})",
    f"• {err_low} of {err_all} wrong decisions come from 3x and 6x photos",
    f"• All zoom levels: balanced accuracy {mj['all']['bal']:.1f}%, F1 {mj['all']['f1']:.1f}%"], size=16, space=8)
picture(sl, FIG / "final_jockey.png", 6.85, 1.35, 5.9, 5.5)

# 24 Examples of correct and wrong decisions ---------------------------------------------------------------------------------
sl = slide("Results: What the System Gets Right and Wrong", S, 30,
           "Here are real photos with the system's decisions; blue frames are real socks and orange frames are fake. For "
           "Adidas, real socks with a clearly visible logo are recognised with high confidence. The wrongly classified real "
           "photos show plain fabric without the logo, while the wrongly classified fake photos show the logo, which the "
           "model seems to associate with real socks. For Jockey at 10x, the fake socks show a coarse, regular zig-zag knit "
           "that the system recognises almost with certainty, while the real socks show a flatter, diagonal knit. Most "
           "Jockey errors come from 3x and 6x photos, where the knit difference is only a few pixels wide.")
for k, (fig, head, note, col) in enumerate((
        ("examples_adidas.png", "Adidas (2x, 5x)", "Logo visible → called real; plain fabric → called fake", BLUE),
        ("examples_jockey.png", "Jockey (3x, 6x, 10x)", "10x: coarse zig-zag knit of fakes found almost surely", ORANGE))):
    x = 0.6 + k * 6.2
    text(sl, x, 1.3, 5.9, 0.4, head, size=17, color=NAVY, bold=True)
    picture(sl, FIG / fig, x, 1.7, 5.9, 4.75)
    text(sl, x, 6.5, 5.9, 0.4, note, size=13, color=col, bold=True, align=PP_ALIGN.CENTER)

# 25 Precision and recall ---------------------------------------------------------------------------------------------------
am = a10["metrics"]
sl = slide("Results: Precision and Recall", S, 30,
           "This slide adds precision and recall, with fake as the positive class. Recall is the share of fake socks that we "
           "catch, and precision is the share of our fake verdicts that are really fake. The 10x zoom level is strongest for "
           f"both products: Adidas at 10x reaches {100 * am['precision']:.1f} percent precision, {100 * am['recall']:.2f} "
           f"percent recall and an F1-score of {100 * am['f1']:.2f} percent, and Jockey at 10x 89.1 percent precision and "
           "94.3 percent recall. Adidas at 5x is balanced at 75.7 percent for both, and Jockey at 6x is the weakest level, "
           "which matches the accuracy tables.")
prow = [["Product and zoom", "Photos", "Precision", "Recall (fake)", "Specificity (real)", "F1-score"]]
for b, z in (("adidas", "2x"), ("adidas", "5x"), ("adidas", "10x"), ("jockey", "3x"), ("jockey", "6x"), ("jockey", "10x")):
    if (b, z) == ("adidas", "10x"):
        n = a10["photos"]["real"] + a10["photos"]["fake"]
        prow.append(["Adidas 10x", f"{n:,}", f"{100 * am['precision']:.1f}%", f"{100 * am['recall']:.2f}%",
                     f"{100 * am['specificity']:.2f}%", f"{100 * am['f1']:.2f}%"])
        continue
    m = MET[b][z]
    prow.append([f"{b.capitalize()} {z}", f"{m['n']:,}", f"{m['prec']:.1f}%", f"{m['rec']:.1f}%", f"{m['spec']:.1f}%",
                 f"{m['f1']:.1f}%"])
table(sl, 0.6, 1.4, 6.5, prow, [1.75, 0.85, 1.0, 1.0, 1.05, 0.85], size=13, rowh=0.5, first_bold=True)
text(sl, 0.6, 5.0, 6.5, 1.9, [
    "• Fake is the positive class",
    "• **Precision:** of the photos called fake, how many are fake",
    "• **Recall:** of the fake photos, how many we catch",
    f"• **10x is strongest:** Adidas F1 {100 * am['f1']:.2f}%, Jockey recall 94.3%"], size=15, space=5)
bar_chart(sl, 7.3, 1.3, 5.45, 5.6, [n for n, *_ in prow[1:]],
          [(lab, [float(r[k].rstrip("%")) for r in prow[1:]]) for lab, k in (("Precision", 2), ("Recall", 3), ("F1-score", 5))],
          [NAVY, ORANGE, GREEN], fmt="0", size=12)

# 26 Observations (visual) -----------------------------------------------------------------------------------------------
sl = slide("Our Observations", S, 35,
           "These are our main observations. Microstructure carries real information, as Phase 1 showed with 94.17 percent. "
           "Lighting and blur matter, and exposure correction with retraining recovers the accuracy. Looking at several "
           "scales works better than one. The logo helps Adidas at low zoom, but 10x is best for both products. Jockey, "
           "without a logo, depends on fine texture. These features are unlocked by modern smartphones: a recent phone "
           "offers a much better 10x zoom than an older-generation phone. And DINOv2 features with a simple classifier were "
           "more dependable than ConvNeXt and the fully fine-tuned networks.")
obs = [("Microstructure carries information", "Phase 1: age told from the surface with 94.17%", BLUE),
       ("Light and blur matter", "CoTF retraining: 92.56% → 95.15%; albedo fails", ORANGE),
       ("Several scales beat one", "Global view + close-up crops beat either alone", BLUE),
       ("Zoom matters", f"10x best: Adidas {A['10x'][0]} / {A['10x'][1]}, Jockey {J['10x'][0]} / {J['10x'][1]}", ORANGE),
       ("Jockey needs fine texture", f"No logo: real Jockey at 6x only {J['6x'][0]}", BLUE),
       ("Modern smartphones unlock it", "A recent phone's 10x zoom far beats an older phone's", ORANGE),
       ("DINOv2 is most dependable", "Ahead of ConvNeXt and fine-tuned networks", BLUE)]
for i, (h, b, col) in enumerate(obs):
    row, colm = divmod(i, 2)
    if i == 6:
        x, y = 3.67, 1.35 + 3 * 1.38
    else:
        x, y = 0.6 + colm * 6.15, 1.35 + row * 1.38
    rect(sl, x, y, 5.95, 1.22, LIGHT if (row + colm) % 2 == 0 else WHITE, LINE)
    rect(sl, x + 0.18, y + 0.26, 0.7, 0.7, col, shape=MSO_SHAPE.OVAL)
    text(sl, x + 0.18, y + 0.33, 0.7, 0.55, str(i + 1), size=20, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    text(sl, x + 1.05, y + 0.12, 4.8, 0.45, h, size=17, color=NAVY, bold=True)
    text(sl, x + 1.05, y + 0.6, 4.8, 0.55, b, size=14, color=INK)

# 27 Divider: Conclusion -------------------------------------------------------------------------------------------------
divider("Conclusion", 6, S, "To close, our conclusions and future directions.",
        photos=[(SAMPLES / "adidas" / "real_5x.jpg", BLUE), (SAMPLES / "adidas" / "fake_5x.jpg", ORANGE)],
        caption="Real (blue) and fake (orange) Adidas at 5x zoom")

# 28 Conclusion and future ------------------------------------------------------------------------------------------------
sl = slide("Conclusion and Future Directions", S, 35,
           f"To conclude: ordinary smartphone photographs can tell real products from counterfeits by looking at their "
           f"microstructure at several scales. Our system reaches up to {A['10x'][1]} for Adidas and {J['10x'][1]} for "
           f"Jockey, with 10x as the most reliable zoom level for both products. Exposure correction makes the approach "
           f"more robust to light, and the whole method runs as a simple local web application. Unlike tag or signature "
           f"systems such as Ennoventure, it reads the product itself. In future we want more items, phones and lighting, "
           f"more brands, a model that runs on the phone, a combined decision over several zoom levels, and automatic "
           f"rejection of blurred photos.")
rect(sl, 0.6, 1.4, 6.0, 5.4, LIGHT)
text(sl, 0.8, 1.5, 5.6, 0.5, "Conclusion", size=20, color=NAVY, bold=True)
text(sl, 0.8, 2.05, 5.6, 4.7, [
    "• Ordinary phone photos can tell **real from fake** by their microstructure at several scales",
    f"• Up to **{A['10x'][1]}** for Adidas and **{J['10x'][1]}** for Jockey; **10x** is most reliable",
    "• Exposure correction with retraining makes the approach robust to light",
    "• Reads the product itself, unlike tags and printed signatures",
    "• Runs as a simple **local web application**"], size=16, space=10)
rect(sl, 6.85, 1.4, 5.9, 5.4, WHITE, BLUE, 1.5)
text(sl, 7.05, 1.5, 5.5, 0.5, "Future directions", size=20, color=BLUE, bold=True)
text(sl, 7.05, 2.05, 5.5, 4.7, [
    "• More items per class, several sessions", "• More phones and lighting, including daylight and flash",
    "• More brands and products: shoes, labels, accessories", "• Model on the phone; guide zoom and focus",
    "• Combine 3x, 6x and 10x into one decision", "• Reject blurred photos; flag uncertain results"], size=16, space=10)

# 29 References ------------------------------------------------------------------------------------------------------------
sl = slide("References", S, 10,
           "These are the main references used in this presentation, in the same style as our report; the full list is in "
           "the report. Thank you for listening. We are happy to take your questions.")
refs = [
    "[1] OECD/EUIPO, Mapping Global Trade in Fakes 2025: Global Trends and Enforcement Challenges. Paris: OECD Publishing, 2025.",
    "[2] EUIPO, Economic impact of counterfeiting in the clothing, cosmetics and toy sectors in the EU, Jan. 2024.",
    "[3] ASPA and CRISIL, State of Counterfeiting in India 2025, Authentication Solution Providers' Association, Mar. 2026.",
    "[4] GSMA, The State of Mobile Internet Connectivity 2025, GSMA Intelligence, London, Sep. 2025.",
    "[5] Ennoventure Inc., \"Product authentication and brand protection.\" [Online]. Available: https://ennoventure.com/ "
    "(accessed 28/11/2026).",
    "[6] A. Sharma, V. Srinivasan, V. Kanchan, and L. Subramanian, \"The fake vs real goods problem: Microscopy and machine "
    "learning to the rescue,\" in Proc. 23rd ACM SIGKDD, 2017, pp. 2011–2019.",
    "[7] Entrupy Inc., \"Pricing.\" [Online]. Available: https://www.entrupy.com/pricing/",
    "[8] C.-W. Wong and M. Wu, \"Counterfeit detection based on unclonable feature of paper using mobile camera,\" IEEE Trans. "
    "Inf. Forensics Security, vol. 12, no. 8, pp. 1885–1899, 2017.",
    "[9] T. D. Pham et al., \"Deep learning-based fake-banknote detection for the visually impaired people using visible-light "
    "images captured by smartphone cameras,\" IEEE Access, vol. 8, pp. 63144–63161, 2020.",
    "[10] J. Peng, B. Zou, and C. Zhu, \"A two-stage deep learning framework for counterfeit luxury handbag detection in logo "
    "images,\" Signal, Image and Video Processing, vol. 17, no. 4, pp. 1439–1448, 2023.",
    "[11] M. Oquab et al., \"DINOv2: Learning robust visual features without supervision,\" Trans. Mach. Learn. Res., 2024.",
    "[12] Z. Liu et al., \"A ConvNet for the 2020s,\" in Proc. IEEE/CVF CVPR, 2022, pp. 11976–11986.",
    "[13] Z. Li et al., \"Real-time exposure correction via collaborative transformations and adaptive sampling,\" in Proc. "
    "IEEE/CVF CVPR, 2024.",
    "[14] C. Careaga and Y. Aksoy, \"Colorful diffuse intrinsic image decomposition in the wild,\" ACM Trans. Graph., vol. 43, "
    "no. 6, 2024."]
text(sl, 0.6, 1.3, 12.15, 5.7, refs, size=11.5, space=3)

# ============================================================================ save + notes document
OUT.mkdir(exist_ok=True)
prs.save(OUT / f"{NAME}.pptx")
total = sum(n[2] for n in NOTES)
print("slides", len(prs.slides), "total seconds", total)

from docx import Document  # noqa: E402
from docx.shared import Pt as DPt, RGBColor as DRGB  # noqa: E402

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = DPt(11)
doc.add_heading("Speaker Notes", 0)
doc.add_paragraph(f"{TITLE}\nRaghav Garg (2310110697) and Shashwat Rajan (2510111019)  ·  Advisor: Sumit Shekhar  ·  "
                  f"Panel 3  ·  {DATE}")
doc.add_heading("Timing plan", 1)
t = doc.add_table(rows=1, cols=4); t.style = "Light Grid Accent 1"
for c, h in zip(t.rows[0].cells, ("Slide", "Title", "Presenter", "Time")):
    c.text = h
for i, (ttl, who, secs, _) in enumerate(NOTES, 1):
    r = t.add_row().cells
    r[0].text, r[1].text, r[2].text, r[3].text = str(i), ttl, who, f"{secs} s"
r = t.add_row().cells
r[1].text, r[3].text = "Total", f"{total // 60} min {total % 60:02d} s"
per = {}
for _, who, secs, _ in NOTES:
    per[who] = per.get(who, 0) + secs
doc.add_paragraph("  ·  ".join(f"{w}: {s // 60} min {s % 60:02d} s" for w, s in per.items()))
doc.add_heading("Notes for each slide", 1)
for i, (ttl, who, secs, txt) in enumerate(NOTES, 1):
    doc.add_heading(f"Slide {i}: {ttl}", 2)
    p = doc.add_paragraph(); run = p.add_run(f"Presenter: {who}   ·   About {secs} seconds"); run.bold = True
    run.font.color.rgb = DRGB(0x2A, 0x78, 0xD6)
    doc.add_paragraph(txt.replace("[Click]", "[Click]"))
doc.save(OUT / f"{NAME}_SpeakerNotes.docx")
print("notes saved")
