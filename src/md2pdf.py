"""Converte un Markdown semplice in PDF.

Supporta: titoli #..###, paragrafi, elenchi, tabelle, **grassetto**, *corsivo*, `codice`,
immagini ![didascalia](percorso), formule su riga propria $$...$$ (mathtext di matplotlib),
riquadri "> testo" (righe consecutive), e \pagebreak.

Uso: python src/md2pdf.py docs/guida_dati.md docs/guida_dati.pdf
"""
import os
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONTS / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(FONTS / "ariali.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic")

ACCENT = colors.HexColor("#1f4e79")
FOOTER = os.environ.get("MD2PDF_FOOTER", "Guida alla letteratura – Progetto Tinto (Corta Atalaya)")
PAGINA = os.environ.get("MD2PDF_PAGE", "Pagina")
base = ParagraphStyle("base", fontName="Body", fontSize=10.5, leading=15, alignment=TA_LEFT)
S = {
    "h1": ParagraphStyle("h1", parent=base, fontName="Body-Bold", fontSize=20, leading=25,
                         textColor=ACCENT, spaceAfter=10),
    "h2": ParagraphStyle("h2", parent=base, fontName="Body-Bold", fontSize=14.5, leading=19,
                         textColor=ACCENT, spaceBefore=14, spaceAfter=6, keepWithNext=1),
    "h3": ParagraphStyle("h3", parent=base, fontName="Body-Bold", fontSize=12, leading=16,
                         spaceBefore=8, spaceAfter=4, keepWithNext=1),
    "p": ParagraphStyle("p", parent=base, spaceAfter=6),
    "caption": ParagraphStyle("caption", parent=base, fontName="Body-Italic", fontSize=9,
                              leading=12, textColor=colors.HexColor("#555555"), spaceAfter=4),
    "cell": ParagraphStyle("cell", parent=base, fontSize=9, leading=12),
    "cellh": ParagraphStyle("cellh", parent=base, fontSize=9, leading=12, fontName="Body-Bold",
                            textColor=colors.white),
}


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", text)
    text = re.sub(r"\^([^^\s]+?)\^", r"<super>\1</super>", text)
    text = re.sub(r"~([^~\s]+?)~", r"<sub>\1</sub>", text)
    return text


_EQ = {"n": 0}


def make_equation(tex: str, outdir: Path):
    """Rende una formula LaTeX (mathtext) in PNG e restituisce un'Image centrata."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["mathtext.fontset"] = "dejavuserif"
    outdir.mkdir(parents=True, exist_ok=True)
    _EQ["n"] += 1
    path = outdir / f"eq{_EQ['n']:02d}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=15)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    k = 1.0 if "\\frac" in tex else 0.8
    w, h = iw / 300 * 72 * k, ih / 300 * 72 * k
    im = Image(str(path), width=w, height=h)
    im.hAlign = "CENTER"
    return [Spacer(1, 3), im, Spacer(1, 7)]


def make_box(text_lines, width):
    paras = [Paragraph(inline(t), S["p"]) for t in text_lines]
    t = Table([[paras]], colWidths=[width])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef3f8")),
        ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return [Spacer(1, 2), t, Spacer(1, 8)]


def make_list(items, ordered):
    flow = [ListItem(Paragraph(inline(t), S["p"]), leftIndent=14) for t in items]
    kw = dict(bulletType="1", bulletFontName="Body") if ordered else dict(
        bulletType="bullet", start="•", bulletFontName="Body")
    return ListFlowable(flow, leftIndent=16, **kw)


def make_table(rows, width):
    data = [[Paragraph(inline(c), S["cellh" if i == 0 else "cell"]) for c in r]
            for i, r in enumerate(rows)]
    n = len(rows[0])
    lens = [max(min(len(r[j]) if j < len(r) else 0, 60), 6) for r in rows for j in range(n)]
    tot = [sum(lens[k] for k in range(j, len(lens), n)) for j in range(n)]
    ws = [width * x / sum(tot) for x in tot]
    t = Table(data, colWidths=ws, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0bec5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def convert(md_path: Path, pdf_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2.2 * cm,
                            rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                            title=md_path.stem)
    story, i = [], 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        img = re.match(r"^!\[(.*)\]\((.+)\)$", line)
        m = re.match(r"^(#{1,3}) (.*)", line)
        if line.strip() == "\\pagebreak":
            story.append(PageBreak())
            i += 1
        elif line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            story += make_equation(line[2:-2].strip(), md_path.parent / "figures" / "eq")
            i += 1
        elif line.startswith(">"):
            box = []
            while i < len(lines) and lines[i].startswith(">"):
                box.append(lines[i][1:].strip())
                i += 1
            paras, cur = [], []
            for b in box:
                if re.match(r"^(\d+\. |- )", b) and cur:
                    paras.append(" ".join(cur)); cur = []
                if b:
                    cur.append(b)
                elif cur:
                    paras.append(" ".join(cur)); cur = []
            if cur:
                paras.append(" ".join(cur))
            story += make_box(paras, doc.width)
        elif img:
            path = md_path.parent / img.group(2)
            from reportlab.lib.utils import ImageReader
            iw, ih = ImageReader(str(path)).getSize()
            w = doc.width
            h = w * ih / iw
            if h > 15.5 * cm:
                h, w = 15.5 * cm, 15.5 * cm * iw / ih
            story.append(KeepTogether([Spacer(1, 4), Image(str(path), width=w, height=h),
                                       Paragraph(inline(img.group(1)), S["caption"])]))
            i += 1
        elif m:
            story.append(Paragraph(inline(m.group(2)), S[f"h{len(m.group(1))}"]))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            story += [make_table(rows, doc.width), Spacer(1, 8)]
        elif re.match(r"^(- |\d+\. )", line):
            ordered = bool(re.match(r"^\d+\. ", line))
            items = []
            while i < len(lines) and re.match(r"^(- |\d+\. )", lines[i]):
                t = re.sub(r"^(- |\d+\. )", "", lines[i].rstrip())
                t = t.replace("[ ] ", "[  ]  ")
                items.append(t)
                i += 1
            story += [make_list(items, ordered), Spacer(1, 4)]
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(
                    r"^(#|\||- |\d+\. |!\[|>|\$\$|\\pagebreak)", lines[i]):
                para.append(lines[i].strip())
                i += 1
            story.append(Paragraph(inline(" ".join(para)), S["p"]))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Body", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"{PAGINA} {d.page}")
        canvas.drawString(2.2 * cm, 1.2 * cm, FOOTER)
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
