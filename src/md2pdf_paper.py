"""Markdown -> PDF in stile articolo scientifico (Times, testo giustificato, tabelle "booktabs").

Convenzioni del Markdown:
  # Titolo
  @@ riga centrata sotto il titolo (autore, affiliazione, data)
  > blocco abstract (righe consecutive; righe vuote "> " separano i paragrafi)
  ## 1. Sezione   /   ### 1.1 Sottosezione
  Table: didascalia            (riga subito prima di una tabella; la tabella viene numerata)
  | a | b |  con riga di allineamento  |:---|:---:|  (":---:" = centrato, "---:" = a destra)
  ![Figure N. didascalia](percorso){w=0.8}   (larghezza facoltativa, frazione della colonna)
  Dopo "## References" gli elenchi numerati diventano [1], [2], ...

Uso: python src/md2pdf_paper.py file.md file.pdf
Variabili d'ambiente: PAPER_HEAD_LEFT, PAPER_HEAD_RIGHT, PAPER_BANNER.
"""
import os
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

F = Path("C:/Windows/Fonts")
for nome, file in [("Serif", "times.ttf"), ("Serif-Bold", "timesbd.ttf"), ("Serif-Italic", "timesi.ttf"),
                   ("Serif-BoldItalic", "timesbi.ttf"), ("Sans", "arial.ttf"), ("Sans-Bold", "arialbd.ttf")]:
    pdfmetrics.registerFont(TTFont(nome, str(F / file)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                              boldItalic="Serif-BoldItalic")

NERO = colors.HexColor("#111111")
GRIGIO = colors.HexColor("#444444")
LINK = colors.HexColor("#1a4f8b")
base = ParagraphStyle("base", fontName="Serif", fontSize=10.5, leading=13.6, alignment=TA_JUSTIFY, textColor=NERO)
S = {
    "title": ParagraphStyle("title", parent=base, fontName="Serif-Bold", fontSize=17.5, leading=22,
                            alignment=TA_CENTER, spaceAfter=10),
    "meta": ParagraphStyle("meta", parent=base, fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=1),
    "abs": ParagraphStyle("abs", parent=base, fontSize=9.6, leading=12.4, spaceAfter=4),
    "h2": ParagraphStyle("h2", parent=base, fontName="Serif-Bold", fontSize=12, leading=15, alignment=TA_LEFT,
                         spaceBefore=12, spaceAfter=5, keepWithNext=1),
    "h3": ParagraphStyle("h3", parent=base, fontName="Serif-BoldItalic", fontSize=10.8, leading=14,
                         alignment=TA_LEFT, spaceBefore=7, spaceAfter=3, keepWithNext=1),
    "p": ParagraphStyle("p", parent=base, spaceAfter=5),
    "cap": ParagraphStyle("cap", parent=base, fontSize=9, leading=11.4, spaceAfter=2),
    "cell": ParagraphStyle("cell", parent=base, fontSize=8.8, leading=10.8, alignment=TA_LEFT),
    "ref": ParagraphStyle("ref", parent=base, fontSize=9, leading=11.4, alignment=TA_LEFT),
}
N = {"table": 0}


def inline(t: str) -> str:
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", t)
    t = re.sub(r"\^([^^\s]+?)\^", r"<super>\1</super>", t)
    t = re.sub(r"~([^~\s]+?)~", r"<sub>\1</sub>", t)
    t = re.sub(r"(https?://\S+?)([.,;)]?)(\s|$)", r"<link href='\1' color='#1a4f8b'>\1</link>\2\3", t)
    return t


def caption(text: str) -> str:
    """'Figure 3. testo' -> etichetta in grassetto."""
    m = re.match(r"^((?:Figure|Table)\s+\d+\.)\s*(.*)$", text)
    return f"<b>{inline(m.group(1))}</b> {inline(m.group(2))}" if m else inline(text)


def make_table(rows, align, width, cap):
    n = len(rows[0])
    al = {"c": TA_CENTER, "r": 2, "l": TA_LEFT}
    stili = [ParagraphStyle(f"c{j}", parent=S["cell"], alignment=al[align[j]]) for j in range(n)]
    data = []
    for i, r in enumerate(rows):
        r = r + [""] * (n - len(r))
        data.append([Paragraph(f"<b>{inline(c)}</b>" if i == 0 else inline(c), stili[j]) for j, c in enumerate(r)])
    lens = [[min(len(re.sub(r"\*", "", r[j])) if j < len(r) else 0, 70) for j in range(n)] for r in rows]
    tot = [max(sum(l[j] for l in lens), 8 * len(rows)) ** 1 for j in range(n)]
    ws = [width * x / sum(tot) for x in tot]
    t = Table(data, colWidths=ws, repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, NERO, 0),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, NERO, 0),
        ("LINEBELOW", (0, -1), (-1, -1), 1.1, NERO, 0),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, 0), 4), ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
    ]))
    flow = [Spacer(1, 4)]
    if cap is not None:
        N["table"] += 1
        flow.append(Paragraph(f"<b>Table {N['table']}.</b> {inline(cap)}", S["cap"]))
        flow.append(Spacer(1, 3))
    flow += [t, Spacer(1, 9)]
    return KeepTogether(flow) if len(rows) < 18 else flow


def convert(md: Path, pdf: Path):
    lines = md.read_text(encoding="utf-8-sig").splitlines()
    doc = SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
                            topMargin=2.3 * cm, bottomMargin=2.2 * cm, title=md.stem,
                            author=os.environ.get("PAPER_HEAD_RIGHT", ""))
    W = doc.width
    story, i, in_refs, cap_tab = [], 0, False, None
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        m = re.match(r"^(#{1,3}) (.*)", line)
        img = re.match(r"^!\[(.*)\]\((.+?)\)(\{w=([\d.]+)\})?$", line)
        if m:
            liv = len(m.group(1))
            if liv == 1:
                story.append(Paragraph(inline(m.group(2)), S["title"]))
            else:
                if liv == 2:
                    story.append(CondPageBreak(3 * cm))
                story.append(Paragraph(inline(m.group(2)), S[f"h{liv}"]))
                in_refs = liv == 2 and m.group(2).strip().lower() == "references"
            i += 1
        elif line.startswith("@@"):
            story.append(Paragraph(inline(line[2:].strip()), S["meta"]))
            i += 1
            if i < len(lines) and not lines[i].startswith("@@"):
                story.append(Spacer(1, 10))
        elif line.startswith(">"):
            paras, cur = [], []
            while i < len(lines) and lines[i].startswith(">"):
                b = lines[i][1:].strip()
                if b:
                    cur.append(b)
                elif cur:
                    paras.append(" ".join(cur)); cur = []
                i += 1
            if cur:
                paras.append(" ".join(cur))
            ps = [Paragraph(inline(p), S["abs"]) for p in paras]
            t = Table([[ps]], colWidths=[W - 1.6 * cm])
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.6, NERO, 0), ("LINEBELOW", (0, -1), (-1, -1), 0.6, NERO, 0),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                   ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
            story += [t, Spacer(1, 10)]
        elif line.startswith("Table:"):
            cap_tab = line[6:].strip()
            i += 1
        elif line.startswith("|"):
            rows, align = [], None
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-+:?", c) for c in cells):
                    align = ["c" if c.startswith(":") and c.endswith(":") else "r" if c.endswith(":") else "l"
                             for c in cells]
                else:
                    rows.append(cells)
                i += 1
            align = align or ["l"] * len(rows[0])
            fl = make_table(rows, align, W, cap_tab)
            story += fl if isinstance(fl, list) else [fl]
            cap_tab = None
        elif img:
            path = md.parent / img.group(2)
            iw, ih = ImageReader(str(path)).getSize()
            w = W * float(img.group(4) or 1)
            h = w * ih / iw
            if h > 14 * cm:
                h, w = 14 * cm, 14 * cm * iw / ih
            im = Image(str(path), width=w, height=h)
            im.hAlign = "CENTER"
            story.append(KeepTogether([Spacer(1, 5), im, Spacer(1, 3), Paragraph(caption(img.group(1)), S["cap"]),
                                       Spacer(1, 6)]))
            i += 1
        elif re.match(r"^(- |\d+\. )", line):
            ordered = bool(re.match(r"^\d+\. ", line))
            items = []
            while i < len(lines) and re.match(r"^(- |\d+\. )", lines[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i].rstrip()))
                i += 1
            if in_refs:
                for k, t in enumerate(items, 1):
                    story.append(Paragraph(f"[{k}]&nbsp;&nbsp;{inline(t)}",
                                           ParagraphStyle("r", parent=S["ref"], leftIndent=18, firstLineIndent=-18,
                                                          spaceAfter=3)))
            else:
                st = S["p"]
                flow = [ListItem(Paragraph(inline(t), st), leftIndent=14) for t in items]
                kw = dict(bulletType="1", bulletFontName="Serif", bulletFormat="%s.") if ordered else dict(
                    bulletType="bullet", start="•", bulletFontName="Serif")
                story += [ListFlowable(flow, leftIndent=16, **kw), Spacer(1, 3)]
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(
                    r"^(#|\||- |\d+\. |!\[|>|@@|Table:)", lines[i]):
                para.append(lines[i].strip())
                i += 1
            story.append(Paragraph(inline(" ".join(para)), S["p"]))

    sx, dx = os.environ.get("PAPER_HEAD_LEFT", ""), os.environ.get("PAPER_HEAD_RIGHT", "")
    banner = os.environ.get("PAPER_BANNER", "")

    def pagina(c, d):
        c.saveState()
        c.setFillColor(GRIGIO)
        if d.page == 1:
            if banner:
                c.setFont("Serif-Italic", 8.5)
                c.drawString(doc.leftMargin, A4[1] - 1.4 * cm, banner)
        else:
            c.setFont("Serif-Italic", 8.5)
            c.drawString(doc.leftMargin, A4[1] - 1.4 * cm, sx)
            c.drawRightString(A4[0] - doc.rightMargin, A4[1] - 1.4 * cm, dx)
            c.setStrokeColor(colors.HexColor("#999999"))
            c.setLineWidth(0.4)
            c.line(doc.leftMargin, A4[1] - 1.55 * cm, A4[0] - doc.rightMargin, A4[1] - 1.55 * cm)
        c.setFont("Serif", 9)
        c.drawCentredString(A4[0] / 2, 1.2 * cm, str(d.page))
        c.restoreState()

    doc.build(story, onFirstPage=pagina, onLaterPages=pagina)


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
