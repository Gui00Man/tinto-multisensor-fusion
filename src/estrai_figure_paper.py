"""Estrae le figure dai PDF dei paper (ritaglio della zona sopra la didascalia, senza modifiche)."""
import re
import sys
from pathlib import Path

import pymupdf

R = Path(__file__).resolve().parents[1] / "docs/letteratura"
SCELTE = {  # file -> numeri di figura da estrarre
    "tinto_afifi2024_arxiv": [1, 2, 3, 4, 6],
    "rizaldy2024_remotesensing": [1, 2, 3, 4, 6, 10],
    "wu2026_mgdc_remotesensing": [1, 2, 3],
    "rizaldy2024_isprs_attention": [1, 2],
}


def zona_figura(pagina, cap_rect, altri_cap):
    sopra = [c for c in altri_cap if c.y1 <= cap_rect.y0 - 1]
    limite = max([c.y1 for c in sopra], default=0)
    rects = [pymupdf.Rect(i["bbox"]) for i in pagina.get_image_info()]
    rects += [d["rect"] for d in pagina.get_drawings() if d["rect"].width * d["rect"].height > 4]
    rects = [r for r in rects if r.y1 <= cap_rect.y0 + 3 and r.y0 >= limite - 3 and r.width > 2]
    # testo di etichette dentro la figura: blocchi tra il limite e la didascalia, stretti
    if not rects:
        return pymupdf.Rect(pagina.rect.x0 + 30, limite + 5, pagina.rect.x1 - 30, cap_rect.y0)
    u = rects[0]
    for r in rects[1:]:
        u |= r
    for b in pagina.get_text("blocks"):
        br = pymupdf.Rect(b[:4])
        if br.y0 >= u.y0 - 15 and br.y1 <= cap_rect.y0 + 1 and br.x0 >= u.x0 - 40 and br.x1 <= u.x1 + 40 and len(b[4]) < 120:
            u |= br
    return u + (-4, -4, 4, 4)


for nome, numeri in SCELTE.items():
    doc = pymupdf.open(R / f"pdf/{nome}.pdf")
    for i, p in enumerate(doc):
        caps = []
        for b in p.get_text("blocks"):
            t = b[4].strip().replace("\n", " ")
            m = re.match(r"^(Figure|Fig\.)\s*(\d+)[\.:]", t)
            if m:
                caps.append((int(m.group(2)), pymupdf.Rect(b[:4]), t))
        for n, rect, t in caps:
            if n in numeri:
                z = zona_figura(p, rect, [c[1] for c in caps if c[1] != rect]) & p.rect
                pix = p.get_pixmap(clip=z, dpi=200)
                out = R / f"figure/{nome}_fig{n:02d}.png"
                pix.save(out)
                print(out.name, f"pagina {i + 1}", tuple(round(v) for v in z), pix.width, pix.height)
