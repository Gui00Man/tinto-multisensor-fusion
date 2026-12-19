"""Schema della catena di elaborazione: dalle misure grezze alla hypercloud (figura g7 della guida)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs/letteratura/figure/g7_catena_elaborazione.png"
TESTO, TESTO2 = "#191919", "#555555"
COL = {"foto": ("#eef3fb", "#257de0"), "iper": ("#fdf0e6", "#f47230"), "lwir": ("#eef7ea", "#3c8a2e"),
       "fine": ("#f3eefa", "#6b4c9a")}

fig, ax = plt.subplots(figsize=(14, 7.2))
ax.set_xlim(0, 14.2)
ax.set_ylim(0.4, 7.0)
ax.axis("off")


def box(x, y, w, h, titolo, sotto, tipo):
    f, e = COL[tipo]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=f, ec=e, lw=1.4))
    ax.text(x + w / 2, y + h - 0.2, titolo, ha="center", va="top", fontsize=9, fontweight="bold", color=TESTO)
    dy = 0.5 if "\n" not in titolo else 0.72
    ax.text(x + w / 2, y + h - dy, sotto, ha="center", va="top", fontsize=7.6, color=TESTO2, linespacing=1.3)


def freccia(x0, y0, x1, y1, col="#888888"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=col))


W, H = 2.15, 1.5
righe = [
    (5.1, "foto", "Fotogrammetria\n(geometria + colore)", [
        ("Acquisizione", "488 foto RGB\nsovrapposte\n(Nikon D850)"),
        ("Structure from Motion", "punti omologhi tra foto\n→ pose delle camere\n+ nuvola sparsa"),
        ("Multi-View Stereo", "densificazione\n→ milioni di punti\nXYZ + RGB"),
        ("Georeferenziazione", "scala e coordinate\n(GNSS / punti\ndi controllo)")]),
    (3.2, "iper", "VNIR e SWIR\n(riflettanza)", [
        ("Acquisizione", "camera iperspettrale\nsu treppiede\n(numeri digitali)"),
        ("Calibrazione\nradiometrica", "corrente di buio,\ncoefficienti di lab.\n→ radianza"),
        ("Correzione\natmosferica", "pannelli di riferimento\no modelli fisici\n→ riflettanza"),
        ("Retroproiezione", "ogni punto 3D riceve\nlo spettro del pixel\nche lo \"vede\"")]),
    (1.3, "lwir", "LWIR\n(emissività)", [
        ("Acquisizione", "camera FTIR da aereo\n7,7–11,8 µm\n(agosto 2020)"),
        ("Calibrazione +\nortorettifica", "radianza al sensore;\nDEM lidar 2,5 m,\nmosaico a 1,2 m"),
        ("Atmosfera +\ntemperatura", "compensazione in-scena;\nseparazione\ntemperatura/emissività"),
        ("Proiezione\nsulla nuvola", "ogni punto riceve\nl'emissività del\npixel del mosaico")]),
]
for y, tipo, nome, passi in righe:
    ax.text(0.05, y + H / 2, nome, ha="left", va="center", fontsize=9, fontweight="bold", color=COL[tipo][1])
    for k, (t, s) in enumerate(passi):
        x = 2.1 + k * (W + 0.3)
        box(x, y, W, H, t, s, tipo)
        if k:
            freccia(x - 0.3, y + H / 2, x - 0.02, y + H / 2)
xf = 2.1 + 4 * (W + 0.3) + 0.25
box(xf, 2.4, 1.9, 3.0, "Hypercloud", "3,24 milioni di punti\n\nXYZ, RGB, normale,\nombreggiatura\n\n+ 51 bande VNIR\n+ 141 bande SWIR\n+ 126 bande LWIR\n\n+ etichetta", "fine")
for y, tipo, _, _ in righe:
    freccia(2.1 + 3 * (W + 0.3) + W + 0.02, y + H / 2, xf - 0.02, 3.9, COL[tipo][1])
ax.text(0.05, 6.95, "Dalla misura al dato: le tre catene di elaborazione che producono la hypercloud di Tinto",
        fontsize=10.5, color=TESTO, va="top")
ax.text(0.05, 1.05, "Le due righe iperspettrali usano la geometria della riga in alto: la nuvola fotogrammetrica fa da "
        "\"supporto\" su cui si proiettano gli spettri.", fontsize=8.2, color=TESTO2, va="top")
fig.savefig(OUT, dpi=170, bbox_inches="tight")
print(OUT.name)
