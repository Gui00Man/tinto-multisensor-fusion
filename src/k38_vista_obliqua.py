"""Figura di confronto visivo nella stessa vista obliqua di Rizaldy et al. 2024 (Fig. 6).

Uso: python src/k38_vista_obliqua.py prova   -> foglio di prova con diverse elevazioni/rotazioni
     python src/k38_vista_obliqua.py         -> figura finale docs/paper2/figures/f12_oblique_comparison.png
I pannelli di Rizaldy sono ritagli (h, i) della loro Fig. 6, CC BY 4.0 (modifica: ritaglio).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
LOOKUP = np.array([[226, 175, 165], [222, 150, 200], [209, 109, 106], [190, 190, 190], [178, 167, 211],
                   [150, 200, 140], [50, 160, 50], [120, 200, 220], [240, 180, 90], [235, 210, 170]]) / 255
NOMI = ["Saprolite", "Chert", "Sulphide", "Shale", "Purple shale", "Mafic A", "Mafic B",
        "Felsic A", "Felsic B", "Felsic C"]
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz = M["xyz"][TE].astype(np.float64)
xyz -= xyz.mean(0)
yt = M["classe"][TE].astype(int)
pf = np.load(R / "risultati/k32_principale.npy").astype(np.float32).argmax(1) + 1
sub = np.random.default_rng(0).choice(len(TE), 600000, replace=False)


def proietta(e_deg, rot_deg):
    e, r = np.radians(e_deg), np.radians(rot_deg)
    x, y, z = xyz[sub].T
    x, y = x * np.cos(r) - y * np.sin(r), x * np.sin(r) + y * np.cos(r)
    sx, sy = x, y * np.sin(e) + z * np.cos(e)
    vicino = -y * np.cos(e) + z * np.sin(e)
    o = np.argsort(vicino)  # i lontani prima
    return sx[o], sy[o], sub[o]


def pannello(ax, sx, sy, idx, colori, s=0.25):
    ax.scatter(sx, sy, c=colori[idx], s=s, lw=0, rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")


Rz = Image.open(R / "docs/letteratura/figure/rizaldy2024_remotesensing_fig06.png")
riz_h = Rz.crop((140, 395, 410, 578))
riz_i = Rz.crop((415, 395, 685, 578))
from PIL import ImageDraw
for _c in (riz_h, riz_i):  # toglie le lettere dei pannelli originali rimaste nel ritaglio
    _d = ImageDraw.Draw(_c)
    _d.rectangle((0, 145, 26, 183), fill="white")
    _d.rectangle((232, 145, 270, 183), fill="white")
col_gt, col_pr = LOOKUP[yt - 1], LOOKUP[pf - 1]

if len(sys.argv) > 1 and sys.argv[1] == "prova":
    prove = [(75, -6), (70, -12), (65, -18), (75, -15), (80, -10), (70, -5)]
    fig, ax = plt.subplots(2, 4, figsize=(16, 6))
    ax[0, 0].imshow(riz_i); ax[0, 0].set_title("Rizaldy (i) GT"); ax[0, 0].axis("off")
    ax[1, 0].imshow(riz_h); ax[1, 0].set_title("Rizaldy (h)"); ax[1, 0].axis("off")
    for a, (e, r) in zip(ax[:, 1:].ravel(), prove):
        sx, sy, idx = proietta(e, r)
        pannello(a, sx, sy, idx, col_gt, 0.1)
        a.set_title(f"elev {e}, rot {r}")
    fig.savefig("risultati/obliqua_prova.png", dpi=110)
    sys.exit()

E, ROT = float(sys.argv[2]) if len(sys.argv) > 2 else 50, float(sys.argv[3]) if len(sys.argv) > 3 else 0
sx, sy, idx = proietta(E, ROT)
ok = (pf == yt).astype(int)
col_err = np.array([[0.84, 0.27, 0.24], [0.85, 0.85, 0.85]])
fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.9), gridspec_kw=dict(wspace=0.02, hspace=0.12))
ax[0, 0].imshow(riz_i); ax[0, 0].axis("off")
ax[0, 0].set_title("(a) Ground truth, from [2]", fontsize=8.5)
ax[0, 1].imshow(riz_h); ax[0, 1].axis("off")
ax[0, 1].set_title("(b) Rizaldy et al. [2], OA 76.2 %", fontsize=8.5)
ax[0, 2].axis("off")
pannello(ax[1, 0], sx, sy, idx, col_gt)
ax[1, 0].set_title("(c) Ground truth, test points", fontsize=8.5)
pannello(ax[1, 1], sx, sy, idx, col_pr)
ax[1, 1].set_title(f"(d) This study, OA {100 * (pf == yt).mean():.1f} %", fontsize=8.5)
pannello(ax[1, 2], sx, sy, idx, col_err[ok])
ax[1, 2].set_title("(e) This study, errors (red)", fontsize=8.5)
h = [plt.Line2D([], [], marker="s", ls="", color=LOOKUP[j], ms=6) for j in range(10)]
ax[0, 2].legend(h, NOMI, loc="center", frameon=False, fontsize=7.5, ncol=2, handletextpad=0.3, columnspacing=1.0)
fig.savefig(R / "docs/paper2/figures/f12_oblique_comparison.png", dpi=300, bbox_inches="tight")
print("fatto")
