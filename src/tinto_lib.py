"""Libreria comune per il progetto Tinto (lettura dati, grandezze spettrali, metriche).

Dati: Tinto, Afifi et al. (2024), RODARE DOI 10.14278/rodare.2256, licenza CC BY 4.0.
I file sono "hypercloud" di hylite: PLY binari in cui ogni banda è un elemento separato
(una colonna di 3.242.964 valori uint16; riflettanza = valore / 65535, 0 = nessun dato).
"""
import re
from pathlib import Path

import numpy as np

CLASSI = ["saprolite", "chert", "sulphide", "shale", "purple_shale", "maficA", "maficB",
          "felsicA", "felsicB", "felsicC"]          # etichette 1..10 (0 = vegetazione)
CLASSI_BASE = ["saprolite", "chert", "sulphide", "shale", "mafic_volcanic", "felsic_volcanic"]
SENSORI = ["vnir", "swir", "lwir"]
TIPI = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
        "float": "f4", "double": "f8"}


# --------------------------------------------------------------------------- lettura
def leggi_ply(path):
    """Restituisce {nome_elemento: array} per un PLY binario little-endian (anche a colonne)."""
    path = Path(path)
    with open(path, "rb") as f:
        testa = b""
        while not testa.endswith(b"end_header\n"):
            testa += f.readline()
        inizio = f.tell()
    elementi = []  # (nome, n, [(prop, tipo)])
    for riga in testa.decode("ascii", "ignore").splitlines():
        p = riga.split()
        if not p:
            continue
        if p[0] == "element":
            elementi.append([p[1], int(p[2]), []])
        elif p[0] == "property":
            elementi[-1][2].append((p[-1], TIPI[p[1]]))
    out, off = {}, inizio
    for nome, n, props in elementi:
        dt = np.dtype([(pn, "<" + t) for pn, t in props])
        a = np.memmap(path, dtype=dt, mode="r", offset=off, shape=(n,))
        off += n * dt.itemsize
        out[nome] = a
    return out


def lunghezze_onda(ply):
    return np.array([float(k.replace("scalar_", "")) for k in ply if k.startswith("scalar_")])


def spettri(ply, scala=65535.0, dtype=np.float32):
    """Matrice (punti, bande) di riflettanza/emissività; 0 → NaN."""
    chiavi = [k for k in ply if k.startswith("scalar_")]
    S = np.empty((len(ply[chiavi[0]]), len(chiavi)), dtype)
    for j, k in enumerate(chiavi):
        v = np.asarray(ply[k][k]).astype(dtype)
        S[:, j] = v / scala
    S[S == 0] = np.nan
    return S


def etichette(cartella):
    """Coordinate, classe (0..10), maschere di addestramento/vegetazione e ombreggiatura."""
    L = leggi_ply(Path(cartella) / "labels_complete.ply")
    xyz = np.c_[L["vertices"]["x"], L["vertices"]["y"], L["vertices"]["z"]]
    nz = np.asarray(L["normals"]["z"], np.float32)
    g = lambda k: np.asarray(L["scalar_" + k]["scalar_" + k])
    B = leggi_ply(Path(cartella) / "labels_basic.ply")
    return dict(xyz=xyz, normale_z=nz, classe=g("class").astype(np.int16),
                classe_base=np.asarray(B["scalar_class"]["scalar_class"]).astype(np.int16),
                train=g("train_mask") > 0.5, veg=g("veg_mask") > 0.5,
                ombra=g("shading").astype(np.float32))


# --------------------------------------------------------------- grandezze spettrali
def rimozione_continuo(w, S, w0, w1, blocco=50000):
    """Spettro diviso per il suo inviluppo convesso nella finestra [w0, w1]."""
    k = (w >= w0) & (w <= w1)
    ww, Y = w[k], np.nan_to_num(S[:, k], nan=0.0)
    out = np.empty_like(Y)
    for s in range(0, len(Y), blocco):
        out[s:s + blocco] = _inviluppo_superiore_vett(ww, Y[s:s + blocco])
    with np.errstate(invalid="ignore", divide="ignore"):
        cr = Y / out
    return ww, np.nan_to_num(cr, nan=1.0, posinf=1.0, neginf=1.0)


def _inviluppo_superiore_vett(w, Y):
    """Inviluppo superiore spezzato: si parte dagli estremi e a ogni giro si aggiunge come
    ancora il punto più sopra la spezzata, finché nessun punto sta sopra (vettorizzato)."""
    hull = Y
    # approccio esatto ma vettorizzato: per ogni coppia di ancore successive si prende la
    # retta; si itera aggiungendo il punto più sopra la retta finché nessuno lo è.
    n = Y.shape[1]
    anc = np.zeros(Y.shape, bool)
    anc[:, 0] = anc[:, -1] = True
    for _ in range(25):
        # interpolazione lineare tra ancore
        idx = np.where(anc, np.arange(n), -1)
        sx = np.maximum.accumulate(idx, axis=1)
        idx2 = np.where(anc, np.arange(n), n)
        dx = np.minimum.accumulate(idx2[:, ::-1], axis=1)[:, ::-1]
        r = np.arange(len(Y))[:, None]
        ya, yb = Y[r, sx], Y[r, dx]
        wa, wb = w[sx], w[dx]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(wb > wa, (w[None, :] - wa) / (wb - wa), 0.0)
        hull = ya + t * (yb - ya)
        sopra = Y - hull
        sopra[anc] = 0
        m = sopra.max(axis=1)
        if (m <= 1e-9).all():
            break
        j = sopra.argmax(axis=1)
        ok = m > 1e-9
        anc[np.where(ok)[0], j[ok]] = True
    return np.maximum(hull, Y)


def minimo_assorbimento(ww, cr, a, b):
    """Profondità (1 - minimo) e posizione (interpolazione parabolica) dell'assorbenza tra a e b."""
    k = np.where((ww >= a) & (ww <= b))[0]
    sub = cr[:, k]
    j = sub.argmin(axis=1)
    prof = 1.0 - sub[np.arange(len(sub)), j]
    jj = np.clip(j, 1, len(k) - 2)
    y0 = sub[np.arange(len(sub)), jj - 1]
    y1 = sub[np.arange(len(sub)), jj]
    y2 = sub[np.arange(len(sub)), jj + 1]
    den = y0 - 2 * y1 + y2
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / den, 0.0)
    d = np.clip(d, -1, 1)
    passo = np.gradient(ww[k])[jj]
    pos = ww[k][jj] + d * passo
    return prof.astype(np.float32), pos.astype(np.float32)


def _banda(w, S, x, larg=15):
    k = np.abs(w - x) <= larg
    if not k.any():
        k = np.abs(w - x) == np.abs(w - x).min()
    return np.nanmean(S[:, k], axis=1)


def grandezze_vnir(w, S):
    r550, r650, r750 = _banda(w, S, 550), _banda(w, S, 650), _banda(w, S, 750)
    rmax = np.nanmax(S[:, w > 840], axis=1)
    rmin = np.nanmin(S[:, (w > 840) & (w < 920)], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = dict(vnir_albedo=np.nanmean(S, axis=1),
                 vnir_ferrico_650_550=r650 / r550,          # pendenza rossa: ossidi di Fe3+
                 vnir_750_650=r750 / r650,
                 vnir_prof_900=1 - rmin / np.maximum(r750, rmax),  # campo cristallino del Fe3+
                 vnir_pend_blu=_banda(w, S, 480) / r550)
    return {k: np.nan_to_num(v.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k, v in f.items()}


def grandezze_swir(w, S):
    ww, cr = rimozione_continuo(w, S, 2080, 2420)
    f = {}
    for nome, a, b in [("aloh", 2150, 2228), ("feoh", 2228, 2290), ("mgoh", 2290, 2380)]:
        p, x = minimo_assorbimento(ww, cr, a, b)
        f[f"swir_prof_{nome}"], f[f"swir_pos_{nome}"] = p, x
    p, x = minimo_assorbimento(ww, cr, 2080, 2420)
    f["swir_prof_principale"], f["swir_pos_principale"] = p, x
    with np.errstate(invalid="ignore", divide="ignore"):
        f["swir_albedo"] = np.nanmean(S, axis=1)
        f["swir_ferroso_1250_1050"] = _banda(w, S, 1250) / _banda(w, S, 1050)  # Fe2+ ampio
        f["swir_2160_2200"] = _banda(w, S, 2165, 8) / _banda(w, S, 2205, 8)    # caolinite/alunite vs mica
    return {k: np.nan_to_num(v.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k, v in f.items()}


def grandezze_lwir(w, S):
    ww, cr = rimozione_continuo(w, S, 7900, 11500)
    f = {}
    p, x = minimo_assorbimento(ww, cr, 8000, 11000)      # reststrahlen Si-O
    f["lwir_prof_sio"], f["lwir_pos_sio"] = p, x
    p, x = minimo_assorbimento(ww, cr, 8000, 9400)       # quarzo / rocce felsiche
    f["lwir_prof_felsico"], f["lwir_pos_felsico"] = p, x
    p, x = minimo_assorbimento(ww, cr, 9400, 11000)      # feldspati / mafiche
    f["lwir_prof_mafico"], f["lwir_pos_mafico"] = p, x
    with np.errstate(invalid="ignore", divide="ignore"):
        f["lwir_emiss_media"] = np.nanmean(S, axis=1)
        f["lwir_quarzo_86_91"] = _banda(w, S, 8600, 60) / _banda(w, S, 9100, 60)
        f["lwir_93_105"] = _banda(w, S, 9300, 80) / _banda(w, S, 10500, 80)
    return {k: np.nan_to_num(v.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k, v in f.items()}


GRANDEZZE = {"vnir": grandezze_vnir, "swir": grandezze_swir, "lwir": grandezze_lwir}


def forma_spettrale(S):
    """Spettro diviso per la sua media (toglie l'ombreggiatura) e in logaritmo."""
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(S, axis=1, keepdims=True)
        F = np.log(np.clip(S / m, 1e-3, None))
    return np.nan_to_num(F, nan=0.0).astype(np.float32)


# ----------------------------------------------------------------------- metriche
def metriche(y, p, n_classi=10):
    """OA, accuratezza bilanciata, F1 macro, mIoU, kappa, F1 e IoU per classe (classi 1..n)."""
    C = np.zeros((n_classi, n_classi), np.int64)
    np.add.at(C, (y - 1, p - 1), 1)
    tp = np.diag(C).astype(float)
    fp, fn = C.sum(0) - tp, C.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        rec = tp / (tp + fn)
    n = C.sum()
    oa = tp.sum() / n
    pe = (C.sum(0) * C.sum(1)).sum() / n ** 2
    return dict(OA=oa, bAcc=np.nanmean(rec), mF1=np.nanmean(f1), mIoU=np.nanmean(iou),
                kappa=(oa - pe) / (1 - pe), F1=f1, IoU=iou, confusione=C)


def blocchi(xyz, lato=10.0):
    """Indice di blocco spaziale (quadrati di 'lato' metri in pianta) per il bootstrap."""
    q = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / lato).astype(np.int64)
    _, b = np.unique(q[:, 0] * 100000 + q[:, 1], return_inverse=True)
    return b


def bootstrap_blocchi(y, p, b, n=300, seed=0, n_classi=10):
    """Intervallo al 95% di OA, F1 macro e mIoU ricampionando blocchi spaziali interi."""
    rng = np.random.default_rng(seed)
    nb = b.max() + 1
    # matrici di confusione per blocco, poi somma dei blocchi estratti
    Cb = np.zeros((nb, n_classi, n_classi), np.int64)
    np.add.at(Cb, (b, y - 1, p - 1), 1)
    out = {"OA": [], "mF1": [], "mIoU": []}
    for _ in range(n):
        C = Cb[rng.integers(0, nb, nb)].sum(0)
        tp = np.diag(C).astype(float)
        fp, fn = C.sum(0) - tp, C.sum(1) - tp
        with np.errstate(invalid="ignore", divide="ignore"):
            out["OA"].append(tp.sum() / C.sum())
            out["mF1"].append(np.nanmean(2 * tp / (2 * tp + fp + fn)))
            out["mIoU"].append(np.nanmean(tp / (tp + fp + fn)))
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in out.items()}
