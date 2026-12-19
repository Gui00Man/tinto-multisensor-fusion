"""Kaggle, notebook 2 (GPU): i quattro esperimenti su Tinto.

Regole fissate PRIMA di guardare il test (nessuna scelta sui dati di prova):
- divisione ufficiale di Tinto (tre traverse per l'addestramento, il resto per la prova),
  etichette complete (10 classi), vegetazione esclusa;
- gradient boosting XGBoost su GPU: 600 alberi, profondità 8, passo 0,05, sottocampionamento
  0,8 di righe e colonne; pesi di classe proporzionali a (n / n_classe)^0,5;
- MLP: 4 strati da 256, dropout 0,2, AdamW, 30 epoche, stessi pesi di classe;
- metriche sull'intero insieme di prova: OA, accuratezza bilanciata, F1 macro, mIoU, kappa,
  F1 e IoU per classe; intervalli al 95% con bootstrap su blocchi spaziali di 10 m.

Esperimenti:
 E1/E2  per ogni sensore: (a) solo PCA dello spettro, (b) + grandezze spettrali, (c) + contesto
 E1     fusione VNIR+SWIR+LWIR (con e senza RGB), con contesto
 E2     MLP sugli spettri interi (come la linea di base dell'articolo) e sulla stessa tabella
 E4     dal sintetico al vero: addestramento su sintetico pulito / degradato / degradato+vero
"""
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb

# <<LIB>>

import glob
T0 = time.time()
SRC = sorted(glob.glob("/kaggle/input/**/meta.npz", recursive=True))[0].rsplit("/", 1)[0]
W = "/kaggle/working"
M = np.load(f"{SRC}/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
TR = train & ~veg & (classe > 0)
TE = test & ~veg & (classe > 0)
y = classe.astype(np.int64)
nomi = json.load(open(f"{SRC}/nomi_grandezze.json"))
print("addestramento", TR.sum(), "prova", TE.sum(), flush=True)
cnt = np.bincount(y[TR], minlength=11)[1:]
peso_classe = (cnt.sum() / cnt) ** 0.5
peso_classe /= peso_classe.mean()


def colonne(sensori, spettro=True, grandezze=True, contesto=True, rgb=False):
    scelte = []
    for i, n in enumerate(nomi):
        base, _, ctx = n.partition("@")
        s = base.split("_")[0]
        if s == "rgb":
            ok = rgb
        else:
            ok = s in sensori and ((spettro and "_pc" in base) or (grandezze and "_pc" not in base))
        if ok and (contesto or not ctx):
            scelte.append(i)
    return np.array(scelte)


X = {v: np.load(f"{SRC}/grandezze_{v}.npy") for v in ["real", "degr", "synth"]}   # ~2 GB ciascuna in RAM
XTR = {v: X[v][TR] for v in X}
XTE = {v: X[v][TE] for v in ["real", "degr"]}
print("tabelle caricate", {v: X[v].shape for v in X}, round(time.time() - T0), "s", flush=True)
del X
righe, previsioni = [], {}


def valuta(nome, p, extra=None):
    m = metriche(y[TE], p)
    ci = bootstrap_blocchi(y[TE], p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
             mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"])
    for k, c in enumerate(CLASSI):
        r[f"F1_{c}"] = m["F1"][k]
        r[f"IoU_{c}"] = m["IoU"][k]
    if extra:
        r.update(extra)
    righe.append(r)
    np.save(f"{W}/confusione_{len(righe):02d}.npy", m["confusione"])
    print(f"{nome:58s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}]  mF1 {m['mF1']:.3f}  "
          f"mIoU {m['mIoU']:.3f}  ({round(time.time() - T0)} s)", flush=True)
    pd.DataFrame(righe).to_csv(f"{W}/risultati.csv", index=False)


def xgb_fit_predict(Xtr, ytr, Xte, seed=0):
    w = peso_classe[ytr - 1]
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", device="cuda",
                            objective="multi:softprob", random_state=seed, max_bin=128)
    clf.fit(Xtr, ytr - 1, sample_weight=w)
    P = np.vstack([clf.predict_proba(Xte[s:s + 500000]) for s in range(0, len(Xte), 500000)])
    return P, clf


def esegui_xgb(nome, cols, var_tr="real", var_te="real", maschera_tr=None, extra=None):
    if isinstance(var_tr, tuple):  # unione di varianti
        Xtr = np.vstack([np.asarray(XTR[v][:, cols], np.float32) for v in var_tr])
        ytr = np.concatenate([y[TR] for _ in var_tr])
    else:
        Xtr = np.asarray(XTR[var_tr][:, cols], np.float32)
        ytr = y[TR]
    Xte = np.asarray(XTE[var_te][:, cols], np.float32)
    P, clf = xgb_fit_predict(Xtr, ytr, Xte)
    previsioni[nome] = P.astype(np.float16)
    valuta(nome, P.argmax(1) + 1, dict(modello="XGBoost", n_grandezze=len(cols), **(extra or {})))
    return clf


# -------------------------------------------------------------- E1-E2: sensori singoli
for s in SENSORI:
    esegui_xgb(f"{s.upper()} | spettro (PCA)", colonne([s], True, False, False), extra=dict(sensori=s, livello="spettro"))
    esegui_xgb(f"{s.upper()} | spettro + grandezze", colonne([s], True, True, False), extra=dict(sensori=s, livello="+grandezze"))
    esegui_xgb(f"{s.upper()} | spettro + grandezze + contesto", colonne([s]), extra=dict(sensori=s, livello="+contesto"))
    esegui_xgb(f"{s.upper()} | solo grandezze + contesto", colonne([s], False, True, True), extra=dict(sensori=s, livello="solo grandezze"))

# ------------------------------------------------------------------------- E1: fusione
esegui_xgb("FUSIONE VNIR+SWIR+LWIR | spettro + grandezze", colonne(SENSORI, True, True, False), extra=dict(sensori="tutti", livello="+grandezze"))
clf = esegui_xgb("FUSIONE VNIR+SWIR+LWIR | + contesto", colonne(SENSORI), extra=dict(sensori="tutti", livello="+contesto"))
cols_f = colonne(SENSORI)
imp = pd.Series(clf.feature_importances_, index=[nomi[i] for i in cols_f]).sort_values(ascending=False)
imp.to_csv(f"{W}/importanza_fusione.csv")
esegui_xgb("FUSIONE + RGB | + contesto", colonne(SENSORI, rgb=True), extra=dict(sensori="tutti+rgb", livello="+contesto"))
for coppia in [("vnir", "swir"), ("swir", "lwir"), ("vnir", "lwir")]:
    esegui_xgb(f"FUSIONE {'+'.join(c.upper() for c in coppia)} | + contesto", colonne(list(coppia)), extra=dict(sensori="+".join(coppia), livello="+contesto"))

# ------------------------------------------------------------- E4: dal sintetico al vero
cols_s = colonne(SENSORI)
esegui_xgb("SINTETICO PULITO -> vero | fusione + contesto", cols_s, var_tr="synth", extra=dict(sensori="tutti", livello="sintetico pulito"))
esegui_xgb("SINTETICO DEGRADATO -> vero | fusione + contesto", cols_s, var_tr="degr", extra=dict(sensori="tutti", livello="sintetico degradato"))
esegui_xgb("DEGRADATO + VERO -> vero | fusione + contesto", cols_s, var_tr=("degr", "real"), extra=dict(sensori="tutti", livello="degradato+vero"))
for s in SENSORI:
    esegui_xgb(f"SINTETICO DEGRADATO -> vero | {s.upper()}", colonne([s]), var_tr="degr", extra=dict(sensori=s, livello="sintetico degradato"))
# controllo: quanto è facile il sintetico su se stesso (come nell'articolo)
esegui_xgb("controllo: DEGRADATO -> DEGRADATO | fusione", cols_s, var_tr="degr", var_te="degr", extra=dict(sensori="tutti", livello="controllo sintetico"))


# ------------------------------------------------------------------------- E2: MLP
class MLP(nn.Module):
    def __init__(self, d, k=10):
        super().__init__()
        L = []
        for a, b in [(d, 256), (256, 256), (256, 256), (256, 256)]:
            L += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(0.2)]
        self.f = nn.Sequential(*L, nn.Linear(256, k))

    def forward(self, x):
        return self.f(x)


def esegui_mlp(nome, Xtr, Xte, extra=None, epoche=30, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device="cuda")
    yt = torch.tensor(y[TR] - 1, device="cuda")
    net = MLP(xt.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    passi = epoche * int(np.ceil(len(xt) / 1024))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=passi)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(peso_classe, dtype=torch.float32, device="cuda"))
    for _ in range(epoche):
        net.train()
        perm = torch.randperm(len(xt), device="cuda")
        for i in range(0, len(xt), 1024):
            b = perm[i:i + 1024]
            loss = lossf(net(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(Xte), 200000):
            xb = torch.tensor((Xte[s:s + 200000] - mu) / sd, dtype=torch.float32, device="cuda")
            out.append(torch.softmax(net(xb), 1).cpu().numpy())
    P = np.vstack(out)
    previsioni[nome] = P.astype(np.float16)
    valuta(nome, P.argmax(1) + 1, dict(modello="MLP", **(extra or {})))


for s in SENSORI:
    F = np.load(f"{SRC}/forma_{s}_real.npy", mmap_mode="r")
    esegui_mlp(f"MLP spettro intero | {s.upper()}", np.asarray(F[TR], np.float32), np.asarray(F[TE], np.float32),
               dict(sensori=s, livello="spettro intero"))
Ftr = np.hstack([np.asarray(np.load(f"{SRC}/forma_{s}_real.npy", mmap_mode="r")[TR], np.float32) for s in SENSORI])
Fte = np.hstack([np.asarray(np.load(f"{SRC}/forma_{s}_real.npy", mmap_mode="r")[TE], np.float32) for s in SENSORI])
esegui_mlp("MLP spettro intero | FUSIONE", Ftr, Fte, dict(sensori="tutti", livello="spettro intero"))
del Ftr, Fte
esegui_mlp("MLP tabella fusione + contesto", np.asarray(XTR["real"][:, cols_f], np.float32),
           np.asarray(XTE["real"][:, cols_f], np.float32), dict(sensori="tutti", livello="+contesto"))

# probabilità dei modelli che servono all'ensemble e alle figure
for k, f in [("FUSIONE + RGB | + contesto", "prob_xgb_fusione_rgb"), ("FUSIONE VNIR+SWIR+LWIR | + contesto", "prob_xgb_fusione"),
             ("SWIR | spettro + grandezze + contesto", "prob_xgb_swir"), ("SINTETICO DEGRADATO -> vero | fusione + contesto", "prob_xgb_sint_degr")]:
    np.save(f"{W}/{f}.npy", previsioni[k])
# salvataggi per figure e mappe
np.savez_compressed(f"{W}/previsioni.npz", indici_test=np.where(TE)[0].astype(np.int32),
                    **{f"p{i:02d}": v.argmax(1).astype(np.int8) + 1 for i, v in enumerate(previsioni.values())})
json.dump(list(previsioni.keys()), open(f"{W}/nomi_previsioni.json", "w"))
print("fatto in", round(time.time() - T0), "s")
