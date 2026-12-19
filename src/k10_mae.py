"""Kaggle, notebook 10 (GPU): pre-addestramento auto-supervisionato degli spettri + rifinitura.

Idea: il codificatore spettrale vede, senza etichette, tutti i 3,2 milioni di spettri della parete
(anche le zone lontane dai transetti) imparando a ricostruire bande nascoste (autoencoder mascherato).
Poi si rifinisce con la stessa identica ricetta del giro 2 di k6, così il confronto è pulito.

Regole fissate PRIMA di guardare il risultato:
- pre-addestramento: per ogni sensore si nascondono blocchi contigui di 8 bande fino a ~50 %,
  il flusso delle grandezze è spento con p = 0,5; perdita MSE sulle sole bande nascoste;
  25 epoche su tutti i punti, lotto 4096, AdamW 1e-3, coseno;
- rifinitura: IDENTICA al giro 2 di k6 (stesse pseudo-etichette: insegnante = media lisciata di
  XGB giro 1 e rete giro 1, prob >= 0,90, max 40 000 per classe, seme 2; semi 20 e 21; 15 epoche),
  con codificatori e fusione inizializzati dal pre-addestramento;
- modello principale: media (questa rete + XGB giro 2 di k6), lisciatura kNN16
  -> confronto diretto con il 78,6 % di k6 (stessa formula con la rete giro 2 non pre-addestrata).
"""
import glob
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

# <<LIB>>

PROVA = False
T0 = time.time()
torch.backends.cudnn.benchmark = True
dev = "cuda"


def trova(nome):
    return sorted(glob.glob(f"/kaggle/input/**/{nome}", recursive=True))[0]


K1 = trova("meta.npz").rsplit("/", 1)[0]
K6 = trova("prob_xgb_giro2.npy").rsplit("/", 1)[0]
OUT = "/kaggle/working"

M = np.load(f"{K1}/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float32)
N = len(xyz)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
assert np.array_equal(TE, np.load(trova("indici_test.npy")))
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso = peso / peso.mean()


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ------------------------------------------------------------------ ingressi su GPU
def standard(A, idx):
    A = np.asarray(A, np.float32)
    mu, sd = A[idx[::5]].mean(0), A[idx[::5]].std(0) + 1e-4
    return torch.tensor((A - mu) / sd, dtype=torch.float16).pin_memory()  # in RAM: la GPU ha solo 6 GB


SP = {s: standard(np.load(f"{K1}/forma_{s}_real.npy"), TR) for s in SENSORI}
nomi = json.load(open(f"{K1}/nomi_grandezze.json"))
base = [i for i, n in enumerate(nomi) if "@" not in n]
G = np.load(f"{K1}/grandezze_real.npy", mmap_mode="r")
GT = standard(np.c_[np.asarray(G[:, base], np.float32), M["normale_z"], xyz[:, 2]], TR)
del G
K = 32
_, V = cKDTree(xyz).query(xyz, k=K + 1, workers=-1)
VN = torch.tensor(V.astype(np.int32), device=dev)
del V
XYZ = torch.tensor(xyz, device=dev)
NZ = torch.tensor(M["normale_z"].astype(np.float32), device=dev)
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)
log("ingressi pronti", round(time.time() - T0), "s, memoria GPU",
    round(torch.cuda.memory_allocated() / 1e9, 2), "GB")


# ------------------------------------------------------------------ modello (come k3/k6)
class EncSpettro(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        def blk(a, b, k):
            return nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.GELU())
        self.c = nn.Sequential(blk(1, 32, 7), nn.MaxPool1d(2), blk(32, 64, 5), nn.MaxPool1d(2),
                               blk(64, 96, 3), nn.AdaptiveAvgPool1d(4))
        self.o = nn.Linear(384, d)

    def forward(self, x):
        return self.o(self.c(x[:, None]).flatten(1))


class Rete(nn.Module):
    def __init__(self, d=128, k=K):
        super().__init__()
        self.k = k
        self.enc = nn.ModuleDict({s: EncSpettro() for s in SENSORI})
        self.mt = nn.Sequential(nn.Linear(GT.shape[1], 128), nn.GELU(), nn.Linear(128, 64))
        self.fus = nn.Sequential(nn.Linear(64 * 4, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, d))
        strato = nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True,
                                            activation="gelu")
        self.tr = nn.TransformerEncoder(strato, 2, enable_nested_tensor=False)
        self.testa = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 10))
        self.aux = nn.Linear(d, 10)

    def codifica(self, idx, allena=False, spettri=None, tab=None):
        ic = idx.cpu()
        sp = spettri if spettri is not None else {s: SP[s][ic].to(dev, non_blocking=True).float() for s in SENSORI}
        tb = tab if tab is not None else GT[ic].to(dev, non_blocking=True).float()
        parti = [self.enc[s](sp[s]) for s in SENSORI] + [self.mt(tb)]
        if allena:
            spento = torch.rand(len(idx), 4, device=dev) < 0.15
            spento = spento & ~spento.all(1, keepdim=True)
            parti = [p * (~spento[:, j:j + 1]).float() for j, p in enumerate(parti)]
        return self.fus(torch.cat(parti, 1))

    def posizioni(self, c, nb, allena=False):
        rel = XYZ[nb] - XYZ[c][:, None]
        if allena:
            a = torch.rand(len(c), 1, device=dev) * 6.2832
            x, yv = rel[..., 0], rel[..., 1]
            rel = torch.stack([x * a.cos() - yv * a.sin(), x * a.sin() + yv * a.cos(), rel[..., 2]], -1)
        dist = rel.norm(dim=-1, keepdim=True)
        return torch.cat([rel / 0.5, dist / 0.5, NZ[nb][..., None]], -1)

    def forward(self, c, allena=False, emb=None):
        nb = VN[c][:, :self.k + 1].long()
        B = nb.shape
        h = self.codifica(nb.reshape(-1), allena).view(*B, -1) if emb is None else emb[nb].float()
        tok = self.tr(h + self.pos(self.posizioni(c, nb, allena)))
        return self.testa(tok[:, 0]), self.aux(h[:, 0])


# ------------------------------------------------------------------ 1) pre-addestramento mascherato
def maschera(x, quota=0.5, largh=8):
    n, b = x.shape
    nblk = int(np.ceil(b / largh))
    via = (torch.rand(n, nblk, device=dev) < quota).repeat_interleave(largh, 1)[:, :b]
    return x.masked_fill(via, 0.0), via


def preaddestra(epoche=25, lotto=4096):
    torch.manual_seed(0)
    net = Rete().to(dev)
    dec = nn.ModuleDict({s: nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, SP[s].shape[1]))
                         for s in SENSORI}).to(dev)
    par = list(net.enc.parameters()) + list(net.mt.parameters()) + list(net.fus.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(par, 1e-3, weight_decay=1e-2)
    passi_ep = N // lotto
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epoche * passi_ep, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    for ep in range(epoche):
        net.train()
        perm = torch.randperm(N, device=dev)
        tot = 0.0
        for i in range(passi_ep):
            idx = perm[i * lotto:(i + 1) * lotto]
            ic = idx.cpu()
            vero = {s: SP[s][ic].to(dev, non_blocking=True).float() for s in SENSORI}
            mascherati, vie = {}, {}
            for s in SENSORI:
                mascherati[s], vie[s] = maschera(vero[s])
            tb = GT[ic].to(dev).float() * (torch.rand(len(idx), 1, device=dev) > 0.5).float()
            with torch.autocast("cuda", dtype=torch.float16):
                h = net.codifica(idx, spettri=mascherati, tab=tb)
                loss = 0.0
                for s in SENSORI:
                    r = dec[s](h).float()
                    loss = loss + ((r - vero[s]) ** 2)[vie[s]].mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
            if PROVA and i == 20:
                break
        log(f"  pre-addestramento epoca {ep + 1}/{epoche} MSE bande nascoste {tot / (i + 1):.4f} "
            f"({round(time.time() - T0)} s)")
        if PROVA:
            break
    stato = {k: v for k, v in net.state_dict().items() if k.split(".")[0] in ("enc", "mt", "fus")}
    torch.save(stato, f"{OUT}/codificatore_preaddestrato.pt")
    return stato


# ------------------------------------------------------------------ 2) rifinitura (ricetta k6 giro 2)
def liscia(Q):
    return np.mean(Q[VT], axis=1)


def pseudo(Q, soglia=0.90, massimo=40000, seme=0):
    rng = np.random.default_rng(seme)
    conf, lab = Q.max(1), Q.argmax(1)
    scelti = []
    for c in range(10):
        idx = np.where((lab == c) & (conf >= soglia))[0]
        if len(idx) > massimo:
            idx = rng.choice(idx, massimo, replace=False)
        scelti.append(idx)
    s = np.concatenate(scelti)
    log(f"  pseudo-etichette {len(s)}, accuratezza (diagnostica) {(lab[s] + 1 == yt[s]).mean():.3f}")
    return TE[s], lab[s] + 1


def rifinisci(stato, idx, lab, seme, epoche=15, lotto=512):
    torch.manual_seed(seme)
    net = Rete().to(dev)
    if stato is not None:
        mancanti = net.load_state_dict(stato, strict=False)
        assert not mancanti.unexpected_keys
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    per_epoca = len(TR) // lotto
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epoche * per_epoca, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(peso, dtype=torch.float32, device=dev), label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda")
    I, L = torch.tensor(idx, device=dev), torch.tensor(lab - 1, device=dev)
    for ep in range(epoche):
        net.train()
        tot = 0.0
        for i in range(per_epoca):
            b = torch.randint(0, len(I), (lotto,), device=dev)
            c, yb = I[b], L[b]
            with torch.autocast("cuda", dtype=torch.float16):
                z, za = net(c, allena=True)
                loss = lossf(z.float(), yb) + 0.3 * lossf(za.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
            if i == 9:
                torch.cuda.synchronize(); t_passo = time.time()
            if i == 59:
                torch.cuda.synchronize()
                log(f"    velocità: {(time.time() - t_passo) / 50:.3f} s/passo, memoria max "
                    f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
            if (i + 1) % 200 == 0:
                log(f"      seme {seme} epoca {ep + 1} passo {i + 1}/{per_epoca} ({round(time.time() - T0)} s)")
            if PROVA and i == 60:
                break
        log(f"    seme {seme} epoca {ep + 1}/{epoche} perdita {tot / (i + 1):.3f} ({round(time.time() - T0)} s)")
        if PROVA:
            break
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        emb = torch.empty((N, 128), dtype=torch.float16, device=dev)
        for s in range(0, N, 50000):
            emb[s:s + 50000] = net.codifica(torch.arange(s, min(s + 50000, N), device=dev))
        te = torch.tensor(TE, device=dev)
        out = []
        for s in range(0, len(te), 8192):
            z, _ = net(te[s:s + 8192], emb=emb)
            out.append(torch.softmax(z.float(), 1).cpu().numpy())
    del net, emb
    torch.cuda.empty_cache()
    return np.vstack(out).astype(np.float32)


righe = []


def valuta(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
             mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"], r[f"IoU_{c}"] = m["F1"][j], m["IoU"][j]
    righe.append(r)
    pd.DataFrame(righe).to_csv(f"{OUT}/risultati_mae.csv", index=False)
    log(f"{nome:55s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
        f"mIoU {m['mIoU']:.3f} F1 shale {m['F1'][3]:.2f} mafB {m['F1'][6]:.2f}")


carica = lambda n: np.load(f"{K6}/{n}").astype(np.float32)  # noqa: E731
P_xgb1, P_rete1, P_xgb2, P_rete2 = (carica(f) for f in ["prob_xgb_giro1.npy", "prob_rete_giro1.npy",
                                                         "prob_xgb_giro2.npy", "prob_rete_giro2.npy"])
if not PROVA:
    valuta("controllo k6 giro 2: rete NON pre-addestrata + XGB + lisciatura", liscia(0.5 * (P_rete2 + P_xgb2)))
stato = preaddestra()
ip, lp = pseudo(liscia(0.5 * (P_xgb1 + P_rete1)), seme=2)
idx = np.concatenate([TR, ip])
lab = np.concatenate([y_all[TR], lp])
Ps = []
for seme in (20, 21):
    P = rifinisci(stato, idx, lab, seme)
    np.save(f"{OUT}/prob_mae_seme{seme}.npy", P.astype(np.float16))
    Ps.append(P)
    if PROVA:
        break
Pm = np.mean(Ps, 0)
np.save(f"{OUT}/prob_mae.npy", Pm.astype(np.float16))
valuta("rete pre-addestrata (2 semi)", Pm)
valuta("PRINCIPALE: rete pre-addestrata + XGB giro 2 + lisciatura", liscia(0.5 * (Pm + P_xgb2)))
valuta("rete pre-addestrata + rete giro 2 + XGB giro 2 + lisciatura", liscia((Pm + P_rete2 + P_xgb2) / 3))
log("fatto in", round(time.time() - T0), "s")
