"""k15 (Colab o Kaggle, GPU): rete a blocchi con fusione dei 3 sensori addestrata INSIEME alla lisciatura
spaziale, come la variante "consistency-only" di MGDC (Wu et al. 2026), con checkpoint per riprendere.

Regole fissate PRIMA di guardare il risultato:
- celle XY 50 x 50 m (origine = minimo della scena), campioni di 1024 punti per cella (come MGDC);
- codificatori e EdgeConv come k9 (VNIR + SWIR + LWIR + grandezze, modality dropout 0,15);
- lisciatura differenziabile dentro la rete: kNN in XY con k = 64 (centro incluso), beta = 1, R = 3 giri;
- perdita = 0,5 CE(uscita base) + 1,0 NLL(uscita lisciata) + 0,1 MSE(uscite lisciate di due passaggi
  perturbati indipendenti); pesi di classe (n/n_c)^0,5; etichette vere + pseudo di prob_finale (>= 0,90,
  max 40 000 per classe, come k9);
- variante eseguita in locale (18/12): --un_passaggio, cioè senza il termine di coerenza (nella prova valeva
  ~0,0003, trascurabile) e quindi con un solo passaggio per passo;
- 12 000 passi, lotto 8 celle, AdamW 1e-3 weight decay 1e-2, OneCycle 2e-3; rotazione casuale attorno a z;
- valutazione (A) protocollo MGDC esatto: celle di prova con >= 100 punti (195), 1024 punti per cella con
  ripetizione se meno, uscita lisciata, 5 campionamenti -> confronto con 80,93 (MGDC) e 78,2 (nostro k6);
- valutazione (B) tutti i punti di prova: ogni cella divisa in gruppi casuali da 1024 punti, 4 ripetizioni
  ruotate di 0/90/180/270 gradi, media; principale B = liscia kNN16((questa + rete giro2 + XGB giro2) / 3)
  -> confronto con 78,6.
Uso: python k15_mgdc_fusione.py --dati CARTELLA_DATI --uscita CARTELLA_DRIVE [--prova]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--dati", required=True)
ap.add_argument("--uscita", required=True)
ap.add_argument("--prova", action="store_true")
ap.add_argument("--pesanti", default=None, help="cartella per le probabilità (file grandi); default = --uscita")
ap.add_argument("--passi", type=int, default=12000)
ap.add_argument("--pseudo_prop", action="store_true", help="pseudo-etichette proporzionali alle classi predette (budget 400k) e nessun peso di classe (k24)")
ap.add_argument("--insegnante", default=None, help="file .npy di probabilità insegnante (default prob_finale)")
ap.add_argument("--pseudo_zona", action="store_true", help="pseudo-etichette scelte per zona (2a)")
ap.add_argument("--un_passaggio", action="store_true", help="senza il secondo passaggio per la coerenza (metà tempo)")
A = ap.parse_args()
sys.path.insert(0, A.dati)
from tinto_lib import CLASSI, SENSORI, bootstrap_blocchi, metriche  # noqa: E402

PROVA = A.prova
PASSI = 40 if PROVA else A.passi
LOTTO, NP, KS, RS = 8, 1024, 64, 3
D, W = A.dati, A.uscita
WP = A.pesanti or W
os.makedirs(W, exist_ok=True)
os.makedirs(WP, exist_ok=True)
T0 = time.time()
torch.backends.cudnn.benchmark = True
dev = "cuda"


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(f"{W}/log_k15.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


log(f"=== avvio {time.strftime('%Y-%m-%d %H:%M:%S')}  GPU: {torch.cuda.get_device_name(0)}  prova={PROVA}")
M = np.load(f"{D}/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float32)
N = len(xyz)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
assert np.array_equal(TE, np.load(f"{D}/indici_test.npy"))
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso = peso / peso.mean()
if A.pseudo_prop:
    peso = np.ones(10)

P0 = np.load(A.insegnante or f"{D}/prob_finale.npy").astype(np.float32)
rng = np.random.default_rng(9)
conf, lab = P0.max(1), P0.argmax(1) + 1
ETI = np.full(N, -1, np.int64)
if A.pseudo_zona:
    from pseudo_zona import scegli_per_zona
    s_z, l_z, info = scegli_per_zona(P0, TE, TR, xyz.astype(np.float64), xyz[~veg & (classe > 0), :2].min(0).astype(np.float64))
    ETI[TE[s_z]] = l_z - 1
    log("pseudo per zona:", info["n"], "quota oltre 50 m", round(info["quota_lontani"], 2))
elif A.pseudo_prop:
    freq = np.bincount(lab - 1, minlength=10) / len(lab)
    quota = np.maximum(3000, np.round(freq * 400000)).astype(int)
    for c in range(1, 11):
        idx = np.where((lab == c) & (conf >= 0.90))[0]
        if len(idx) > quota[c - 1]:
            idx = rng.choice(idx, quota[c - 1], replace=False)
        ETI[TE[idx]] = c - 1
    log("pseudo proporzionali:", np.bincount(ETI[TE][ETI[TE] >= 0], minlength=10).tolist())
else:
    for c in range(1, 11):
        idx = np.where((lab == c) & (conf >= 0.90))[0]
        if len(idx) > 40000:
            idx = rng.choice(idx, 40000, replace=False)
        ETI[TE[idx]] = c - 1
ETI[TR] = y_all[TR] - 1
log("punti etichettati", int((ETI >= 0).sum()))

# ------------------------------------------------------------------ ingressi
libera = torch.cuda.mem_get_info()[0] / 1e9
SU_GPU = libera > 8 or os.environ.get("K15_SU_GPU") == "1"
log(f"memoria GPU libera {libera:.1f} GB -> ingressi {'su GPU' if SU_GPU else 'in RAM'}")


def standard(Arr, idx):
    Arr = np.asarray(Arr, np.float32)
    mu, sd = Arr[idx[::5]].mean(0), Arr[idx[::5]].std(0) + 1e-4
    t = torch.tensor((Arr - mu) / sd, dtype=torch.float16)
    return t.to(dev) if SU_GPU else t.pin_memory()


def prendi(T, idx):
    return T[idx] if T.is_cuda else T[idx.cpu()].to(dev, non_blocking=True)


SP = {s: standard(np.load(f"{D}/forma_{s}_real.npy"), TR) for s in SENSORI}
GT = standard(np.c_[np.load(f"{D}/grandezze_base.npy").astype(np.float32), M["normale_z"], xyz[:, 2]], TR)
XYZ = torch.tensor(xyz, device=dev)
NZ = torch.tensor(M["normale_z"].astype(np.float32), device=dev)
ETI_t = torch.tensor(ETI, device=dev)
log("ingressi pronti", round(time.time() - T0), "s")

# ------------------------------------------------------------------ celle 50 m
ok = ~veg & (classe > 0)
mn = xyz[ok].min(0)
cel = np.floor((xyz[:, :2] - mn[:2]) / 50.0).astype(np.int64)
cid = cel[:, 0] * 100000 + cel[:, 1]


def gruppi_per_cella(indici):
    o = indici[np.argsort(cid[indici], kind="stable")]
    _, ini = np.unique(cid[o], return_index=True)
    return np.split(o, ini[1:])


C_ALL = [g for g in gruppi_per_cella(np.where(ok)[0]) if (ETI[g] >= 0).sum() >= 100]
C_TE = gruppi_per_cella(TE)
C_TE_MGDC = [g for g in C_TE if len(g) >= 100]
n_eti = np.array([(ETI[g] >= 0).sum() for g in C_ALL], float)
p_cella = n_eti / n_eti.sum()
C_ALL_t = [torch.tensor(g, device=dev) for g in C_ALL]
log(f"celle di addestramento {len(C_ALL)}, celle di prova {len(C_TE)}, celle protocollo MGDC {len(C_TE_MGDC)}")


def campione(v):
    if len(v) >= NP:
        return v[torch.randperm(len(v), device=dev)[:NP]]
    return v[torch.randint(0, len(v), (NP,), device=dev)]


# ------------------------------------------------------------------ modello (come k9)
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


@torch.no_grad()
def knn(x, k):
    d = torch.cdist(x.float(), x.float())
    return d.topk(k, dim=-1, largest=False).indices


def raccogli(x, idx):  # (B,N,C),(B,N,k) -> (B,N,k,C)
    B, N, C = x.shape
    k = idx.shape[-1]
    return torch.gather(x, 1, idx.reshape(B, N * k, 1).expand(-1, -1, C)).view(B, N, k, C)


class EdgeConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 * a, b), nn.LayerNorm(b), nn.GELU(), nn.Linear(b, b),
                               nn.LayerNorm(b), nn.GELU())

    def forward(self, x, idx):
        v = raccogli(x, idx)
        xi = x[:, :, None].expand_as(v)
        return self.f(torch.cat([xi, v - xi], -1)).max(2).values


def raffina(P, xy):
    """Lisciatura MGDC (eq. 3): media uniforme sui k = 64 vicini in XY, centro incluso, R = 3 giri."""
    idx = knn(xy, KS)
    for _ in range(RS):
        P = raccogli(P, idx).mean(2)
    return P


class ReteBlocchi(nn.Module):
    def __init__(self, d=128, k=20):
        super().__init__()
        self.k = k
        self.enc = nn.ModuleDict({s: EncSpettro() for s in SENSORI})
        self.mt = nn.Sequential(nn.Linear(GT.shape[1], 128), nn.GELU(), nn.Linear(128, 64))
        self.fus = nn.Sequential(nn.Linear(64 * 4, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 32))
        self.e1 = EdgeConv(d + 32, 128)
        self.e2 = EdgeConv(128, 128)
        self.e3 = EdgeConv(128, 128)
        self.glob = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU())
        self.testa = nn.Sequential(nn.Linear(384 + 256 + d, 256), nn.LayerNorm(256), nn.GELU(),
                                   nn.Dropout(0.3), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 10))

    def codifica(self, idx, allena):
        parti = [self.enc[s](prendi(SP[s], idx).float()) for s in SENSORI] + [self.mt(prendi(GT, idx).float())]
        if allena:
            spento = torch.rand(len(idx), 4, device=dev) < 0.15
            spento = spento & ~spento.all(1, keepdim=True)
            parti = [p * (~spento[:, j:j + 1]).float() for j, p in enumerate(parti)]
        return self.fus(torch.cat(parti, 1))

    def forward(self, idx, allena=False, angolo=0.0):
        B, n = idx.shape
        h = self.codifica(idx.reshape(-1), allena).view(B, n, -1)
        p = XYZ[idx]
        p = p - p.mean(1, keepdim=True)
        if allena:
            a = torch.rand(B, 1, device=dev) * 6.2832
        else:
            a = torch.full((B, 1), float(angolo), device=dev)
        x, yv = p[..., 0], p[..., 1]
        p = torch.stack([x * a.cos() - yv * a.sin(), x * a.sin() + yv * a.cos(), p[..., 2]], -1)
        x0 = torch.cat([h, self.pos(torch.cat([p / 25.0, NZ[idx][..., None]], -1))], -1)
        x1 = self.e1(x0, knn(p, self.k))
        x2 = self.e2(x1, knn(x1, self.k))
        x3 = self.e3(x2, knn(x2, self.k))
        loc = torch.cat([x1, x2, x3], -1)
        g = self.glob(loc).max(1, keepdim=True).values.expand(-1, n, -1)
        z = self.testa(torch.cat([loc, g, h], -1))
        Pr = raffina(torch.softmax(z.float(), -1), XYZ[idx][..., :2])
        return z, Pr


# ------------------------------------------------------------------ addestramento con ripresa
CK = f"{W}/k15_checkpoint.pt"
FIN = f"{W}/k15_rete_finale.pt"
torch.manual_seed(0)
net = ReteBlocchi().to(dev)
if not os.path.exists(FIN):
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=PASSI, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    passo0 = 0
    if os.path.exists(CK) and not PROVA:
        st = torch.load(CK, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"]); scaler.load_state_dict(st["scaler"])
        passo0 = st["passo"]
        torch.set_rng_state(st["rng_cpu"]); torch.cuda.set_rng_state(st["rng_gpu"])
        log(f"ripresa dal passo {passo0}")
    g = np.random.default_rng(1000 + passo0)
    wt = torch.tensor(peso, dtype=torch.float32, device=dev)
    ce = nn.CrossEntropyLoss(weight=wt, label_smoothing=0.05, ignore_index=-1)
    nll = nn.NLLLoss(weight=wt, ignore_index=-1)
    tot, t_blocco = np.zeros(3), time.time()
    for it in range(passo0, PASSI):
        net.train()
        bs = g.choice(len(C_ALL_t), LOTTO, p=p_cella)
        idx = torch.stack([campione(C_ALL_t[b]) for b in bs])
        y = ETI_t[idx].reshape(-1)
        with torch.autocast("cuda", dtype=torch.float16):
            z1, Pr1 = net(idx, allena=True)
            if not A.un_passaggio:
                z2, Pr2 = net(idx, allena=True)
        if A.un_passaggio:
            l_base = ce(z1.float().reshape(-1, 10), y)
            l_raf = nll(Pr1.clamp_min(1e-6).log().reshape(-1, 10), y)
            l_cons = torch.zeros((), device=dev)
        else:
            l_base = 0.5 * (ce(z1.float().reshape(-1, 10), y) + ce(z2.float().reshape(-1, 10), y))
            l_raf = 0.5 * (nll(Pr1.clamp_min(1e-6).log().reshape(-1, 10), y) + nll(Pr2.clamp_min(1e-6).log().reshape(-1, 10), y))
            l_cons = ((Pr1 - Pr2) ** 2).sum(-1).mean()
        loss = 0.5 * l_base + 1.0 * l_raf + 0.1 * l_cons
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        tot += [l_base.item(), l_raf.item(), l_cons.item()]
        fatto = it + 1
        if fatto % 250 == 0 or PROVA and fatto % 10 == 0:
            n_ = 250 if fatto % 250 == 0 else 10
            vel = (time.time() - t_blocco) / n_
            log(f"  passo {fatto}/{PASSI}  base {tot[0] / n_:.3f}  lisciata {tot[1] / n_:.3f}  coerenza {tot[2] / n_:.4f}"
                f"  {vel:.2f} s/passo, mancano ~{(PASSI - fatto) * vel / 60:.0f} min")
            tot, t_blocco = np.zeros(3), time.time()
        if fatto % 500 == 0 and not PROVA:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                            scaler=scaler.state_dict(), passo=fatto, rng_cpu=torch.get_rng_state(),
                            rng_gpu=torch.cuda.get_rng_state()), CK + ".tmp")
            os.replace(CK + ".tmp", CK)
    if not PROVA:
        torch.save(net.state_dict(), FIN)
    log("addestramento finito", round(time.time() - T0), "s")
else:
    net.load_state_dict(torch.load(FIN, map_location=dev))
    log("rete finale già addestrata: carico i pesi")

# ------------------------------------------------------------------ valutazione
net.eval()
pos_test = np.full(N, -1, np.int64)
pos_test[TE] = np.arange(len(TE))
POS_t = torch.tensor(pos_test, device=dev)
righe = []


def valuta(nome, P, extra=""):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], mF1=m["mF1"], mIoU=m["mIoU"],
             kappa=m["kappa"])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"] = m["F1"][j]
    righe.append(r)
    pd.DataFrame(righe).to_csv(f"{W}/risultati_k15.csv", index=False)
    log(f"{nome:62s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} mIoU {m['mIoU']:.3f} "
        f"F1 chert {m['F1'][1]:.2f} purple {m['F1'][4]:.2f} felB {m['F1'][8]:.2f} {extra}")


@torch.no_grad()
def esegui(gruppi_idx, angolo=0.0):
    """gruppi_idx: lista di tensori (1024,) -> (base, lisciata) come tensori (G,1024,10)."""
    outb, outr = [], []
    for s in range(0, len(gruppi_idx), 8):
        idx = torch.stack(gruppi_idx[s:s + 8])
        with torch.autocast("cuda", dtype=torch.float16):
            z, Pr = net(idx, angolo=angolo)
        outb.append(torch.softmax(z.float(), -1)); outr.append(Pr.float())
    return torch.cat(outb), torch.cat(outr)


# (A) protocollo MGDC esatto
celle_mgdc = C_TE_MGDC[:20] if PROVA else C_TE_MGDC
oa_r, oa_b = [], []
for rip in range(2 if PROVA else 5):
    gen = np.random.default_rng(500 + rip)
    sel = [torch.tensor(gen.choice(c, NP, replace=len(c) < NP), device=dev) for c in celle_mgdc]
    Pb, Pr = esegui(sel)
    idx = torch.stack(sel)
    y = torch.tensor(y_all, device=dev)[idx] - 1
    oa_r.append((Pr.argmax(-1) == y).float().mean().item())
    oa_b.append((Pb.argmax(-1) == y).float().mean().item())
log(f"(A) PROTOCOLLO MGDC ({len(celle_mgdc)} celle, {len(oa_r)} campionamenti): uscita lisciata "
    f"{100 * np.mean(oa_r):.2f} ± {100 * np.std(oa_r):.2f}  | uscita base {100 * np.mean(oa_b):.2f}"
    f"   [MGDC 80,93; nostro k6 78,2]")

# (B) tutti i punti
somma_b = torch.zeros((len(TE), 10), device=dev)
somma_r = torch.zeros((len(TE), 10), device=dev)
conta = torch.zeros(len(TE), device=dev)
celle_te = C_TE[:40] if PROVA else C_TE
for j, ang in enumerate((0.0, 90.0, 180.0, 270.0)):
    gen = torch.Generator(device=dev).manual_seed(77 + j)
    gruppi = []
    for c in celle_te:
        v = torch.tensor(c, device=dev)
        v = v[torch.randperm(len(v), device=dev, generator=gen)]
        resto = (-len(v)) % NP
        if resto:
            v = torch.cat([v, v[torch.randint(0, len(v), (resto,), device=dev, generator=gen)]])
        gruppi += list(v.view(-1, NP))
    Pb, Pr = esegui(gruppi, np.deg2rad(ang))
    idx = torch.stack(gruppi).reshape(-1)
    pt = POS_t[idx]
    somma_b.index_add_(0, pt, Pb.reshape(-1, 10))
    somma_r.index_add_(0, pt, Pr.reshape(-1, 10))
    conta.index_add_(0, pt, torch.ones(len(pt), device=dev))
    log(f"  inferenza tutti i punti, rotazione {int(ang)} fatta ({round(time.time() - T0)} s)")
    if PROVA:
        break
coperti = (conta > 0).cpu().numpy()
Pb_all = (somma_b / conta.clamp(min=1)[:, None]).cpu().numpy()
Pr_all = (somma_r / conta.clamp(min=1)[:, None]).cpu().numpy()
if PROVA:
    log(f"prova: punti coperti {coperti.mean():.3f}; OA lisciata sui coperti "
        f"{(Pr_all[coperti].argmax(1) + 1 == yt[coperti]).mean():.3f}")
    log("PROVA FINITA", round(time.time() - T0), "s")
    sys.exit()
np.save(f"{WP}/prob_k15_base.npy", Pb_all.astype(np.float16))
np.save(f"{WP}/prob_k15_lisciata.npy", Pr_all.astype(np.float16))
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)
liscia = lambda Q: np.mean(Q[VT], axis=1)  # noqa: E731
P_rete2 = np.load(f"{D}/prob_rete_giro2.npy").astype(np.float32)
P_xgb2 = np.load(f"{D}/prob_xgb_giro2.npy").astype(np.float32)
valuta("riferimento k6 (prob_finale)", P0)
valuta("k15 uscita base, 4 rotazioni", Pb_all)
valuta("k15 uscita lisciata (MGDC), 4 rotazioni", Pr_all)
E = liscia((Pr_all + P_rete2 + P_xgb2) / 3)
np.save(f"{WP}/prob_k15_ensemble.npy", E.astype(np.float16))
valuta("PRINCIPALE B: k15 lisciata + rete giro2 + XGB giro2 + kNN16", E)
valuta("k15 base + rete giro2 + XGB giro2 + kNN16", liscia((Pb_all + P_rete2 + P_xgb2) / 3))
log("FATTO in", round(time.time() - T0), "s")
