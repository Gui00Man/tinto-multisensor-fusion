"""k25 (locale, GPU): rete SpecFormer-kNN riallenata con pseudo-etichette PROPORZIONALI e SENZA pesi di classe.

Motivo: in k6 le pseudo-etichette erano tagliate a 40 000 per classe e la perdita era pesata (n/n_c)^0,5;
il test però è 33 % shale e 1 % chert. Con XGBoost (k24) la correzione porta il modello singolo da ~77,5 a 78,4 %.
La rete pesa 0,7 nell'ensemble: qui si corregge la rete nello stesso modo.

Regole fissate PRIMA di guardare il risultato (nessuna etichetta di test usata):
- insegnante: migliore combinazione legittima disponibile = C2 con XGB senza LWIR (k23/k19, 79,3 %);
- pseudo: confidenza >= 0,90, budget 400 000 ripartito in proporzione alle classi predette (min 3 000);
- rete: architettura e ricetta di k6 (15 epoche, lotto 512), 2 semi, perdita SENZA pesi di classe;
- PRINCIPALE: prestito SWIR( liscia16( geometrica(XGB k24 senza pesi : 0,3 ; rete nuova : 0,7) ) );
- riportati: rete nuova da sola; varianti con XGB senza LWIR (k19, diviso per w).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import SENSORI, bootstrap_blocchi, metriche  # noqa: E402

T0 = time.time()
torch.backends.cudnn.benchmark = True
SRC = str(R / "kaggle/k1_prepara/out")
OUT = R / "risultati/k25"
OUT.mkdir(parents=True, exist_ok=True)
W = str(OUT)
dev = "cuda"
log_f = open(OUT / "log.txt", "a", encoding="utf-8")
_print = print


def print(*a, **k):  # noqa: A001
    m = " ".join(str(x) for x in a)
    _print(m, flush=True)
    log_f.write(m + "\n"); log_f.flush()


M = np.load(f"{SRC}/meta.npz")
classe, train, test, veg = M["classe"], M["train"], M["test"], M["veg"]
xyz = M["xyz"].astype(np.float32)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:].astype(float)
w = (cnt.sum() / cnt) ** 0.5
w /= w.mean()
PESO_RETE = np.ones(10)
ACCUM = 4  # GPU da 6 GB: il lotto da 512 x 33 vicini non ci sta in un colpo solo
nomi = json.load(open(f"{SRC}/nomi_grandezze.json"))
G = np.load(f"{SRC}/grandezze_real.npy", mmap_mode="r")
norm = lambda Q: Q / Q.sum(1, keepdims=True)  # noqa: E731

# insegnante e pseudo-etichette
INS = np.load(R / "risultati/k25_insegnante.npy").astype(np.float32)
conf, lab = INS.max(1), INS.argmax(1)
quota = np.maximum(3000, np.round(np.bincount(lab, minlength=10) / len(lab) * 400000)).astype(int)
rng = np.random.default_rng(25)
sc = []
for k in range(10):
    i = np.where((lab == k) & (conf >= 0.90))[0]
    if len(i) > quota[k]:
        i = rng.choice(i, quota[k], replace=False)
    sc.append(i)
s = np.concatenate(sc)
print("pseudo per classe", [len(x) for x in sc], f"accuratezza (diagnostica) {(lab[s] + 1 == yt[s]).mean():.3f}")
IDX = np.concatenate([TR, TE[s]])
LAB = np.concatenate([y_all[TR], lab[s] + 1])

def standard(A, idx, su="cuda"):
    A = np.asarray(A, np.float32)
    mu, sd = A[idx[::5]].mean(0), A[idx[::5]].std(0) + 1e-4
    t = torch.tensor((A - mu) / sd, dtype=torch.float16, device=su)
    return t.pin_memory() if su == "cpu" else t


SP = {s: standard(np.load(f"{SRC}/forma_{s}_real.npy"), TR, "cpu") for s in SENSORI}  # in RAM: la GPU da 6 GB traboccava
base = [i for i, n in enumerate(nomi) if "@" not in n]
GT = standard(np.c_[np.asarray(G[:, base], np.float32), M["normale_z"], xyz[:, 2]], TR)
K = 32
_, V = cKDTree(xyz).query(xyz, k=K + 1, workers=-1)
VN = torch.tensor(V.astype(np.int32), device=dev)
XYZ = torch.tensor(xyz, device=dev)
NZ = torch.tensor(M["normale_z"].astype(np.float32), device=dev)
del V
print("ingressi rete pronti", round(time.time() - T0), "s", flush=True)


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
    def __init__(self, sensori, tab=True, d=128, k=K):
        super().__init__()
        self.sensori, self.tab, self.k = sensori, tab, k
        self.enc = nn.ModuleDict({s: EncSpettro() for s in sensori})
        n = 64 * len(sensori)
        if tab:
            self.mt = nn.Sequential(nn.Linear(GT.shape[1], 128), nn.GELU(), nn.Linear(128, 64))
            n += 64
        self.fus = nn.Sequential(nn.Linear(n, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, d))
        strato = nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True,
                                            activation="gelu")
        self.tr = nn.TransformerEncoder(strato, 2, enable_nested_tensor=False)
        self.testa = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 10))
        self.aux = nn.Linear(d, 10)

    def codifica(self, idx, allena=False):
        ic = idx.cpu()
        parti = [self.enc[s](SP[s][ic].to(dev, non_blocking=True).float()) for s in self.sensori]
        if self.tab:
            parti.append(self.mt(GT[idx].float()))
        if allena and len(parti) > 1:
            spento = torch.rand(len(idx), len(parti), device=dev) < 0.15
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


def rete_giro(idx, lab, seme, epoche=15, lotto=512):
    torch.manual_seed(seme)
    net = Rete(SENSORI).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    per_epoca = len(TR) // lotto  # stesso costo per epoca di k3, qualunque sia il numero di pseudo
    passi = epoche * per_epoca
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=passi, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(PESO_RETE, dtype=torch.float32, device=dev),
                                label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda")
    I = torch.tensor(idx, device=dev)
    L = torch.tensor(lab - 1, device=dev)
    for ep in range(epoche):
        net.train()
        tot = 0.0
        for i in range(per_epoca):
            b = torch.randint(0, len(I), (lotto,), device=dev)
            c, yb = I[b], L[b]
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for h in range(ACCUM):  # accumulo del gradiente: stesso lotto effettivo (512), metà memoria
                sl = slice(h * lotto // ACCUM, (h + 1) * lotto // ACCUM)
                with torch.autocast("cuda", dtype=torch.float16):
                    z, za = net(c[sl], allena=True)
                    lh = (lossf(z.float(), yb[sl]) + 0.3 * lossf(za.float(), yb[sl])) / ACCUM
                scaler.scale(lh).backward()
                loss = loss + lh.detach()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
        if True:
            print(f"    rete seme {seme} epoca {ep + 1} perdita {tot / per_epoca:.3f} "
                  f"({round(time.time() - T0)} s)", flush=True)
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        emb = torch.empty((len(xyz), 128), dtype=torch.float16, device=dev)
        for s in range(0, len(xyz), 50000):
            emb[s:s + 50000] = net.codifica(torch.arange(s, min(s + 50000, len(xyz)), device=dev))
        te = torch.tensor(TE, device=dev)
        out = []
        for s in range(0, len(te), 8192):
            z, _ = net(te[s:s + 8192], emb=emb)
            out.append(torch.softmax(z.float(), 1).cpu().numpy())
    del net, emb
    torch.cuda.empty_cache()
    return np.vstack(out).astype(np.float32)


# ------------------------------------------------------------------ addestramento e valutazione
PS = []
for sd in range(2):
    PS.append(rete_giro(IDX, LAB, 250 + sd))
    np.save(OUT / f"prob_rete_k25_seme{sd}.npy", PS[-1].astype(np.float16))
    print(f"seme {sd} salvato", round(time.time() - T0), "s")
Pr = np.mean(PS, 0)
np.save(OUT / "prob_rete_k25.npy", Pr.astype(np.float16))
del SP, GT, VN, XYZ, NZ
torch.cuda.empty_cache()

xyz_te = xyz[TE].astype(np.float64)
bl = M["blocco"][TE]
mn = xyz[~veg & (classe > 0), :2].min(0)
cel = np.floor((xyz_te[:, :2] - mn) / 50).astype(np.int64)
cid = cel[:, 0] * 100000 + cel[:, 1]
u = np.unique(cid)
DEV = np.isin(cid, list(set(np.random.default_rng(0).choice(u, len(u) // 2, replace=False).tolist())))
senza = np.load(R / "risultati/k20/senza_swir_test.npy")
_, V16 = cKDTree(xyz_te).query(xyz_te, k=16, workers=4)


def presta(P, raggio=2.0, k=8):
    val, q = np.where(~senza)[0], np.where(senza)[0]
    d, j = cKDTree(xyz_te[val]).query(xyz_te[q], k=k, distance_upper_bound=raggio, workers=4)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    S = (P[val[j]] * ok[..., None]).sum(1)
    n = ok.sum(1)
    Q = P.copy()
    Q[q[n > 0]] = S[n > 0] / n[n > 0, None]
    return Q


def geo(a, b, wa):
    L = wa * np.log(np.clip(a, 1e-6, 1)) + (1 - wa) * np.log(np.clip(b, 1e-6, 1))
    return norm(np.exp(L - L.max(1, keepdims=True)))


def mis(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, bl)
    print(f"{nome:62s} tutto {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} mIoU {m['mIoU']:.3f} | "
          f"sviluppo {(p == yt)[DEV].mean():.4f} conferma {(p == yt)[~DEV].mean():.4f}")


liscia = lambda Q: Q[V16].mean(1)  # noqa: E731
Pn_old = norm(np.load(R / "kaggle/k6_pseudo/out/prob_rete_giro2.npy").astype(np.float32) / w)
X24 = np.load(R / "risultati/k24/prob_xgb_senza_pesi.npy").astype(np.float32)
X19 = norm(np.load(R / "risultati/k19/prob_xgb_senza_lwir.npy").astype(np.float32) / w)
mis("insegnante", INS)
mis("rete k6 giro 2 (/w) da sola", Pn_old)
mis("rete nuova k25 da sola", Pr)
F = presta(liscia(geo(X24, Pr, 0.3)))
np.save(OUT / "prob_principale.npy", F.astype(np.float16))
mis("PRINCIPALE: XGB k24 0,3 + rete k25 0,7, liscia, prestito", F)
mis("variante: XGB senza LWIR 0,3 + rete k25", presta(liscia(geo(X19, Pr, 0.3))))
mis("variante: XGB senza LWIR 0,3 + media reti k6/k25", presta(liscia(geo(X19, norm(0.5 * (Pr + Pn_old)), 0.3))))
print("fatto in", round(time.time() - T0), "s")
