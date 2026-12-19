"""Protocollo MGDC esatto (Wu et al. 2026, Tab. 1): celle XY 50 x 50 m non sovrapposte (origine = minimo
della scena), celle con < 100 punti di prova scartate, 1024 punti per cella con ripetizione se ne ha meno."""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz_all = M["xyz"].astype(np.float64)
mn = xyz_all[~M["veg"] & (M["classe"] > 0)].min(0)
xy = xyz_all[TE, :2] - mn[:2]
yt = M["classe"][TE].astype(int)
K6 = R / "kaggle/k6_pseudo/out"
modelli = {"k6 finale": np.load(K6 / "prob_finale.npy"), "k32 finale (LightGBM + rete k25)": np.load(R / "risultati/k32_principale.npy"), "k29 LightGBM + rete k6": np.load(R / "risultati/k29/prob_ens.npy") if (R / "risultati/k29/prob_ens.npy").exists() else np.load(R / "risultati/k32_v1.npy"),
           "rete giro 2 da sola": np.load(K6 / "prob_rete_giro2.npy")}
cella = np.floor(xy / 50).astype(np.int64)
_, b = np.unique(cella, axis=0, return_inverse=True); b = b.ravel()
gruppi = [g for g in (np.where(b == i)[0] for i in range(b.max() + 1)) if len(g) >= 100]
print("celle di prova con >= 100 punti:", len(gruppi), "(MGDC: 195); di cui con < 1024 punti:",
      sum(len(g) < 1024 for g in gruppi))
rng = np.random.default_rng(0)
for nome, P in modelli.items():
    pred = P.astype(np.float32).argmax(1) + 1
    oa = []
    for r in range(50):
        sel = np.concatenate([rng.choice(g, 1024, replace=len(g) < 1024) for g in gruppi])
        oa.append((pred[sel] == yt[sel]).mean())
    print(f"{nome:40s} protocollo MGDC: {100*np.mean(oa):.2f} ± {100*np.std(oa):.2f}  | tutti i punti: {100*(pred==yt).mean():.2f}")
