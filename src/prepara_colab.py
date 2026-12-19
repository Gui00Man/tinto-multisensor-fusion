"""Prepara la cartella colab/tinto_k15 da caricare su Google Drive (circa 2,6 GB)."""
import json, shutil
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
D = R / "colab/tinto_k15"; D.mkdir(parents=True, exist_ok=True)
K1 = R / "kaggle/k1_prepara/out"
for s in ["vnir", "swir", "lwir"]:
    shutil.copy(K1 / f"forma_{s}_real.npy", D)
shutil.copy(K1 / "meta.npz", D)
nomi = json.load(open(K1 / "nomi_grandezze.json"))
base = [i for i, n in enumerate(nomi) if "@" not in n]
G = np.load(K1 / "grandezze_real.npy", mmap_mode="r")
out = np.empty((G.shape[0], len(base)), np.float16)
for s in range(0, G.shape[0], 400000):
    out[s:s + 400000] = G[s:s + 400000][:, base]
np.save(D / "grandezze_base.npy", out)
shutil.copy(R / "kaggle/k3_rete/out/indici_test.npy", D)
for f in ["prob_finale.npy", "prob_rete_giro2.npy", "prob_xgb_giro2.npy"]:
    shutil.copy(R / "kaggle/k6_pseudo/out" / f, D)
shutil.copy(R / "src/tinto_lib.py", D)
shutil.copy(R / "src/k15_mgdc_fusione.py", D)
print(sorted((p.name, round(p.stat().st_size / 1e6)) for p in D.iterdir()))
