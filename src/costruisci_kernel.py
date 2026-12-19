"""Incolla tinto_lib.py nei notebook Kaggle e scrive i kernel-metadata.json."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
lib = (R / "src/tinto_lib.py").read_text(encoding="utf-8")
def costruisci(script, cartella, slug, gpu, internet, sorgenti):
    d = R / "kaggle" / cartella; d.mkdir(parents=True, exist_ok=True)
    s = (R / "src" / script).read_text(encoding="utf-8").replace("# <<LIB>>", lib)
    (d / script).write_text(s, encoding="utf-8")
    json.dump({"id": f"guidotheking00/{slug}", "title": slug, "code_file": script, "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": internet,
               "dataset_sources": [], "competition_sources": [], "kernel_sources": sorgenti},
              open(d / "kernel-metadata.json", "w"), indent=1)
    print("pronto", d)
if sys.argv[1] == "k1":
    costruisci("k1_prepara.py", "k1_prepara", "tinto-prepara", False, True, [])
elif sys.argv[1] == "k3":
    costruisci("k3_rete.py", "k3_rete", "tinto-rete", True, False, ["guidotheking00/tinto-prepara"])
elif sys.argv[1] == "k5":
    costruisci("k5_sintetico.py", "k5_sintetico", "tinto-sintetico", True, True, [])
elif sys.argv[1] == "k13":
    costruisci("k13_blocchi_lunga.py", "k13_blocchi_lunga", "tinto-blocchi-lunga", True, False,
               ["guidotheking00/tinto-prepara", "guidotheking00/tinto-rete", "guidotheking00/tinto-pseudo"])
elif sys.argv[1] == "k10":
    costruisci("k10_mae.py", "k10_mae", "tinto-mae", True, False,
               ["guidotheking00/tinto-prepara", "guidotheking00/tinto-rete", "guidotheking00/tinto-pseudo"])
elif sys.argv[1] == "k9":
    costruisci("k9_blocchi.py", "k9_blocchi", "tinto-blocchi", True, False,
               ["guidotheking00/tinto-prepara", "guidotheking00/tinto-rete", "guidotheking00/tinto-pseudo"])
elif sys.argv[1] == "k8":
    costruisci("k8_geometria.py", "k8_geometria", "tinto-geometria", True, False,
               ["guidotheking00/tinto-prepara", "guidotheking00/tinto-rete", "guidotheking00/tinto-pseudo"])
elif sys.argv[1] == "k7":
    import json as _j
    wl = _j.dumps(_j.load(open(R / "risultati/lunghezze_swir.json")))
    lib = lib + "\nLUNGHEZZE_SWIR = '" + wl + "'\n"
    costruisci("k7_specialista.py", "k7_specialista", "tinto-specialista", True, False,
               ["guidotheking00/tinto-prepara", "guidotheking00/tinto-rete", "guidotheking00/tinto-pseudo"])
elif sys.argv[1] == "k6":
    costruisci("k6_pseudo.py", "k6_pseudo", "tinto-pseudo", True, False,
               ["guidotheking00/tinto-prepara", "guidotheking00/tinto-esperimenti", "guidotheking00/tinto-rete"])
elif sys.argv[1] == "k4":
    costruisci("k4_insieme.py", "k4_insieme", "tinto-insieme", False, False,
               ["guidotheking00/tinto-prepara", "guidotheking00/tinto-esperimenti", "guidotheking00/tinto-rete"])
else:
    costruisci("k2_esperimenti.py", "k2_esperimenti", "tinto-esperimenti", True, False, ["guidotheking00/tinto-prepara"])
