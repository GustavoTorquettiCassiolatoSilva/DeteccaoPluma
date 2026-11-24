"""Complemento da F3: falsos positivos em nuvens (Moorburg, 192 px) degradadas ×4 e ampliadas por cada método,
e resumo das tabelas de experimentos/f3_superres.py. Uso: .venv/bin/python experimentos/f3_superres_fp.py <results/superres-...>"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pluma import config, negativos as ng, paths, segmentation as seg, superres as sr

root = paths.project_root()
paths.load_dotenv(root)
OUT = Path(sys.argv[1])
cfg = config.carregar("config/teste_moorburg.yaml")
det, _ = seg.build_detector(cfg["deteccao"], api_key=os.environ.get("ROBOFLOW_API_KEY"))
modelos = {m: sr.carregar(m, root / "modelos") for m in ("swinir", "realesrgan")}
negs = [n for n in ng.carregar(root / "data/negativos/moorburg") if n["tipo"] == "nuvem"][:10]
fp = []
for n in negs:
    b = sr.degradar(n["rgb"], 4, 0.8)
    for m in ("original (alta)",) + sr.METODOS:
        img = n["rgb"] if m == "original (alta)" else sr.ampliar(b, m, modelos.get(m), 4)
        ds = [d for d in det.detect_all(img) if d.conf >= 0.25]
        fp.append(dict(arquivo=n["arquivo"], metodo=m, n_det=len(ds), conf_max=max([d.conf for d in ds], default=np.nan)))
TP = pd.DataFrame(fp)
TP.to_csv(OUT / "falsos_positivos_nuvens.csv", index=False)
TF, TS = pd.read_csv(OUT / "fidelidade.csv"), pd.read_csv(OUT / "segmentacao.csv")
rf_ = TF.groupby("metodo").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"), alta_freq=("alta_freq_razao", "mean"),
                               tempo_s=("tempo_s", "mean"), px_br=("px_br", "mean"))
rs = TS.groupby("entrada").agg(IoU=("IoU", "mean"), IoU_min=("IoU", "min"), IoU_dp=("IoU", "std"), precisao=("precisao", "mean"),
                               recall=("recall", "mean"), detectou=("detectou", "mean"), tempo_s=("tempo_s", "mean"))
d = TS.pivot(index="quadro", columns="entrada", values="IoU")
dif = {k: (d[k] - d["BR + bicubico"]).agg(["mean", "std"]).round(4).tolist() for k in d if k != "BR + bicubico"}
rp = TP.assign(fp=TP.n_det > 0).groupby("metodo").agg(recortes=("arquivo", "size"), falsos_positivos=("fp", "sum"))
txt = ("FIDELIDADE (recorte da pluma; contra o original):\n" + rf_.round(3).to_string() +
       "\n\nSEGMENTAÇÃO YOLO + SAM 2 (IoU contra referência PROPOSTA = provisório):\n" + rs.round(3).to_string() +
       "\n\nDIFERENÇA DE IoU contra 'BR + bicubico', por quadro (média, desvio):\n" + "\n".join(f"  {k}: {v}" for k, v in dif.items()) +
       "\n\nFALSOS POSITIVOS em nuvens (10 recortes de 192 px):\n" + rp.to_string() + "\n")
(OUT / "resumo.txt").write_text(txt)
print(txt)
