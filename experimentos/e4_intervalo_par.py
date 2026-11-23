"""E4: intervalo do par do fluxo óptico e passa-alta, no DEMO, contra a verdade EXATA de cada par.

No vídeo sintético a textura da pluma anda um número INTEIRO de pixels por quadro (synthetic.alpha:
shift = int(U·|sen Δ|·t / mpp)), então a velocidade verdadeira de cada par é 6 ou 8 px/s (média 6,93 px/s = 2,6 m/s).
Comparar a mediana dos pares com 6,93 engana (distribuição bimodal); aqui cada par é comparado com a sua verdade.

Uso (da raiz):  .venv/bin/python experimentos/e4_intervalo_par.py <pasta de saída>
Grava <pasta>/demo_e4.mp4, <pasta>/e4_intervalo_par.csv (um par por linha) e imprime a tabela.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import config, flow, synthetic as syn
from pluma.segmentation import BackgroundDiffDetector, postprocess

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/experimentos")
out.mkdir(parents=True, exist_ok=True)
cfg = config.carregar("config/demo.yaml")
P = syn.from_config(cfg["demo"])
video = out / "demo_e4.mp4"
syn.make_video(video, P, syn.extras_from_config(cfg["demo"], P))
cap, fr = cv2.VideoCapture(str(video)), []
while True:
    ok, b = cap.read()
    if not ok:
        break
    fr.append(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))
det = BackgroundDiffDetector.from_video(video)
g = [flow.to_gray(f) for f in fr]
shift = lambda i: int(P.U * P.sin_delta * (i / P.fps) / P.mpp)
passo = flow.k_do_par(P.fps, float(cfg["video"]["fps_analise"]), "analise")
masks = {q: postprocess(det(fr[q]).mask, "largest") for q in range(0, len(fr) - passo, passo)}
rows = []
for sigma in (0, 6, 12, 20):
    for nome in ("curto", "analise"):
        k = flow.k_do_par(P.fps, float(cfg["video"]["fps_analise"]), nome)
        for q, m in masks.items():
            g0, g1 = flow.passa_alta(g[q], sigma), flow.passa_alta(g[q + k], sigma)
            rows.append(dict(sigma=sigma, par=nome, k=k, q=q, verdade_px_s=(shift(q + k) - shift(q)) * P.fps / k,
                             farneback_px_s=flow.fluxo_textura(g0, g1, m)["vx"] * P.fps / k,
                             lk_px_s=flow.fluxo_lk(g0, g1, m)["vx"] * P.fps / k))
df = pd.DataFrame(rows)
df.to_csv(out / "e4_intervalo_par.csv", index=False)
o = df.groupby(["sigma", "par"]).agg(pares=("q", "size"), verdade=("verdade_px_s", "mean"),
                                     farneback=("farneback_px_s", "mean"), lk=("lk_px_s", "mean"))
for c in ("farneback", "lk"):
    o[f"erro_{c}_pct"] = 100 * (o[c] / o.verdade - 1)
    o[f"{c}_m_s"] = o[c] * P.mpp
print(f"verdade nominal: {P.U * P.sin_delta:.3f} m/s = {P.U * P.sin_delta / P.mpp:.2f} px/s; vídeo {P.fps} fps")
print(o.round(2).to_string())
