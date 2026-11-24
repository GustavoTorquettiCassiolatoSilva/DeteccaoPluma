"""F10 (extra): K pelos perfis de opacidade/contraste. DEMO (verdade K = 2 m²/s) e Joinville (trecho 0).
Uso: .venv/bin/python experimentos/f10_k_opacidade.py <deteccoes.csv de Joinville (com cliques)> <pasta de saída>"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import config, k_opacidade as ko, opacidade as op, synthetic as syn, video as vid
from pluma.segmentation import BackgroundDiffDetector, postprocess

OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
linhas = []
# --- DEMO: contraste (a pluma sintética é clara), céu estimado no anel, como num vídeo real
c = config.carregar("config/demo.yaml"); P = syn.from_config(c["demo"])
V = OUT / "demo_k.mp4"; syn.make_video(V, P, syn.extras_from_config(c["demo"], P))
det = BackgroundDiffDetector.from_video(V)
inc_med, inc_ver = [], []
for q in range(20, 600, 40):
    f = vid.read_frame(V, q); m = postprocess(det(f).mask, "largest")
    lum = op.luminancia_linear(f); ceu, _ = op.ceu_em_volta(lum, m, (4, 40))
    peso = np.abs(lum / ceu - 1)
    tab = ko.perfis(peso, m, P.source_xy, (P.direction, 0.0), faixa_px=8, banda_px=25, x_min_px=30)
    inc_med.append(ko.inclinacao(tab, 6.3)[0]); inc_ver.append(ko.inclinacao(tab, P.U * P.sin_delta / P.mpp)[0])
for nome, inc, v in (("DEMO, v medida (6,3 px/s)", inc_med, 6.3), ("DEMO, v verdadeira (6,93 px/s)", inc_ver, P.U * P.sin_delta / P.mpp)):
    r = ko.k_monte_carlo(inc, P.mpp, 0.05, v, 0.1)
    linhas.append(dict(caso=nome, K_mediana=r["mediana"], ic95_lo=r["ic95"][0], ic95_hi=r["ic95"][1], n_quadros=r["n_quadros"], verdade=P.K))
    print(linhas[-1], flush=True)
# --- Joinville (fumaça escura: τ), trecho 0, máscaras com os cliques do usuário
cj = config.carregar("config/exemplo.yaml")
d = pd.read_csv(sys.argv[1]).query("pluma == 'C1' and detected and trecho == 0")
inc = []
direcao = (1.7, -6.5)                       # fluxo do trecho 0 (E4): lateral +1,7 px/s, subida 6,5 px/s
v = float(np.hypot(*direcao))
for r in d.itertuples():
    f = vid.read_frame(cj["video"]["arquivo"], int(r.frame)); m = vid.load_mask_file(r.arquivo)
    lum = op.luminancia_linear(f); ceu, _ = op.ceu_em_volta(lum, m, (4, 30))
    if not op.diagnostico(lum, ceu, m)["beer_lambert_valido"]:
        continue
    tau = op.mapa_tau(lum, ceu)
    tab = ko.perfis(tau, m, (r.fonte_x, r.fonte_y), direcao, faixa_px=6, banda_px=10, x_min_px=15)
    inc.append(ko.inclinacao(tab, v)[0])
rj = ko.k_monte_carlo(inc, 0.108, 0.49, v, 0.5)
linhas.append(dict(caso="Joinville trecho 0 (τ; escala 0,108 m/px ± 49%)", K_mediana=rj["mediana"], ic95_lo=rj["ic95"][0], ic95_hi=rj["ic95"][1],
                   n_quadros=rj["n_quadros"], verdade=np.nan))
T = pd.DataFrame(linhas); T.to_csv(OUT / "k_opacidade.csv", index=False)
print(T.round(3).to_string())
