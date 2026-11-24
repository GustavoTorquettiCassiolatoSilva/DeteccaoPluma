"""F5 da noite (E5c): opacidade por Beer-Lambert em Joinville (fumaça escura) e diagnóstico em Moorburg (vapor branco).

Uso (da raiz): .venv/bin/python experimentos/f5_beer_lambert.py <deteccoes.csv de Joinville> <deteccoes.csv de Moorburg>
1. Diagnóstico por quadro: a pluma é mais escura que o céu? (senão Beer-Lambert por transmitância não vale).
2. Conservação (Joinville): Σ τ × área do pixel na pluma (máscara de referência do usuário) no original, no bicúbico
   ×4 e no SwinIR ×4 (região da pluma); céu estimado no anel em volta da máscara em cada versão.
3. Semente automática pela opacidade (Joinville): céu por envelope (sem máscara), τ >= limiar ligado ao topo da
   chaminé; IoU contra a referência; e SAM 2 (imagem) com a caixa da semente + cliques automáticos.
Saídas: results/opacidade-<data>/.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pluma import anotacao, config, opacidade as op, paths, referencias as rf, superres as sr, video as vid
from pluma.plume_metrics import mask_scores

root = paths.project_root()
OUT = root / "results" / f"opacidade-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
OUT.mkdir(parents=True)
cj, cm = config.carregar("config/exemplo.yaml"), config.carregar("config/teste_moorburg.yaml")
dj, dm = (pd.read_csv(a).query("pluma == 'C1'").set_index("frame") for a in sys.argv[1:3])
VJ, VM = cj["video"]["arquivo"], cm["video"]["arquivo"]
refs_j = anotacao.carregar_referencias(cj["analise"]["referencia_dir"])
diag, cons, sem = [], [], []

# 1. diagnóstico
for nome, V, d, refs in (("Joinville", VJ, dj, refs_j), ("Moorburg", VM, dm, anotacao.carregar_referencias(cm["analise"]["referencia_dir"]))):
    for q in sorted(refs)[:5]:
        f = vid.read_frame(V, q)
        lum = op.luminancia_linear(f)
        anel = (4, 30) if f.shape[1] < 1000 else (10, 90)
        ceu, info = op.ceu_em_volta(lum, refs[q], anel)
        dd = op.diagnostico(lum, ceu, refs[q])
        diag.append(dict(video=nome, quadro=q, **dd, **info))
        print(nome, q, dd["beer_lambert_valido"], round(dd["frac_clara"], 2), dd["motivo"][:60], flush=True)

# 2. conservação em Joinville (versões ×4 da região da pluma)
swin = sr.carregar("swinir", root / "modelos")
for q in (48, 96, 420):
    f, m = vid.read_frame(VJ, q), refs_j[q]
    ys, xs = np.nonzero(m)
    x1, y1, x2, y2 = sr.regiao((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), f.shape, margem=0.35, multiplo=1)
    crop, mc = f[y1:y2, x1:x2], m[y1:y2, x1:x2]
    somas = {}
    for v in ("original", "bicubico", "swinir"):
        img = crop if v == "original" else sr.ampliar(crop, v, swin if v == "swinir" else None, 4)
        mk = mc if v == "original" else cv2.resize(mc.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        lum = op.luminancia_linear(img)
        ceu, _ = op.ceu_em_volta(lum, mk, (4, 30) if v == "original" else (16, 120))
        somas[v] = op.soma_tau(op.mapa_tau(lum, ceu, mk), area_pixel=1.0 if v == "original" else 1 / 16)
    for v, c in op.conservacao(somas, tol=0.05).items():
        cons.append(dict(quadro=q, versao=v, **c))
    print("conservação", q, {k: round(v["razao"], 3) for k, v in op.conservacao(somas).items()}, flush=True)

# 3. semente automática pela opacidade (Joinville) e refino pelo SAM 2
sam = anotacao.Sam2Interativo(root / "modelos" / cj["segmentacao"]["pesos_sam"])
for q in sorted(refs_j):
    f, ref = vid.read_frame(VJ, q), refs_j[q]
    topo = (float(dj.fonte_x[q]), float(dj.fonte_y[q]))
    lum = op.luminancia_linear(f)
    tau = op.mapa_tau(lum, op.ceu_envelope(lum))
    tau[int(topo[1]) + 15:, :] = 0                        # abaixo do topo da chaminé não há pluma (prédio, chão)
    for lim in (0.10, 0.15, 0.25):
        s = op.semente_opacidade(tau, topo, limiar=lim, raio_topo_px=15)
        r = dict(quadro=q, limiar=lim, area_frac=float(s.mean()), **{f"semente_{k}": v for k, v in mask_scores(s, ref).items()})
        if s.sum() > 50:
            pts, rot = rf.cliques_automaticos(s, (0, 0, f.shape[1], f.shape[0]), n_pos=8, sep_px=25, fundo_valido=tau < 0.03)
            sam.set_image(f, ("op", q))
            ys, xs = np.nonzero(s)
            ms = sam(pts, rot, caixa=(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            r.update({f"sam_{k}": v for k, v in mask_scores(ms if ms is not None else np.zeros_like(ref), ref).items()})
        sem.append(r)
        print("semente", q, lim, round(r["semente_IoU"], 3), round(r.get("sam_IoU", np.nan), 3), flush=True)

D, C, S = pd.DataFrame(diag), pd.DataFrame(cons), pd.DataFrame(sem)
D.to_csv(OUT / "diagnostico.csv", index=False); C.to_csv(OUT / "conservacao.csv", index=False); S.to_csv(OUT / "semente_opacidade.csv", index=False)
pd.set_option("display.width", 220)
txt = ("DIAGNÓSTICO (Beer-Lambert vale?):\n" + D.groupby("video")[["beer_lambert_valido", "frac_clara", "contraste_mediano", "residuo_rel"]].mean().round(3).to_string()
       + "\n\nCONSERVAÇÃO (Σ τ × área; razão contra o original; tolerância 5%):\n" + C.pivot(index="quadro", columns="versao", values="razao").round(3).to_string()
       + "\n\nSEMENTE PELA OPACIDADE (Joinville; IoU contra a referência do usuário):\n"
       + S.groupby("limiar")[[c for c in S if c.endswith("_IoU")] + ["area_frac"]].mean().round(3).to_string() + "\n")
(OUT / "resumo.txt").write_text(txt)
print(txt, "\nsaídas:", OUT)
