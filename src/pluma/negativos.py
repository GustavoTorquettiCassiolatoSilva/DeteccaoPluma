"""Exemplos NEGATIVOS (guia §3.1): recortes sem pluma (nuvens, céu, neblina, estruturas) para medir falsos positivos.

Os recortes são tirados de quadros dos próprios vídeos, longe da máscara da pluma (dilatada), e classificados pela cor:
"nuvem" (claro e pouco saturado: o parecido com vapor branco), "ceu" (céu limpo ou nublado uniforme) e "estrutura"
(o resto: prédios, vegetação, torres). Um falso positivo = o detector acha pluma num recorte negativo.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def tipo_recorte(rgb):
    """'nuvem', 'ceu' ou 'estrutura' pela fração de pixels claros/pouco saturados e pela uniformidade."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    claro = ((hsv[..., 1] <= 60) & (hsv[..., 2] >= 170)).mean()
    grad = np.hypot(cv2.Sobel(hsv[..., 2], cv2.CV_32F, 1, 0), cv2.Sobel(hsv[..., 2], cv2.CV_32F, 0, 1)).mean()
    if claro >= 0.25:
        return "nuvem"
    if grad < 25:
        return "ceu"
    return "estrutura"


def recortes(frame_rgb, mascara_pluma, tam, n=6, margem_px=40, passo=None, seed=0, preferir=("nuvem", "ceu", "estrutura")):
    """Até n recortes tam×tam que não tocam a pluma dilatada de margem_px. Prioriza os tipos na ordem `preferir`
    (nuvens primeiro: são o caso difícil). Devolve lista de dict(box, tipo, rgb)."""
    H, W = frame_rgb.shape[:2]
    proib = ndi.binary_dilation(mascara_pluma, iterations=margem_px) if mascara_pluma is not None and mascara_pluma.any() else np.zeros((H, W), bool)
    integ = proib.astype(np.int32).cumsum(0).cumsum(1)
    passo = passo or max(16, tam // 2)
    cand = []
    for y in range(0, H - tam + 1, passo):
        for x in range(0, W - tam + 1, passo):
            a = integ[y + tam - 1, x + tam - 1] - (integ[y - 1, x + tam - 1] if y else 0) - (integ[y + tam - 1, x - 1] if x else 0) + (integ[y - 1, x - 1] if x and y else 0)
            if a == 0:
                rgb = frame_rgb[y:y + tam, x:x + tam]
                cand.append(dict(box=(x, y, x + tam, y + tam), tipo=tipo_recorte(rgb), rgb=rgb))
    rng = np.random.default_rng(seed)
    out = []
    for t in preferir:
        c = [k for k in cand if k["tipo"] == t]
        for i in rng.permutation(len(c)):
            b = c[i]["box"]
            if all(b[2] <= o["box"][0] or b[0] >= o["box"][2] or b[3] <= o["box"][1] or b[1] >= o["box"][3] for o in out):
                out.append(c[i])
            if len(out) >= n:
                return out
    return out


def salvar(lista, pasta, video, quadro, prefixo="neg"):
    """Grava cada recorte como <prefixo>_<quadro>_<k>.png + .json (vídeo, quadro, caixa, tipo)."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    arqs = []
    for k, r in enumerate(lista):
        nome = f"{prefixo}_{int(quadro):06d}_{k}"
        cv2.imwrite(str(pasta / f"{nome}.png"), cv2.cvtColor(r["rgb"], cv2.COLOR_RGB2BGR))
        (pasta / f"{nome}.json").write_text(json.dumps(dict(video=str(video), quadro=int(quadro), caixa=[int(v) for v in r["box"]],
                                                            tipo=r["tipo"]), ensure_ascii=False))
        arqs.append(pasta / f"{nome}.png")
    return arqs


def carregar(pasta):
    """Lista de dict(arquivo, tipo, video, quadro, rgb) dos negativos salvos."""
    out = []
    for j in sorted(Path(pasta).glob("*.json")):
        m = json.loads(j.read_text())
        img = cv2.imread(str(j.with_suffix(".png")))
        if img is not None:
            out.append(dict(m, arquivo=j.with_suffix(".png").name, rgb=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def falsos_positivos(detectar, negativos, conf_min=0.0):
    """detectar(rgb) -> lista de detecções (com .conf) ou de máscaras. FP = recorte com alguma detecção (conf >= conf_min).
    Devolve (tabela por recorte, resumo por tipo)."""
    rows = []
    for n in negativos:
        ds = detectar(n["rgb"]) or []
        confs = [float(getattr(d, "conf", 1.0) or 0.0) for d in ds]
        fp = any(c >= conf_min for c in confs) if confs else False
        rows.append(dict(arquivo=n["arquivo"], video=Path(n["video"]).stem, tipo=n["tipo"], n_det=len(ds),
                         conf_max=max(confs) if confs else np.nan, falso_positivo=fp))
    tab = pd.DataFrame(rows)
    res = tab.groupby(["video", "tipo"]).agg(recortes=("arquivo", "size"), falsos_positivos=("falso_positivo", "sum")) if len(tab) else pd.DataFrame()
    return tab, res
