"""Dataset YOLO (uma classe: "pluma") a partir das máscaras do pipeline (guia §4 e §6).

Os rótulos são PSEUDO-RÓTULOS: a caixa envolvente da máscara do pipeline (SAM 2 com semente), não anotação manual.
Limitação declarada: o detector treinado aprende a imitar o pipeline, com os erros dele.
A divisão é definida e GRAVADA (split.json) ANTES do treino, por grupo (vídeo e bloco de tempo), com intervalo de
exclusão entre blocos para que quadros vizinhos (quase iguais) nunca fiquem em lados diferentes (guia §2 e §4).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .video import load_mask_file, read_frame


def caixa_da_mascara(m):
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def linha_yolo(caixa, W, H, classe=0):
    x1, y1, x2, y2 = caixa
    return f"{classe} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def atribuir_divisao(t_s, blocos):
    """blocos: lista de (nome, t0, t1). Devolve o nome do bloco que contém t (ou None = excluído)."""
    if t_s is None:
        return None
    for nome, t0, t1 in blocos:
        if t0 <= t_s <= t1:
            return nome
    return None


def montar(fontes, pasta, largura_max=960, area_min_frac=0.002):
    """fontes: lista de dict(video, deteccoes_csv, pluma, grupo, blocos=[(divisão, t0, t1)], fps_video).
    Grava imagens (JPEG, largura <= largura_max) e rótulos em <pasta>/{images,labels}/<divisão>/, split.json e
    data.yaml. Devolve DataFrame com uma linha por imagem (vídeo, quadro, t, divisão, grupo, caixa)."""
    pasta = Path(pasta)
    rows = []
    for f in fontes:
        d = pd.read_csv(f["deteccoes_csv"])
        d = d[(d.pluma == f.get("pluma", d.pluma.iloc[0])) & d.detected]
        for r in d.itertuples():
            div = atribuir_divisao(float(r.t_s), f["blocos"])
            if div is None:
                continue
            m = load_mask_file(r.arquivo)
            if m is None or m.mean() < area_min_frac:
                continue
            img = read_frame(f["video"], int(r.frame))
            H, W = img.shape[:2]
            s = min(1.0, largura_max / W)
            if s < 1:
                img = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
            cx = caixa_da_mascara(m)
            nome = f"{f['grupo']}_{int(r.frame):06d}"
            (pasta / "images" / div).mkdir(parents=True, exist_ok=True)
            (pasta / "labels" / div).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(pasta / "images" / div / f"{nome}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            (pasta / "labels" / div / f"{nome}.txt").write_text(linha_yolo(cx, W, H) + "\n")
            rows.append(dict(imagem=nome, video=Path(f["video"]).name, quadro=int(r.frame), t_s=float(r.t_s), divisao=div,
                             grupo=f["grupo"], caixa=cx))
    return pd.DataFrame(rows)


def adicionar_fundo(negativos, pasta, divisao="train"):
    """Imagens SEM pluma (rótulo vazio) para ensinar o que não é pluma (nuvens, céu, estruturas)."""
    pasta = Path(pasta)
    (pasta / "images" / divisao).mkdir(parents=True, exist_ok=True)
    (pasta / "labels" / divisao).mkdir(parents=True, exist_ok=True)
    out = []
    for n in negativos:
        nome = "neg_" + Path(n["arquivo"]).stem
        cv2.imwrite(str(pasta / "images" / divisao / f"{nome}.jpg"), cv2.cvtColor(n["rgb"], cv2.COLOR_RGB2BGR))
        (pasta / "labels" / divisao / f"{nome}.txt").write_text("")
        out.append(dict(imagem=nome, video=Path(n["video"]).name, quadro=int(n["quadro"]), divisao=divisao, grupo="negativo"))
    return pd.DataFrame(out)


def escrever_yaml(pasta, divisoes=("train", "val", "test")):
    pasta = Path(pasta).resolve()
    linhas = [f"path: {pasta}"] + [f"{d}: images/{d}" for d in divisoes if (pasta / "images" / d).exists()] + ["names:", "  0: pluma"]
    (pasta / "data.yaml").write_text("\n".join(linhas) + "\n")
    return pasta / "data.yaml"


def conferir_vazamento(tab, intervalo_min_s):
    """Nenhum par (treino, val/teste) do MESMO vídeo com |Δt| < intervalo_min_s. Devolve a menor distância encontrada."""
    menor = np.inf
    for v, g in tab.dropna(subset=["t_s"]).groupby("video"):
        tr = g[g.divisao == "train"].t_s.values
        ou = g[g.divisao != "train"].t_s.values
        if tr.size and ou.size:
            menor = min(menor, float(np.min(np.abs(tr[:, None] - ou[None, :]))))
    if menor < intervalo_min_s:
        raise AssertionError(f"vazamento: quadros a {menor:.1f} s em divisões diferentes (< {intervalo_min_s} s)")
    return menor
