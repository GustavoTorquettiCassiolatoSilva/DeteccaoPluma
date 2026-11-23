"""Comparação de métodos de segmentação contra máscaras de referência (IoU, precisão, recall).

Regra de justiça: um quadro usado como SEMENTE por um método (ex.: SAM 2 em vídeo iniciado com a máscara
de referência) não entra na média daquele método; o resumo principal usa só os quadros que nenhum método
usou como semente, para todos os métodos serem avaliados nos mesmos quadros.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plume_metrics import mask_scores


def avaliar(previsoes, refs, sementes=None):
    """previsoes: {método: {quadro: máscara ou None}}; refs: {quadro: máscara}; sementes: {método: {quadros}}.

    Devolve tabela longa: metodo, quadro, IoU, precisao, recall, area_pct, detectou, semente.
    Método sem previsão num quadro de referência = máscara vazia (IoU 0): falha conta, não some.
    """
    sementes = sementes or {}
    rows = []
    for nome, prev in previsoes.items():
        for q, ref in sorted(refs.items()):
            m = prev.get(q)
            detectou = m is not None and bool(np.asarray(m).any())
            m = np.zeros_like(ref, bool) if m is None else np.asarray(m, bool)
            rows.append(dict(metodo=nome, quadro=q, **mask_scores(m, ref), area_pct=100 * m.mean(),
                             detectou=detectou, semente=q in sementes.get(nome, set())))
    return pd.DataFrame(rows)


def resumo(tab):
    """Média e mínimo de IoU por método: (a) nos quadros que nenhum método usou como semente (comparação
    justa) e (b) em todos os quadros fora das sementes do próprio método."""
    comuns = sorted(set(tab.quadro) - set(tab.loc[tab.semente, "quadro"]))
    a = tab[tab.quadro.isin(comuns)].groupby("metodo").agg(IoU_medio=("IoU", "mean"), IoU_min=("IoU", "min"),
                                                          precisao=("precisao", "mean"), recall=("recall", "mean"),
                                                          detectou=("detectou", "mean"))
    b = tab[~tab.semente].groupby("metodo").agg(IoU_medio_todos=("IoU", "mean"), n_quadros=("quadro", "size"))
    out = a.join(b).sort_values("IoU_medio", ascending=False)
    out.attrs["quadros_comuns"] = comuns
    return out


def figura(frames, refs, previsoes, caminho, tabela=None, cores=None):
    """Grade: linhas = quadros; colunas = referência + métodos (contorno amarelo = referência)."""
    import matplotlib.pyplot as plt

    metodos = list(previsoes)
    qs = sorted(refs)
    fig, axes = plt.subplots(len(qs), len(metodos) + 1, figsize=(2.6 * (len(metodos) + 1), 4.4 * len(qs)), squeeze=False)
    for i, q in enumerate(qs):
        for j, nome in enumerate(["referência"] + metodos):
            ax = axes[i, j]
            ax.imshow(frames[q])
            m = refs[q] if j == 0 else previsoes[nome].get(q)
            if m is not None and np.asarray(m).any():
                ov = np.zeros((*m.shape, 4))
                ov[np.asarray(m, bool)] = (1, 0, 0, 0.4) if j else (0, 1, 0, 0.4)
                ax.imshow(ov)
            if j:
                ax.contour(refs[q], [0.5], colors="yellow", linewidths=0.8)
            titulo = f"q{q} | {nome}"
            if j and tabela is not None:
                r = tabela[(tabela.metodo == nome) & (tabela.quadro == q)]
                if len(r):
                    titulo += f"\nIoU {r.IoU.iloc[0]:.2f}" + (" (semente)" if r.semente.iloc[0] else "")
            ax.set_title(titulo, fontsize=8)
            ax.axis("off")
    fig.suptitle("vermelho = método | verde = referência | contorno amarelo = referência", fontsize=10)
    plt.tight_layout()
    fig.savefig(caminho, dpi=110, bbox_inches="tight")
    return fig
