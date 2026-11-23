"""Várias plumas: identidade (ID) de cada uma ao longo do vídeo.

- A identidade de uma pluma é a sua CHAMINÉ (config `chamines`): uma máscara pertence à chaminé cujo topo está
  mais perto dela (até `raio_assoc_px` × zoom). Funciona entre trechos e com a câmera na mão, porque o topo de
  cada chaminé é levado a cada quadro pelo registro da câmera (`camera.register_frames`).
- Máscaras longe de toda chaminé conhecida ("plumas sem chaminé") recebem IDs P1, P2, ... por associação
  húngara entre quadros consecutivos (custo = 1 - IoU + distância entre centroides / dist_max), sem atravessar
  lacunas maiores que `max_gap_s` (§8 do guia: não se interpola o que não foi observado).
- Fusão: quando as máscaras de duas plumas se tocam, ou uma máscara está perto de duas chaminés, o evento é
  registrado; os IDs NÃO são trocados (a identidade continua sendo a chaminé).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment


def dist_ponto_mascara(mask, xy):
    """Menor distância (px) entre o ponto e a máscara (inf se vazia)."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.inf
    return float(np.min(np.hypot(xs - xy[0], ys - xy[1])))


def associar_chamines(mascaras, fontes, raio_px):
    """Liga cada máscara à chaminé mais próxima (até raio_px). Devolve (dono, perto):
    dono[i] = id ou None; perto[i] = lista de ids a menos de raio_px (2+ ids = fusão na saída das chaminés)."""
    dono, perto = [], []
    for m in mascaras:
        d = {cid: dist_ponto_mascara(m, xy) for cid, xy in fontes.items()}
        ok = sorted((v, k) for k, v in d.items() if v <= raio_px)
        perto.append([k for _, k in ok])
        dono.append(ok[0][1] if ok else None)
    return dono, perto


def _centroide(m):
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()]) if xs.size else np.array([np.nan, np.nan])


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def rastrear(itens, iou_min=0.1, dist_max_px=80.0, max_gap_s=2.0, prefixo="P"):
    """Associação húngara entre quadros. itens: lista em ordem de tempo de (quadro, t_s, [máscaras]).

    Devolve lista de (quadro, índice da máscara, id). Um par só é aceito se IoU >= iou_min OU centroides a
    menos de dist_max_px; trilhas sem observação há mais de max_gap_s terminam (um reaparecimento vira ID novo).
    """
    trilhas, saida, n = {}, [], 0
    for q, t, ms in itens:
        ativos = [k for k, v in trilhas.items() if t - v["t"] <= max_gap_s]
        cs = [_centroide(m) for m in ms]
        par = {}
        if ativos and ms:
            C = np.full((len(ms), len(ativos)), 1e6)
            for i, m in enumerate(ms):
                for j, k in enumerate(ativos):
                    tr = trilhas[k]
                    iou = _iou(m, tr["m"])
                    d = float(np.hypot(*(cs[i] - tr["c"])))
                    if iou >= iou_min or d <= dist_max_px:
                        C[i, j] = (1 - iou) + d / dist_max_px
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 1e6:
                    par[i] = ativos[j]
        for i, m in enumerate(ms):
            if i not in par:
                n += 1
                par[i] = f"{prefixo}{n}"
            trilhas[par[i]] = dict(m=m, t=t, c=cs[i])
            saida.append((q, i, par[i]))
    return saida


def _dist_mascaras(a, b):
    """Menor distância (px) entre duas máscaras (transformada de distância de b)."""
    if not a.any() or not b.any():
        return np.inf
    return float(ndi.distance_transform_edt(~b)[a].min())


def fusoes(mascaras_por_id, folga_px=1):
    """Pares de IDs cujas máscaras se tocam (com folga de `folga_px`)."""
    ids = sorted(mascaras_por_id)
    dil = {k: ndi.binary_dilation(mascaras_por_id[k], iterations=folga_px) for k in ids}
    return [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if (dil[a] & mascaras_por_id[b]).any()]


def identificar(deteccoes, fontes_de, zoom_de=None, raio_assoc_px=20.0, area_min_frac=0.002, iou_min=0.1,
                dist_max_px=80.0, max_gap_s=2.0, dist_fragmento_px=15.0, min_obs=3):
    """IDs das plumas a partir das detecções por quadro (modo quadro a quadro).

    deteccoes: lista em ordem de tempo de (quadro, t_s, [máscaras]); fontes_de(q) -> {id da chaminé: (x, y)}
    (vazio = nenhuma chaminé conhecida). Máscaras da mesma chaminé no mesmo quadro (pluma partida) são unidas.
    Máscaras sem chaminé menores que area_min_frac do quadro são descartadas (ruído).
    Máscara sem chaminé a até dist_fragmento_px (× zoom) de uma pluma do mesmo quadro é FRAGMENTO dela (cauda que
    o limiar soltou): fica nos eventos, mas fora da máscara (pluma = região contínua a partir da chaminé).
    Plumas sem chaminé vistas em menos de min_obs quadros são transitórias: só contadas nos eventos.
    Devolve (mascaras, eventos): mascaras = {(quadro, id): máscara}; eventos = DataFrame quadro, tipo, ids, detalhe.
    """
    out, eventos, soltas = {}, [], []
    for q, t, ms in deteccoes:
        fontes = fontes_de(q) if fontes_de else {}
        z = zoom_de(q) if zoom_de else 1.0
        dono, perto = associar_chamines(ms, fontes, raio_assoc_px * z) if fontes else ([None] * len(ms), [[]] * len(ms))
        candidatas = []
        for m, d, pp in zip(ms, dono, perto):
            if d is None:
                if m.mean() >= area_min_frac:
                    candidatas.append(m)
                continue
            out[(q, d)] = out[(q, d)] | m if (q, d) in out else m.copy()
            if len(pp) > 1:
                eventos.append(dict(quadro=q, tipo="fusao_na_saida", ids="+".join(pp),
                                    detalhe=f"uma máscara perto de {len(pp)} chaminés; atribuída à mais próxima ({d})"))
        livres = []
        for m in candidatas:
            dists = {pid: _dist_mascaras(m, mm) for (qq, pid), mm in out.items() if qq == q}
            perto_de = min(dists, key=dists.get) if dists else None
            if perto_de is not None and dists[perto_de] <= dist_fragmento_px * z:
                eventos.append(dict(quadro=q, tipo="fragmento", ids=perto_de,
                                    detalhe=f"pedaço solto de {int(m.sum())} px a {dists[perto_de]:.0f} px da pluma; fora da máscara"))
            else:
                livres.append(m)
        soltas.append((q, t, livres))
    trilhas = rastrear(soltas, iou_min, dist_max_px, max_gap_s)
    n_obs = pd.Series([pid for _, _, pid in trilhas]).value_counts() if trilhas else pd.Series(dtype=int)
    validas = sorted((p for p in n_obs.index if n_obs[p] >= min_obs), key=lambda p: int(p[1:]))
    novo_nome = {p: f"P{k + 1}" for k, p in enumerate(validas)}   # renumera só as trilhas que ficam
    for q, i, pid in trilhas:
        if pid in novo_nome:
            out[(q, novo_nome[pid])] = next(ms for qq, _, ms in soltas if qq == q)[i]
        else:
            eventos.append(dict(quadro=q, tipo="transitoria", ids=pid,
                                detalhe=f"vista em {n_obs[pid]} quadro(s) (< {min_obs}): não reportada como pluma"))
    for q in sorted({k[0] for k in out}):
        por_id = {pid: m for (qq, pid), m in out.items() if qq == q}
        for a, b in fusoes(por_id):
            eventos.append(dict(quadro=q, tipo="contato", ids=f"{a}+{b}", detalhe="máscaras se tocam; IDs mantidos"))
    return out, pd.DataFrame(eventos, columns=["quadro", "tipo", "ids", "detalhe"])
