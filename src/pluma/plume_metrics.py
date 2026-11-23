"""Métricas geométricas da pluma a partir da máscara: área, eixo, perfil de espessura, zonas."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mask_scores(pred, ref):
    """IoU, precisão e recall de uma máscara contra a referência (quadros anotados à mão)."""
    tp = int((pred & ref).sum())
    fp = int((pred & ~ref).sum())
    fn = int((~pred & ref).sum())
    return dict(
        IoU=tp / max(tp + fp + fn, 1),
        precisao=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
    )


def principal_axis(mask):
    """Centroide e inclinação do eixo principal (graus acima da horizontal da imagem)."""
    ys, xs = np.nonzero(mask)
    pts = np.c_[xs, ys].astype(float)
    c = pts.mean(0)
    w, v = np.linalg.eigh(np.cov((pts - c).T))
    e1 = v[:, 1]
    ang = (np.degrees(np.arctan2(-e1[1], e1[0])) + 90) % 180 - 90
    return dict(cx=float(c[0]), cy=float(c[1]), angle_deg=float(ang), elongation=float(np.sqrt(w[1] / max(w[0], 1e-9))))


def column_profile(mask, source_x, direction=None, bin_px=8):
    """Espessura vertical média da pluma por faixa de colunas, a partir da fonte, ao longo do vento.

    Vista lateral: a coluna da imagem é a direção do vento e a espessura vertical é a abertura
    que o modelo de difusão prevê. Retorna (DataFrame[x_px, area_px, thickness_px], direção).
    """
    W = mask.shape[1]
    cols = mask.sum(0).astype(float)
    xs = np.arange(W)
    if direction is None:
        direction = 1 if (cols * xs).sum() / max(cols.sum(), 1) >= source_x else -1
    d = (xs - source_x) * direction
    sel = d >= 0
    d, c = d[sel], cols[sel]
    if d.size == 0:
        return pd.DataFrame(dict(x_px=[], area_px=[], thickness_px=[])), direction
    b = (d // bin_px).astype(int)
    nb = b.max() + 1
    area = np.bincount(b, weights=c, minlength=nb)
    n = np.maximum(np.bincount(b, minlength=nb), 1)
    return (
        pd.DataFrame(dict(x_px=(np.arange(nb) + 0.5) * bin_px, area_px=area, thickness_px=area / n)),
        direction,
    )


def visible_length_px(mask, source_x, direction, min_thick=2):
    """Comprimento visível: última coluna (a partir da fonte) com ao menos `min_thick` px de espessura."""
    cols = mask.sum(0)
    xs = np.nonzero(cols >= min_thick)[0]
    d = (xs - source_x) * direction
    d = d[d >= 0]
    return float(d.max()) if d.size else 0.0


def peak_thickness(profile, smooth=3):
    """(espessura máxima suavizada em px, posição x em px)."""
    t = profile["thickness_px"].rolling(smooth, center=True, min_periods=1).median()
    i = int(t.values.argmax())
    return float(t.values[i]), float(profile["x_px"].values[i])


def zone_areas(profile, edges_px):
    """Área (px²) por zona ao longo do vento: edges_px = [0, e1, e2, ...]."""
    x = profile["x_px"].values
    return [float(profile["area_px"].values[(x >= a) & (x < b)].sum()) for a, b in zip(edges_px[:-1], edges_px[1:])]


def apparent_attributes(mask):
    """Atributos aparentes (pixels e proporção da imagem): área, largura, altura, razão, centroide, orientação."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    H, W = mask.shape
    w, h = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    ax = principal_axis(mask) if xs.size >= 3 else dict(cx=float(xs.mean()), cy=float(ys.mean()), angle_deg=np.nan, elongation=np.nan)
    return dict(area_px=int(xs.size), area_frac=xs.size / (H * W), largura_px=w, altura_px=h, razao_l_a=w / h, **ax)
