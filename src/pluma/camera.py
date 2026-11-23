"""Movimento da câmera (câmera na mão: panorâmica e zoom) a partir do fundo fixo.

Estima uma transformação de similaridade (escala, rotação, translação) entre quadros com pontos
SIFT e RANSAC numa região fixa da cena (prédios/chão), longe da fumaça. Serve para:
- achar trechos com a câmera parada (escala m/px constante);
- medir o zoom entre trechos e levar o topo da chaminé de um trecho para outro.
A estabilização quadro a quadro para o fluxo óptico fica para a etapa E4.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .video import iter_frames, read_frame


def _regiao(shape, y0_frac):
    m = np.zeros(shape[:2], np.uint8)
    m[int(y0_frac * shape[0]):] = 255
    return m


def similarity(img_a, img_b, y0_frac=0.4, min_inliers=30):
    """Similaridade A -> B (matriz 2x3) estimada na região y >= y0_frac*H. None se não der.

    Devolve dict(M, escala, rot_deg, dx, dy, inliers). escala > 1 = B mais ampliada que A (zoom in).
    """
    sift = cv2.SIFT_create(2000)
    ga, gb = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) if i.ndim == 3 else i for i in (img_a, img_b))
    ka, da = sift.detectAndCompute(ga, _regiao(ga.shape, y0_frac))
    kb, db = sift.detectAndCompute(gb, _regiao(gb.shape, y0_frac))
    if da is None or db is None or len(ka) < min_inliers or len(kb) < min_inliers:
        return None
    pares = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    bons = [m for m, n in (p for p in pares if len(p) == 2) if m.distance < 0.75 * n.distance]  # teste de Lowe
    if len(bons) < min_inliers:
        return None
    a = np.float32([ka[m.queryIdx].pt for m in bons])
    b = np.float32([kb[m.trainIdx].pt for m in bons])
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or int(inl.sum()) < min_inliers:
        return None
    return dict(M=M, escala=float(np.hypot(M[0, 0], M[1, 0])), rot_deg=float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))),
                dx=float(M[0, 2]), dy=float(M[1, 2]), inliers=int(inl.sum()))


def apply(M, xy):
    """Leva o ponto (x, y) pela similaridade M (2x3)."""
    x, y = xy
    return float(M[0, 0] * x + M[0, 1] * y + M[0, 2]), float(M[1, 0] * x + M[1, 1] * y + M[1, 2])


def motion(path, step_s=0.1, y0_frac=0.4):
    """Movimento entre quadros a cada `step_s`: tabela com t_s, escala, dx, dy, deslocamento (px) e
    escala acumulada desde o início. Passos sem estimativa ficam NaN (não se interpola)."""
    rows, prev = [], None
    for idx, t, fr in iter_frames(path, target_fps=1.0 / step_s):
        if prev is not None:
            s = similarity(prev[2], fr, y0_frac)
            row = dict(frame0=prev[0], frame1=idx, t_s=float(t))
            row.update({k: s[k] for k in ("escala", "rot_deg", "dx", "dy", "inliers")} if s else
                       dict(escala=np.nan, rot_deg=np.nan, dx=np.nan, dy=np.nan, inliers=0))
            rows.append(row)
        prev = (idx, t, fr)
    df = pd.DataFrame(rows)
    df["desloc_px"] = np.hypot(df.dx, df.dy)
    df["escala_acum"] = df.escala.fillna(1.0).cumprod()
    return df


def stable_segments(mov, tol_escala=0.01, tol_px=6.0, min_dur_s=1.0):
    """Trechos em que a câmera fica parada: |escala-1| <= tol_escala e deslocamento <= tol_px por passo.

    Devolve lista de (t0_s, t1_s) com duração >= min_dur_s. Passos sem estimativa quebram o trecho.
    """
    ok = ((mov.escala - 1).abs() <= tol_escala) & (mov.desloc_px <= tol_px)
    segs, ini = [], None
    t_ant = mov.t_s.values - np.r_[mov.t_s.diff().median(), np.diff(mov.t_s.values)]
    for t0, t1, bom in zip(t_ant, mov.t_s.values, ok.values):
        if bom and ini is None:
            ini = t0
        if not bom and ini is not None:
            segs.append((ini, t0))
            ini = None
    if ini is not None:
        segs.append((ini, float(mov.t_s.values[-1])))
    return [(round(float(a), 3), round(float(b), 3)) for a, b in segs if b - a >= min_dur_s]


def segment_frames(path, trechos, ref_xy=None, y0_frac=0.4):
    """Liga cada trecho ao 1º: zoom relativo e posição do topo da chaminé (ref_xy, no 1º quadro do 1º trecho).

    trechos: lista de dict(t0_s, t1_s, ...). Devolve a mesma lista com `zoom` (escala do trecho em
    relação ao 1º; m/px do trecho = m/px do 1º / zoom), `M` e `fonte_xy_px`.
    """
    fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 30.0
    ref = read_frame(path, int(round(trechos[0]["t0_s"] * fps)))
    out = []
    for i, tr in enumerate(trechos):
        tr = dict(tr)
        if i == 0:
            tr.update(zoom=1.0, M=np.array([[1.0, 0, 0], [0, 1.0, 0]]), inliers=None)
        else:
            s = similarity(ref, read_frame(path, int(round(tr["t0_s"] * fps))), y0_frac)
            if s is None:
                raise ValueError(f"não foi possível medir o zoom do trecho {tr}: poucos pontos em comum com o 1º trecho.")
            tr.update(zoom=s["escala"], M=s["M"], inliers=s["inliers"])
        tr["fonte_xy_px"] = None if ref_xy is None else apply(tr["M"], ref_xy)
        out.append(tr)
    return out


def register_frames(path, frames, ref_frame, ref_xy=None, y0_frac=0.4, pontos=None):
    """Registra cada quadro em relação ao quadro de referência: zoom e posição do topo da chaminé.

    Necessário mesmo dentro de um trecho "parado": a câmera na mão escorrega alguns px por passo,
    o que acumula dezenas de px em poucos segundos (no vídeo de Joinville, ~30 px em 2 s).
    Devolve DataFrame frame, zoom, fonte_x, fonte_y, inliers (NaN onde o registro falha). Com `pontos`
    ({id: (x, y)} no quadro de referência, ex.: topo de cada chaminé), também fx_<id> e fy_<id>.
    """
    ref = read_frame(path, int(ref_frame))
    rows = []
    for f in frames:
        f = int(f)
        s = similarity(ref, read_frame(path, f), y0_frac) if f != int(ref_frame) else dict(
            M=np.array([[1.0, 0, 0], [0, 1.0, 0]]), escala=1.0, inliers=None)
        if s is None:
            row = dict(frame=f, zoom=np.nan, fonte_x=np.nan, fonte_y=np.nan, inliers=0)
            row.update({f"{e}_{k}": np.nan for k in (pontos or {}) for e in ("fx", "fy")})
            rows.append(row)
            continue
        fx, fy = apply(s["M"], ref_xy) if ref_xy is not None else (np.nan, np.nan)
        row = dict(frame=f, zoom=s["escala"], fonte_x=fx, fonte_y=fy, inliers=s["inliers"])
        for k, xy in (pontos or {}).items():
            row[f"fx_{k}"], row[f"fy_{k}"] = apply(s["M"], xy)
        rows.append(row)
    return pd.DataFrame(rows)


def ruido_registro(xs, ys):
    """Ruído de medida do registro (px) a partir da trajetória do topo da chaminé num trecho: a mão move a câmera
    suavemente e o erro de medida é ~branco; para ruído branco de desvio σ, a 2ª diferença tem variância 6σ².
    É um limite SUPERIOR (tremores rápidos da mão também entram). Devolve dict(sx, sy, n)."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return dict(sx=np.nan, sy=np.nan, n=int(len(x)))
    return dict(sx=float(np.std(np.diff(x, 2)) / np.sqrt(6)), sy=float(np.std(np.diff(y, 2)) / np.sqrt(6)), n=int(len(x)))
