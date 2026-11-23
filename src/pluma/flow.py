"""Fluxo óptico (Farnebäck): velocidade de advecção da pluma e vorticidade (indicador de vórtices)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def farneback(prev_gray, next_gray):
    """Fluxo (H, W, 2) em px/quadro."""
    return cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None, 0.5, 4, 25, 3, 7, 1.5, 0)


def advection(flow, mask, fps, mpp):
    """Mediana do fluxo dentro da máscara -> velocidade aparente (m/s) e direção na imagem (graus)."""
    u, v = np.median(flow[..., 0][mask]), np.median(flow[..., 1][mask])
    return dict(vx_px_frame=float(u), vy_px_frame=float(v), speed_m_s=float(np.hypot(u, v) * fps * mpp),
                dir_img_deg=float(np.degrees(np.arctan2(-v, u))))


def advection_series(frames, load_mask, mpp=None):
    """Advecção aparente em TODOS os pares consecutivos de `frames` (iterador de (índice, t, RGB)).

    O fluxo de Farnebäck g0 -> g1 está nas posições do quadro ANTERIOR; por isso usa-se a máscara
    do quadro anterior (`load_mask(índice)` -> máscara ou None). Pares sem máscara no quadro
    anterior ficam de fora (lacuna: não se infere movimento sem detecção, §8 do guia).
    Lê os quadros em fluxo contínuo (só 2 na memória). Velocidades em px/s; em m/s se `mpp`.
    Não desconta o movimento da câmera (câmera na mão: ver etapa E4).
    """
    import pandas as pd

    rows, prev = [], None
    for idx, t, frame in frames:
        g = to_gray(frame)
        if prev is not None:
            i0, t0, g0 = prev
            m = load_mask(i0)
            if m is not None and m.any():
                dt = float(t - t0)
                a = advection(farneback(g0, g), m, 1.0 / dt, mpp or 1.0)
                rows.append(dict(frame0=i0, frame1=idx, t_s=float(t0), dt_s=dt,
                                 vx_px_s=a["vx_px_frame"] / dt, vy_px_s=a["vy_px_frame"] / dt,
                                 dir_img_deg=a["dir_img_deg"], speed_m_s=a["speed_m_s"] if mpp else np.nan))
        prev = (idx, t, g)
    cols = ["frame0", "frame1", "t_s", "dt_s", "vx_px_s", "vy_px_s", "dir_img_deg", "speed_m_s"]
    return pd.DataFrame(rows, columns=cols)


def vorticity(flow, fps):
    """dv/dx - du/dy em 1/s (y da imagem aponta para baixo: positivo = horário na tela)."""
    return (np.gradient(flow[..., 1], axis=1) - np.gradient(flow[..., 0], axis=0)) * fps


def vortex_stats(flow, mask, fps, omega_thr=None, min_px=30):
    """RMS da vorticidade na máscara e nº de regiões com |w| > omega_thr (1/s).

    Para comparar vídeos (ex.: original vs super-resolução), use o MESMO omega_thr em ambos
    e min_px proporcional à resolução.
    """
    w = vorticity(flow, fps)
    rms = float(np.sqrt(np.mean(w[mask] ** 2)))
    thr = 2 * rms if omega_thr is None else omega_thr
    lab, n = ndi.label((np.abs(w) > thr) & mask)
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1)) if n else []
    return dict(omega_rms=rms, omega_thr=float(thr), n_vortices=int(np.sum(np.asarray(sizes) >= min_px)))
