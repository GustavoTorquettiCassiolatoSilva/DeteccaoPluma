"""Super-resolução: adaptador para o código da professora e métricas para avaliar se há mais estrutura real.

Cuidado: redes de super-resolução podem inventar textura. Por isso há (1) comparação com o
bicúbico, (2) teste de fidelidade com referência de alta resolução e (3) vorticidade (flow.py)
medida no vídeo, onde estruturas reais se movem de forma coerente entre quadros.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def upscale_bicubic(img, s):
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


class Upscaler:
    """Envolve o código da professora: fn(quadro_rgb uint8 HxWx3) -> quadro_rgb uint8 (s*H)x(s*W)x3."""

    def __init__(self, fn, scale):
        self.fn, self.scale = fn, scale

    def __call__(self, frame_rgb):
        out = self.fn(frame_rgb)
        H, W = frame_rgb.shape[:2]
        if out.shape[:2] != (H * self.scale, W * self.scale):
            raise ValueError(f"saída {out.shape[:2]} != {(H * self.scale, W * self.scale)}")
        return out


def energy_above_nyquist(gray, s):
    """Fração da energia espectral acima da frequência de Nyquist da imagem ORIGINAL (antes do ×s).

    Interpolação não cria informação acima dela; o excedente de uma rede de SR sobre o bicúbico
    é o "detalhe novo" (real ou inventado).
    """
    g = gray.astype(float) - gray.mean()
    g = g * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    P = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(g.shape[0]))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(g.shape[1]))[None, :]
    fr = np.hypot(fx, fy)
    return float(P[fr > 0.5 / s].sum() / max(P.sum(), 1e-12))


def laplacian_var(gray, mask=None):
    lap = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F)
    return float(lap[mask].var() if mask is not None else lap.var())


def sr_fidelity(hr_rgb, upscaler, s):
    """Reduz um quadro de alta resolução por s, reconstrói e compara com o original (PSNR/SSIM)."""
    H, W = (hr_rgb.shape[0] // s) * s, (hr_rgb.shape[1] // s) * s
    hr = hr_rgb[:H, :W]
    lr = cv2.resize(hr, (W // s, H // s), interpolation=cv2.INTER_AREA)
    out = {}
    for name, rec in (("sr", upscaler(lr)), ("bicubico", upscale_bicubic(lr, s))):
        out[f"psnr_{name}"] = float(peak_signal_noise_ratio(hr, rec, data_range=255))
        out[f"ssim_{name}"] = float(structural_similarity(hr, rec, channel_axis=2, data_range=255))
    return out


def evaluate_sr_effect(hr_frames, ref_masks, segment_fn, upscaler, s):
    """Mesmo quadro, quatro entradas: alta resolução, baixa (reduzida por s), baixa+bicúbico e baixa+SR.

    `segment_fn(quadro_rgb) -> máscara bool ou None` (YOLO+SAM 2 ou YOLO-seg). Compara com a
    máscara de referência em alta resolução. `diferenca_vs_bicubico` (1 - IoU entre as máscaras
    de SR e bicúbico) indica quanto a SR altera a previsão: se for grande sem ganho de IoU,
    suspeitar de borda/detalhe artificial.
    """
    from .plume_metrics import mask_scores

    rows = []
    for k, (hr, ref) in enumerate(zip(hr_frames, ref_masks)):
        H, W = (hr.shape[0] // s) * s, (hr.shape[1] // s) * s
        hr, ref = hr[:H, :W], ref[:H, :W]
        lr = cv2.resize(hr, (W // s, H // s), interpolation=cv2.INTER_AREA)
        masks = {}
        for name, img in (("alta resolução", hr), ("baixa resolução", lr),
                          ("baixa + bicúbico", upscale_bicubic(lr, s)), ("baixa + SR", upscaler(lr))):
            m = segment_fn(img)
            if m is not None and m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            masks[name] = m
            sc = mask_scores(m, ref) if m is not None else dict(IoU=0.0, precisao=0.0, recall=0.0)
            rows.append(dict(quadro=k, variante=name, detectou=bool(m is not None and m.any()),
                             area_px=int(m.sum()) if m is not None else 0, **sc))
        a, b = masks["baixa + SR"], masks["baixa + bicúbico"]
        if a is not None and b is not None:
            rows[-1]["diferenca_vs_bicubico"] = 1 - float((a & b).sum() / max((a | b).sum(), 1))
    return pd.DataFrame(rows)
